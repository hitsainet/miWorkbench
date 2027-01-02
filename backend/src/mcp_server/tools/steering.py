"""
Steering tools (category: steering) — async compare/sweep/combined + mode control.

GPU-heavy operations. Guardrails (Feature 010, BR-3.4):
- max_new_tokens clamped to MCP_STEERING_MAX_NEW_TOKENS
- at most MCP_STEERING_MAX_CONCURRENT unresolved agent steering tasks
- with MCP_STEERING_APPROVAL=true, requests become operator-approval records
  instead of running immediately (poll get_approval_status); since 045 FR-13a (A16 D5) the
  approved request is run by the agent's RE-CALL with the same arguments plus
  `approval_request_id`, which the steering route consumes (the approval-request header)
"""

from typing import Annotated, Any, Literal, Optional

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, Field

from src.core import approval_payload

from ..client import BackendError, MiWorkbenchClient
from ..config import MCPSettings


class SteerFeature(BaseModel):
    """One feature to steer with."""

    feature_idx: Annotated[int, Field(description="Feature INDEX within the SAE (0..n_features-1) — not a row id")] = Field(..., ge=0, description="Feature (neuron) index in the SAE")
    layer: Annotated[int, Field(description="Transformer layer this feature lives on; must match the SAE's trained layer")] = Field(..., ge=0, description="Layer the SAE was trained on")
    # Feature 015: per-feature SAE for cross-layer circuits. Omitted ⇒ the
    # request-level sae_id. A feature whose layer ≠ its SAE's trained layer is
    # rejected (own-layer rule), never steered through the wrong decoder.
    sae_id: Optional[str] = Field(
        None, description="SAE for THIS feature (015 multi-layer); defaults to the request sae_id")
    strength: float = Field(
        ..., ge=-300, le=300,
        description="Raw steering coefficient, Neuronpedia scale. Start ±5–20; ±100+ often collapses output",
    )


class StagedFeature(BaseModel):
    """One feature of a staged setup, with the strengths to compare."""

    feature_idx: int = Field(..., ge=0, description="Feature INDEX within the SAE (0..n_features-1)")
    strengths: list[float] = Field(
        ..., min_length=1, max_length=4,
        description="1-4 strengths, each generated against the unsteered baseline, e.g. [10, 40, 80, 120]")
    label: Optional[str] = Field(None, description="Display label; omitted means the stored label")
    layer: Optional[int] = Field(None, ge=0, description="Omitted means the SAE's layer; any other layer is refused")


#: The error code an agent reads first when the concurrency guardrail refuses (045 FR-9).
STEERING_GUARDRAIL_CODE = "steering_guardrail"

# Unresolved agent-submitted steering task ids (concurrency guardrail)
_inflight: set[str] = set()

#: The MCP server does not import the backend's schemas, so the wording of
#: src/schemas/gpu.py GPU_REQUEST_DESCRIPTION is repeated here.
GPU_PARAM_DESCRIPTION = (
    '"auto" (default) runs on the GPU with the most free memory when the task '
    "starts, and splits a model no single GPU can hold across GPUs; 'all' splits "
    "the model across every GPU; a GPU UUID (or index) from GET /system/gpu-list "
    "runs on that card. A named card, or a split, that cannot take the job fails "
    "the task, never swapped for another."
)


def _refused_recall(tool_name: str, approval_request_id: str, exc: BackendError) -> Optional[dict]:
    """The structured answer to a re-call whose approval the route refused (409 not approved, 404, 422 mismatch), as
    the probe tools give it; `None` for any other error (it reaches the agent as it is)."""
    detail = exc.detail if isinstance(exc.detail, dict) else {}
    if exc.status_code == 409 and detail.get("status"):
        status = detail["status"]
        hint = {"pending": "The operator has not decided yet. Re-call later with the same approval_request_id.",
                "consumed": "This approval was already used. Request a new one by calling without "
                            "approval_request_id."}.get(
            status, f"Request a new approval by calling {tool_name} without approval_request_id.")
        return {"approval_request_id": approval_request_id, "status": status, "reason": detail.get("reason"),
                "hint": hint}
    if exc.status_code == 404:
        return {"approval_request_id": approval_request_id, "status": "not_found",
                "hint": f"No such approval. Call {tool_name} without approval_request_id to request one."}
    if exc.status_code == 422 and detail.get("code") in ("mismatch", "approval_not_applicable"):
        return {"approval_request_id": approval_request_id, "status": "mismatch", "reason": exc.detail,
                "hint": "That approval is for different arguments. An approval covers exactly the payload it names."}
    return None


def register(mcp: MCPServer, client: MiWorkbenchClient, settings: MCPSettings) -> None:
    def _generation_params(max_new_tokens: Annotated[int, Field(description="Tokens to generate")], temperature: Annotated[float, Field(description="Sampling temperature; 0 = greedy")], top_p: Annotated[float, Field(description="Nucleus sampling threshold")]) -> dict:
        return {
            "max_new_tokens": min(max_new_tokens, settings.steering_max_new_tokens),
            "temperature": temperature,
            "top_p": top_p,
        }

    def _check_concurrency() -> None:
        if len(_inflight) >= settings.steering_max_concurrent:
            # ToolError, not RuntimeError: mcp 2.x hides any other exception's text from the
            # agent, and this message is the instruction it needs (poll or cancel).
            refusal = ToolError(
                f"Guardrail: {settings.steering_max_concurrent} agent steering task(s) already "
                "in flight. Poll get_steering_result (which releases the slot) or cancel one."
            )
            # 045 FR-9: the contract's error code, read by `result_language.classify`.
            refusal.code = STEERING_GUARDRAIL_CODE  # type: ignore[attr-defined]
            raise refusal

    async def _submit(tool_name: str, endpoint: str, body: dict, approval_request_id: Optional[str] = None) -> Any:
        """045 FR-13a (A16 D5): ONE approval mechanism, the caller-executed one. The first call (setting on) files the
        route's canonical payload; the re-call with the id sends the SAME body to the route with the id in
        the approval-request header, and the route's own gate consumes it (once, only for that payload) before the
        task is queued. An id is passed on whenever the agent gives one, whatever the setting."""
        headers = None
        if approval_request_id is not None:
            headers = {approval_payload.APPROVAL_REQUEST_HEADER: approval_request_id}
        elif settings.steering_approval:
            payload = approval_payload.canonical_payload("POST", "/api/v1" + endpoint, {}, {}, body)
            approval = await client.post(
                "/mcp/approvals", json_body={"tool_name": tool_name, "payload": payload}
            )
            return {
                "approval_request_id": approval["id"],
                "status": "pending_approval",
                "hint": f"Operator approval required in miWorkbench. Poll get_approval_status; once it is approved, "
                        f"re-call {tool_name} with the same arguments plus this approval_request_id — that call "
                        "runs it and returns the steering task_id.",
            }
        _check_concurrency()
        try:
            result = await client.post(endpoint, json_body=body, headers=headers)
        except BackendError as exc:
            refused = _refused_recall(tool_name, approval_request_id, exc) if headers else None
            if refused is None:
                raise
            return refused
        task_id = result.get("task_id")
        if task_id:
            _inflight.add(task_id)
        return result

    @mcp.tool()
    async def steering_status() -> Any:
        """Steering service health, circuit-breaker state, and reset path."""
        return await client.get("/steering/status")

    @mcp.tool()
    async def compute_cluster_allocation(
        sae_id: Annotated[str, Field(description="miWorkbench SAE id (sae_xxxxxxxx). NOTE: a circuit-definition's mistudio_sae_id is miServer's DIFFERENT id form; no tool translates")],
        members: Annotated[list[dict], Field(description="[{feature_idx, strength, ...}] — strength is what STEERS; keep the total modest (~3 across two layers)")],
        group_cohesion: Annotated[Optional[float], Field(description="Cohesion score carried from the source group")] = None,
        circuit_id: Annotated[Optional[str], Field(description="miWorkbench circuit id (circ_xxxxxxxx)")] = None,
    ) -> Any:
        """Compute the principled starting strength allocation for steering a
        CLUSTER of features (Feature 013) — or a MULTI-LAYER circuit (Feature
        015). members: [{feature_idx, layer, sae_id?, similarity?,
        activation_frequency?, sign?}] (1-20).

        OWN-LAYER RULE (015): each member is steered through the SAE trained on
        ITS layer — pass `sae_id` per member for cross-layer circuits (omitted ⇒
        the request-level sae_id). A member whose layer ≠ its SAE's trained
        layer is REJECTED (422 listing offenders), never silently mis-served.

        Single-layer requests return the 013 shape: {B, B_dir, G, f_eff,
        weights, strengths, flags, constants_used, constant_sources,
        default_budget}. constant_sources names where each law constant came
        from (to_be_measured: the default fitted on one SAE, to be re-measured
        by cluster-law-refit; operator_decision: the per-SAE settings value);
        each multi-layer entry carries its own SAE's constant_sources. Multi-layer requests
        (members span >1 layer) return {formula_id, layers: {L: {B, B_dir, G,
        weights, strengths, flags, sae_id}}, hazards: [...], strengths: [...]}.
        Pass `circuit_id` to source hazard evidence from a stored circuit's
        VALIDATED edges (rung>=2 → quantified ES); otherwise the weight-prior
        heuristic labels each hazard 'heuristic' (never causal). VRAM envelope:
        each referenced SAE loads (~130 MB per 8k SAE); ≤4 extra documented.
        Read-only — safe without steering mode.

        HONOR THE FLAGS CONTRACT before seeding steer_combined:
        - 'low_cohesion': the cluster fails the cohesion gate — the UI refuses
          these strengths and keeps per-feature solo baselines; you should too
          unless deliberately testing the gate.
        - 'cancellation': positive members partially cancel (worst pair in
          cancellation_pair) — the blended direction is unreliable.
        - 'approximate': decoder unavailable; constant-budget fallback (G=1).
        - 'default_budget': no activation frequencies known; the budget is the
          law's default (m + M) / 2, also for a single member (with 'solo').
        - 'nonunit_decoder': decoder columns deviate from unit norm — the law
          extrapolates; prefer running the calibration protocol first."""
        body: dict = {"sae_id": sae_id, "members": members}
        if group_cohesion is not None:
            body["group_cohesion"] = group_cohesion
        if circuit_id is not None:
            body["circuit_id"] = circuit_id
        return await client.post("/steering/cluster-allocation", json_body=body)

    @mcp.tool()
    async def get_steering_mode() -> Any:
        """Is a steering worker process running (per card in multi-GPU mode)? A running worker
        holds no model between tasks: each generation loads its model and SAE, and the worker
        exits when the task finishes."""
        return await client.get("/steering/mode")

    @mcp.tool()
    async def enter_steering_mode() -> Any:
        """Start an idle steering worker process. It LOADS NOTHING onto the GPU.

        OPTIONAL, and it saves no time: every steer_* submit starts a FRESH
        worker (an idle one is killed and replaced, so each task gets a clean
        Python/CUDA state), the task loads its model and SAE, and the worker
        exits by itself when the generation finishes, releasing the memory.
        (Corrected 2026-10-21: an earlier version said the worker kept the
        model loaded until exit_steering_mode; live checks and the self-exit in
        `workers/steering_tasks.py` show it does not.)

        `exit_steering_mode` stops an idle or stranded worker; it is tidy-up,
        not the only thing standing between you and leaked VRAM.

        Contends for the same single GPU as the circuit pipeline
        (capture/attribution/validation/faithfulness), which uses a separate
        advisory lock that does NOT know about this worker — running both at
        once can OOM as an opaque task failure rather than a clean refusal."""
        return await client.post("/steering/enter-mode")

    @mcp.tool()
    async def exit_steering_mode() -> Any:
        """Stop the steering worker(s). A worker between tasks holds no model (each generation
        task exits its worker when done), so this frees at most the idle process's CUDA
        context; it also clears a worker left stranded by a crash."""
        return await client.post("/steering/exit-mode")

    @mcp.tool()
    async def stage_steering_setup(
        sae: Annotated[str, Field(description="SAE id (sae_...) or its display name, e.g. as list_saes shows it")],
        features: Annotated[list[StagedFeature], Field(description="1-20 features, each with 1-4 strengths to compare")],
        prompt_template: Annotated[Optional[str], Field(description="A stored prompt template, by name (e.g. 'Test_Increasing_Structure') or id; all its prompts are staged")] = None,
        prompts: Annotated[Optional[list[str]], Field(description="Prompt texts, when no template is named")] = None,
        model: Annotated[Optional[str], Field(description="Model id, name or repository id; must be the SAE's model. Omitted: the SAE's")] = None,
        max_new_tokens: Annotated[int, Field(description="Tokens to generate")] = 100,
        temperature: Annotated[float, Field(description="Sampling temperature; 0 = greedy")] = 0.7,
        top_p: Annotated[float, Field(description="Nucleus sampling threshold")] = 0.9,
        top_k: Annotated[int, Field(description="Top-k sampling (0 disables)")] = 50,
        seed: Annotated[Optional[int], Field(description="Random seed, for a reproducible comparison")] = None,
        combined_mode: Annotated[bool, Field(description="False (default) = Compare: every feature at every strength against the baseline. True = Blended: the features summed, one strength each")] = False,
        steering_on: Annotated[bool, Field(description="The page turns steering mode on when it applies the setup")] = True,
        note: Annotated[Optional[str], Field(description="A line for the operator, shown with the setup")] = None,
    ) -> Any:
        """STAGE a whole steering setup on the Steering page for the operator; runs nothing.

        The backend resolves and checks every name (the SAE is ready, the model is the SAE's, each feature is
        inside the SAE's width, the template exists) and refuses otherwise. The next time the operator opens or
        refreshes the Steering page it applies the newest unapplied setup (keeping their previous one to restore),
        turns steering on when asked, and shows a banner: the operator's only step left is Generate. In Compare
        mode one Generate runs every prompt, each feature at each of its strengths, beside the unsteered baseline.
        Tell the operator to refresh the Steering page and press Generate. Read it back with
        get_staged_steering_setup."""
        body = {
            "sae": sae,
            "model": model,
            "features": [f.model_dump(exclude_none=True) for f in features],
            "prompt_template": prompt_template,
            "prompts": prompts,
            "generation_params": {"max_new_tokens": min(max_new_tokens, settings.steering_max_new_tokens),
                                  "temperature": temperature, "top_p": top_p, "top_k": top_k, "seed": seed},
            "combined_mode": combined_mode,
            "steering_on": steering_on,
            "staged_by": "mcp",
            "note": note,
        }
        return await client.post("/steering/staged-setups", json_body=body)

    @mcp.tool()
    async def get_staged_steering_setup(
        setup_id: Annotated[Optional[str], Field(description="A staged setup's id; omitted reads the newest one the page has not applied yet")] = None,
    ) -> Any:
        """Read a staged steering setup: by id, or the newest not yet applied ({"setup": null} when none).
        `applied_at` is set once the Steering page applied it."""
        if setup_id is None:
            return await client.get("/steering/staged-setups/latest")
        return await client.get(f"/steering/staged-setups/{setup_id}")

    @mcp.tool()
    async def mark_staged_steering_setup_applied(
        setup_id: Annotated[str, Field(description="The staged setup's id")],
    ) -> Any:
        """Mark a staged setup applied, so the Steering page will not apply it (withdraws a setup staged by
        mistake). Idempotent; the page calls the same route when it applies one."""
        return await client.post(f"/steering/staged-setups/{setup_id}/apply")

    @mcp.tool()
    async def steer_compare(
        sae_id: Annotated[str, Field(description="miWorkbench SAE id (sae_xxxxxxxx). NOTE: a circuit-definition's mistudio_sae_id is miServer's DIFFERENT id form; no tool translates")],
        prompt: Annotated[str, Field(description="Prompt to generate from")],
        features: Annotated[list[SteerFeature], Field(description="Features to steer. Give each its own sae_id for cross-layer work; strengths sum on the residual stream")],
        model_id: Annotated[Optional[str], Field(description="miWorkbench model row id")] = None,
        max_new_tokens: Annotated[int, Field(description="Tokens to generate")] = 256,
        temperature: Annotated[float, Field(description="Sampling temperature; 0 = greedy")] = 0.7,
        top_p: Annotated[float, Field(description="Nucleus sampling threshold")] = 0.9,
        gpu: Annotated[str, Field(description=GPU_PARAM_DESCRIPTION)] = "auto",
        scope: Annotated[Literal["all", "generated"], Field(description="Positions steered (057): all = every position (as before); generated = only the tokens after the prompt")] = "all",
        controls: Annotated[bool, Field(description="Control arms (057): reversed_direction and random_direction_same_norm (seeds 0, 1) run beside the steered arm with the same prompt, scope and strength. Default on; off is recorded in the result")] = True,
        approval_request_id: Annotated[Optional[str], Field(description="The id a first call returned with status pending_approval; pass it, with the same arguments, once the operator approved")] = None,
    ) -> Any:
        """Run a steering comparison: 1-4 features, each generating steered output
        side-by-side with an unsteered baseline. GPU-heavy background task —
        returns task_id; poll get_steering_result. Strengths in [-300, 300].
        Results (057) carry `relative_push` per layer (|sum c_i d_i| / mean |h| of the unsteered arm over the
        scoped positions), `flags` (nonunit_decoder), and `arms` (the control arms, on by default).

        TIME BUDGET: the answer's `timeout_budget_seconds` is how long the
        task may take (steering time limit + seconds per token x max_new_tokens
        x (1 + max_new_tokens/1024) x generations; operator settings steering_timeout_seconds and
        steering_seconds_per_token). Keep polling at least that long.

        POLLING IS NOT OPTIONAL: get_steering_result releases an agent
        concurrency slot. Submit without ever polling and you wedge your own
        steering surface until the MCP process restarts.

        UNDER APPROVAL MODE the return shape CHANGES — you get
        {approval_request_id, status: "pending_approval"} instead of a
        task_id. Poll get_approval_status (always registered, category `read`);
        once approved, RE-CALL this tool with the same arguments plus
        approval_request_id — that call runs it and returns the task_id.
        Handle both shapes."""
        body = {
            "sae_id": sae_id,
            "model_id": model_id,
            "prompt": prompt,
            "selected_features": [f.model_dump() for f in features],
            "generation_params": _generation_params(max_new_tokens, temperature, top_p),
            "gpu": gpu,
            "include_unsteered": True,
            "scope": scope,
            "controls": controls,
        }
        return await _submit("steer_compare", "/steering/async/compare", body, approval_request_id)

    @mcp.tool()
    async def steer_sweep(
        sae_id: Annotated[str, Field(description="miWorkbench SAE id (sae_xxxxxxxx). NOTE: a circuit-definition's mistudio_sae_id is miServer's DIFFERENT id form; no tool translates")],
        prompt: Annotated[str, Field(description="Prompt to generate from")],
        feature_idx: Annotated[int, Field(description="Feature INDEX within the SAE (0..n_features-1) — not a row id")],
        layer: Annotated[int, Field(description="Transformer layer this feature lives on; must match the SAE's trained layer")],
        strength_values: Annotated[list[float], Field(description="Strengths to sweep, e.g. [1,2,5,10]. Read the generations to find your usable ceiling — output collapses well below the +/-300 bound")],
        model_id: Annotated[Optional[str], Field(description="miWorkbench model row id")] = None,
        max_new_tokens: Annotated[int, Field(description="Tokens to generate")] = 256,
        temperature: Annotated[float, Field(description="Sampling temperature; 0 = greedy")] = 0.7,
        top_p: Annotated[float, Field(description="Nucleus sampling threshold")] = 0.9,
        gpu: Annotated[str, Field(description=GPU_PARAM_DESCRIPTION)] = "auto",
        scope: Annotated[Literal["all", "generated"], Field(description="Positions steered (057): all = every position (as before); generated = only the tokens after the prompt")] = "all",
        controls: Annotated[bool, Field(description="Control arms (057): reversed_direction and random_direction_same_norm (seeds 0, 1) run beside the steered arm with the same prompt, scope and strength. Default off; off is recorded in the result")] = False,
        approval_request_id: Annotated[Optional[str], Field(description="The id a first call returned with status pending_approval; pass it, with the same arguments, once the operator approved")] = None,
    ) -> Any:
        """Dose-response sweep: one feature generated at each strength value.
        Each strength's result (057) carries relative_push, residual_norm and decoder_norm, and metrics
        reply_perplexity_unsteered (the reply under the model with every hook removed). Strengths outside
        [-300, 300] are refused, not clamped
        (e.g. [0, 5, 20, 50]). The definitive causal-validation tool. GPU-heavy
        background task — returns task_id; poll get_steering_result.

        TIME BUDGET: the answer's `timeout_budget_seconds` is how long the
        task may take (steering time limit + seconds per token x max_new_tokens
        x (1 + max_new_tokens/1024) x generations; operator settings steering_timeout_seconds and
        steering_seconds_per_token). Keep polling at least that long.

        POLLING IS NOT OPTIONAL: get_steering_result releases an agent
        concurrency slot. Submit without ever polling and you wedge your own
        steering surface until the MCP process restarts.

        UNDER APPROVAL MODE the return shape CHANGES — you get
        {approval_request_id, status: "pending_approval"} instead of a
        task_id. Poll get_approval_status (always registered, category `read`);
        once approved, RE-CALL this tool with the same arguments plus
        approval_request_id — that call runs it and returns the task_id.
        Handle both shapes."""
        body = {
            "sae_id": sae_id,
            "model_id": model_id,
            "prompt": prompt,
            "feature_idx": feature_idx,
            "layer": layer,
            # 057 FR-057.17: never clamped (a clamp changes what was asked); out of range refuses below.
            "strength_values": [float(s) for s in strength_values],
            "generation_params": _generation_params(max_new_tokens, temperature, top_p),
            "gpu": gpu,
            "scope": scope,
            "controls": controls,
        }
        over = [s for s in strength_values if abs(float(s)) > 300.0]
        if over:
            return {"refused": "steering_strength_out_of_range", "strengths": over, "bound": 300.0,
                    "next": "steer_sweep with every |strength| <= 300"}
        return await _submit("steer_sweep", "/steering/async/sweep", body, approval_request_id)

    @mcp.tool()
    async def steer_combined(
        sae_id: Annotated[str, Field(description="miWorkbench SAE id (sae_xxxxxxxx). NOTE: a circuit-definition's mistudio_sae_id is miServer's DIFFERENT id form; no tool translates")],
        prompt: Annotated[str, Field(description="Prompt to generate from")],
        features: Annotated[list[SteerFeature], Field(description="Features to steer. Give each its own sae_id for cross-layer work; strengths sum on the residual stream")],
        model_id: Annotated[Optional[str], Field(description="miWorkbench model row id")] = None,
        max_new_tokens: Annotated[int, Field(description="Tokens to generate")] = 256,
        temperature: Annotated[float, Field(description="Sampling temperature; 0 = greedy")] = 0.7,
        top_p: Annotated[float, Field(description="Nucleus sampling threshold")] = 0.9,
        gpu: Annotated[str, Field(description=GPU_PARAM_DESCRIPTION)] = "auto",
        scope: Annotated[Literal["all", "generated"], Field(description="Positions steered (057): all = every position (as before); generated = only the tokens after the prompt")] = "all",
        controls: Annotated[bool, Field(description="Control arms (057): reversed_direction and random_direction_same_norm (seeds 0, 1) run beside the steered arm with the same prompt, scope and strength. Default on; off is recorded in the result")] = True,
        approval_request_id: Annotated[Optional[str], Field(description="The id a first call returned with status pending_approval; pass it, with the same arguments, once the operator approved")] = None,
    ) -> Any:
        """Apply ALL selected features simultaneously in one generation pass
        (synergy testing). GPU-heavy background task — returns task_id.

        TIME BUDGET: the answer's `timeout_budget_seconds` is how long the
        task may take (steering time limit + seconds per token x max_new_tokens
        x (1 + max_new_tokens/1024) x generations; operator settings steering_timeout_seconds and
        steering_seconds_per_token). Keep polling at least that long.

        POLLING IS NOT OPTIONAL: get_steering_result releases an agent
        concurrency slot. Submit without ever polling and you wedge your own
        steering surface until the MCP process restarts.

        UNDER APPROVAL MODE the return shape CHANGES — you get
        {approval_request_id, status: "pending_approval"} instead of a
        task_id. Poll get_approval_status (always registered, category `read`);
        once approved, RE-CALL this tool with the same arguments plus
        approval_request_id — that call runs it and returns the task_id.
        Handle both shapes.


        MULTI-LAYER (015): give each feature its own `sae_id` to steer a
        cross-layer circuit — every feature steers through the SAE trained on
        ITS layer (own-layer rule; a layer/SAE mismatch is rejected, never
        mis-served). `features_applied` reports each member's layer + SAE so you
        can verify. VRAM envelope: each distinct SAE loads (~130 MB per 8k SAE).
        Compounding/cancellation across layers is surfaced by
        compute_cluster_allocation's hazards — check them before steering."""
        body = {
            "sae_id": sae_id,
            "model_id": model_id,
            "prompt": prompt,
            "selected_features": [f.model_dump() for f in features],
            "generation_params": _generation_params(max_new_tokens, temperature, top_p),
            "gpu": gpu,
            "include_baseline": True,
            "scope": scope,
            "controls": controls,
        }
        return await _submit("steer_combined", "/steering/async/combined", body, approval_request_id)

    @mcp.tool()
    async def get_steering_result(task_id: Annotated[str, Field(description="Steering task id returned by steer_compare/sweep/combined")]) -> Any:
        """Poll an async steering task. Returns status and, when completed, the
        generated outputs and metrics."""
        result = await client.get(f"/steering/async/result/{task_id}")
        # status is nested and terminal states are success/failure/revoked
        # (matching the backend's status_map) — releasing on the wrong key
        # leaked concurrency slots until the guardrail wedged (2026-07-14).
        state = (result.get("status") or {}).get("status") if isinstance(result.get("status"), dict) else result.get("status")
        if state in ("success", "failure", "revoked"):
            _inflight.discard(task_id)
        return result

    @mcp.tool()
    async def cancel_steering_task(task_id: Annotated[str, Field(description="Steering task id returned by steer_compare/sweep/combined")]) -> Any:
        """Cancel a running steering task and free its guardrail slot."""
        result = await client.delete(f"/steering/async/task/{task_id}")
        _inflight.discard(task_id)
        return result

    # `get_approval_status` used to be registered HERE, and only under MCP_STEERING_APPROVAL=true,
    # so with steering approval off (the deployed setting) no agent could read the probe-run or
    # model-load approvals that ARE gated. It now lives in `approvals.py`, category `read`,
    # registered unconditionally (MCP gap G10, 2026-10-21).
