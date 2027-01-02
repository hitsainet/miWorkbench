"""WSP experiments through MCP (category `wsp`; ENH-014 PW3a FR-3a.19, sweep rows B 143 and B 144; train W-ENH014c;
047a-wsp FTDD TD-1 to TD-5).

An experiment is a miForge run (repair, construct or inspect) on one of a probe's ready bundles, followed by
miWorkbench until its candidate has a verdict (`services/wsp_experiments.py`). `manage_wsp_experiment`:

* `start` — `POST /wsp/experiments`. The run needs MIFORGE'S operator: miForge files its own approval (`wsp_session`,
  or `wsp_session_external` for an external editor) and runs the start itself once approved. miWorkbench adds no
  gate of its own (IDL-54: the product that runs the action holds the approval). The answer carries that approval
  as the suite's `approval` (`decide_in: "miforge"`, `then: "server_runs"`) and names the poll: this tool's `get`.
* `list` — compact rows (`GET /wsp/experiments/rows`), newest first, one page (`limit` default 20, `offset`):
  find one by `miforge_run_id` (`wsp_…`) or `candidate_id` (`wspc_…`), or a probe's, narrowed by status, kind and
  mode; the runs started IN miForge on its bundles are included (`origin: miforge`). `full=true` (with `probe_id`)
  answers the whole experiments instead (`GET /wsp/experiments`), still paged.
* `get` — one experiment, refreshed from miForge: its status, miForge's approval, the run, the verdict; by
  `experiment_id`, or by `miforge_run_id` (looked up through the rows route).
* `evaluate` — ask for the verdict of a candidate that has none (`awaiting_evaluation`), or again for one whose
  `unmeasured` verdict never reached the scorer (miForge replaces it; an answered verdict is never re-scored). Each evaluation spends a use
  of every held-out set (P24), so the ROUTE waits for miWorkbench's operator: its 202 is relayed with
  `call_again_with`, and the re-call's header is spent by the route (D14 class 1, Q-C1 (a)).

The experiment itself is answered under `experiment` (TD-2): the driver's view carries miForge's approval as an
internal `approval` that is not the suite contract's, and at the answer's root it would be read as one.
"""
from __future__ import annotations

from typing import Annotated, Any, Literal, Optional

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from .. import families
from ..client import BackendError, MiWorkbenchClient
from ..config import MCPSettings
from ..result_language import STATUS_MAP, SUMMARY_MAX, next_step

TOOL = "manage_wsp_experiment"

#: miWorkbench's experiment ids (`models/wsp._wsx_id`).
EXPERIMENT_ID_PATTERN = r"^wsx_[0-9a-f]{12}$"

#: Contract statuses of a miForge approval that still waits (the poll step names this tool's `get`).
_WAITING = frozenset({"pending", "approved", "executing"})


def forge_approval(view: dict[str, Any]) -> Optional[dict[str, Any]]:
    """The suite contract's `approval` for the miForge approval an experiment relays, or `None` when it has none (a
    start miForge ran without one, or a run started in miForge whose approval this app never read)."""
    relayed = view.get("approval") if isinstance(view.get("approval"), dict) else {}
    approval_id, raw = relayed.get("approval_id"), relayed.get("status")
    status = STATUS_MAP.get(str(raw)) if raw is not None else None
    if not approval_id or status is None:
        return None
    action = relayed.get("action") if isinstance(relayed.get("action"), str) else "wsp_session"
    experiment = view.get("id")
    summary = {
        "pending": (f"miForge's {action} waits for the operator in miForge's Approvals view; miForge starts the run "
                    f"itself once approved. Poll {TOOL}(action=\"get\", experiment_id=\"{experiment}\"); never "
                    "re-submit, and you cannot approve it."),
        "approved": f"The operator approved miForge's {action}; miForge starts the run. Poll {TOOL} get.",
        "executing": f"The operator approved miForge's {action}; it is starting. Poll {TOOL} get.",
        "executed": f"The operator approved miForge's {action} and miForge started the run once.",
        "rejected": f"The operator rejected miForge's {action}; the experiment is refused. Do not re-submit it.",
        "expired": f"miForge's {action} expired undecided; start a new experiment if it is still needed.",
        "failed": f"miForge's {action} was approved and failed when it ran; read the experiment's error.",
    }[status]
    out: dict[str, Any] = {"id": str(approval_id)[:128], "status": status, "decide_in": "miforge",
                           "then": "server_runs", "action": action, "summary": summary[:SUMMARY_MAX]}
    if isinstance(relayed.get("expires_at"), str):
        out["expires_at"] = relayed["expires_at"]
    reason = view.get("error")
    if status in ("rejected", "failed", "expired") and isinstance(reason, str) and reason:
        out["reason"] = reason
    return out


def experiment_answer(view: Any) -> Any:
    """The answer for an experiment view (TD-2, TD-3): `{"experiment": view}`, plus miForge's approval as the suite's
    `approval`, and the poll first in `next_steps` while the experiment is open."""
    if not isinstance(view, dict) or "id" not in view:
        return view
    out: dict[str, Any] = {"experiment": view}
    approval = forge_approval(view)
    if approval is not None:
        out["approval"] = approval
    if view.get("open") or (approval is not None and approval["status"] in _WAITING):
        out["next_steps"] = [next_step(TOOL, {"action": "get", "experiment_id": view["id"]},
                                       f"the experiment is {view.get('status')}; read it again later (miForge's "
                                       "decision, the run's progress, the verdict) and never re-submit")]
    return out


def submission_answer(answer: Any) -> Any:
    """A submitted program's answer: miForge's pending approval as the suite's `approval` (decide_in miforge, then
    server_runs), saying where its run will appear."""
    if not isinstance(answer, dict):
        return answer
    relayed = answer.get("approval") if isinstance(answer.get("approval"), dict) else None
    if relayed is None:
        return answer
    status = STATUS_MAP.get(str(relayed.get("status"))) or "pending"
    action = relayed.get("action") or "wsp_session"
    approval: dict[str, Any] = {
        "id": str(relayed.get("approval_id"))[:128], "status": status, "decide_in": "miforge", "then": "server_runs",
        "action": action,
        "summary": (f"miForge's {action} waits for the operator in miForge's Approvals view; miForge runs the program "
                    f"once approved, and the run appears in {TOOL}(action=\"list\") as started in miForge. Never "
                    "re-submit, and you cannot approve it.")[:SUMMARY_MAX]}
    if isinstance(relayed.get("expires_at"), str):
        approval["expires_at"] = relayed["expires_at"]
    return {**answer, "approval": approval}


def forge_unavailable(exc: BackendError) -> Optional[dict[str, Any]]:
    """A route's 503 `miforge_unavailable` as the shared `unavailable` answer; `None` for any other error."""
    detail = exc.detail if isinstance(exc.detail, dict) else {}
    if exc.status_code == 503 and detail.get("unavailable") == "miforge":
        return {"unavailable": "miforge", "reason": str(detail.get("reason") or detail.get("message") or "miForge did "
                                                        "not answer"),
                "filed": False, "note": "Nothing was filed or started."}
    return None


def register(mcp: MCPServer, client: MiWorkbenchClient, settings: MCPSettings) -> None:
    @mcp.tool()
    async def manage_wsp_experiment(
        action: Annotated[Literal["start", "list", "get", "evaluate", "rescore", "rescores", "submit"], Field(
            description="start a miForge run on a ready bundle (miForge's operator decides), list a probe's "
                        "experiments, get one, evaluate a candidate that has no verdict (waits for approval), "
                        "rescore a verdicted candidate and its controls with new settings (waits for approval), "
                        "read its rescores (each with per-group results), submit a hand-written program like the "
                        "experiment's run (miForge's operator decides)")],
        probe_id: Annotated[Optional[str], Field(min_length=1, max_length=64, description="start, list: the probe (pm_…)")] = None,
        bundle_id: Annotated[Optional[str], Field(min_length=1, max_length=64, description="start: one of the probe's ready bundles (build_wsp_bundle)")] = None,
        lens_slug: Annotated[Optional[str], Field(min_length=1, max_length=256, description="list: a J-Lens's experiments, those on its J-Lens WSP bundles (list_jlens_wsp_bundles); a J-Lens experiment has no probe")] = None,
        kind: Annotated[Optional[Literal["inspect", "repair", "construct", "create"]], Field(description="start: what miForge does (construct is miForge's create)")] = None,
        task: Annotated[Optional[str], Field(min_length=1, max_length=4000, description="start: the editor's task, in words")] = None,
        objective: Annotated[Optional[str], Field(min_length=1, max_length=4000, description="start: what the run is for, in words; shown to miForge's operator (required by miForge)")] = None,
        endpoint_id: Annotated[Optional[str], Field(min_length=1, max_length=128, description="start: miForge's editor endpoint (forge_wsp_list_endpoints)")] = None,
        primary_sets: Annotated[Optional[list[str]], Field(min_length=1, max_length=64, description="start: the bundle's held-out sets the verdict is judged on; rescore: judge on these instead")] = None,
        min_gain_pp: Annotated[Optional[float], Field(ge=0, le=50, description="rescore: the AUROC gain floor, in points (a setting left out keeps the run's)")] = None,
        guards: Annotated[Optional[list[dict[str, Any]]], Field(max_length=64, description="rescore: [{metric, set, tolerance}]; replaces the run's guards")] = None,
        B: Annotated[Optional[int], Field(ge=100, le=100_000, description="rescore: bootstrap resamples")] = None,  # noqa: N803 - the run contract's name
        program: Annotated[Optional[str], Field(min_length=1, max_length=1 << 20, description="submit: the program's Python source (miForge's program-mode API; forge_wsp_get_program shows an editor's)")] = None,
        support_kind: Annotated[Optional[Literal["practice", "practice_train"]], Field(description="submit: the support set the program is built on (default practice_train)")] = None,
        mode: Annotated[Optional[Literal["session", "program"]], Field(description="start: session (default) or program")] = None,
        options: Annotated[Optional[dict[str, Any]], Field(description="start: miForge's own budgets, change_limits and observation_tools, and A2's scope, guards, min_gain_pp and fitting, as miForge names them")] = None,
        experiment_id: Annotated[Optional[str], Field(pattern=EXPERIMENT_ID_PATTERN, description="get, evaluate, rescore, rescores, submit: the experiment (wsx_…)")] = None,
        miforge_run_id: Annotated[Optional[str], Field(min_length=1, max_length=64, description="list: only this miForge run (wsp_…); get: the experiment of this run, instead of experiment_id")] = None,
        candidate_id: Annotated[Optional[str], Field(min_length=1, max_length=64, description="list: only the experiment whose run made this candidate (wspc_…)")] = None,
        status: Annotated[Optional[str], Field(min_length=1, max_length=24, description="list: only this status (verdicted, running, failed, ...)")] = None,
        limit: Annotated[Optional[int], Field(ge=1, le=200, description="list: page size, newest first (default 20)")] = None,
        offset: Annotated[Optional[int], Field(ge=0, description="list: rows to skip (the previous answer's next_offset)")] = None,
        full: Annotated[Optional[bool], Field(description="list: answer whole experiments, not compact rows (needs probe_id; large)")] = None,
        approval_request_id: Annotated[Optional[str], Field(description=families.APPROVAL_ID_DESCRIPTION)] = None,
    ) -> Any:
        """A probe's weight-space experiments (ENH-010): miForge edits a probe's weights against one of its bundles,
        and miWorkbench follows the run until its candidate has a verdict, then `import_wsp_candidate(experiment_id)`
        imports it as a new probe.

        `start` checks the bundle (ready, this probe's), the primary sets and the bundle's sensitivity, then asks
        miForge, whose OPERATOR decides: the answer's `approval` has `decide_in: "miforge"` and miForge runs the start
        itself once approved, so never call start again for it; poll with `get`. `list` finds a probe's experiments,
        those started in miForge included, as compact rows (a J-Lens's with `lens_slug`) (one page, `limit` default 20, `next_offset` for the next);
        find one run's experiment with `miforge_run_id` (`wsp_…`) or `candidate_id` (`wspc_…`), or `get` it directly
        with `miforge_run_id`. The list is complete only when `next_offset` is null (20 rows a page by default; pass
        it as `offset` for the next). `full=true` answers whole experiments and needs `probe_id`. `evaluate` (an `awaiting_evaluation` experiment, or a `verdicted` one whose `unmeasured` verdict never reached the scorer; an answered verdict is never re-scored) spends a use of every
        held-out set, so it waits for miWorkbench's operator: re-call with the same arguments plus
        `approval_request_id` once approved. `rescore` (a candidate with an answered verdict) scores it and its controls
        again with new settings (`primary_sets`, `min_gain_pp`, `guards`, `B`; at least one) without the editor: a NEW
        verdict beside the run's, never replacing it; it spends held-out uses, so it waits for approval as `evaluate`
        does, then runs on the `wsp` worker. `rescores` reads them from miForge, newest first, each naming its
        `rescore` settings, with per set its results by prompt group (`groups`) when the scorer declared one.
        `submit` sends a hand-written `program`, scored like the experiment's run; miForge's operator decides it
        (`decide_in: "miforge"`) and its run then appears in `list` as started in miForge. With miForge not configured or not answering, a start or an evaluation
        answers `{"unavailable": "miforge", ...}` and nothing is filed. The experiment is under `experiment`."""
        given = {"probe_id": probe_id, "lens_slug": lens_slug, "bundle_id": bundle_id, "kind": kind, "task": task, "objective": objective,
                 "endpoint_id": endpoint_id, "primary_sets": primary_sets, "mode": mode, "options": options, "experiment_id": experiment_id,
                 "approval_request_id": approval_request_id, "miforge_run_id": miforge_run_id,
                 "candidate_id": candidate_id, "status": status, "limit": limit, "offset": offset, "full": full,
                 "min_gain_pp": min_gain_pp, "guards": guards, "B": B, "program": program,
                 "support_kind": support_kind}
        refused = families.check(TOOL, action, given)
        if refused:
            return refused
        try:
            if action == "start":
                body: dict[str, Any] = {**(options or {}), "probe_id": probe_id, "bundle_id": bundle_id, "kind": kind,
                                        "task": task, "objective": objective, "endpoint_id": endpoint_id,
                                        "primary_sets": primary_sets}
                if mode is not None:
                    body["mode"] = mode
                return experiment_answer(await client.post("/wsp/experiments", json_body=body))
            if action == "list":
                filters = {k: v for k, v in {"miforge_run_id": miforge_run_id, "candidate_id": candidate_id,
                                             "status": status, "kind": kind, "mode": mode, "limit": limit,
                                             "offset": offset}.items() if v is not None}
                if full:
                    if lens_slug is not None:
                        return families._refusal("argument_not_for_action", TOOL, action,
                                                 f"{TOOL}(action='list', full=true) reads one probe; list a J-Lens's "
                                                 "experiments as rows (drop full) and get each one.",
                                                 argument="lens_slug")
                    if probe_id is None:
                        return families._refusal("argument_missing_for_action", TOOL, action,
                                                 f"{TOOL}(action='list', full=true) needs 'probe_id'.",
                                                 argument="probe_id")
                    return await client.get("/wsp/experiments", probe_id=probe_id, **filters)
                if probe_id is None and lens_slug is None and miforge_run_id is None and candidate_id is None:
                    return families._refusal("argument_missing_for_action", TOOL, action,
                                             f"{TOOL}(action='list') needs 'probe_id', 'lens_slug', 'miforge_run_id' "
                                             "or 'candidate_id'.", argument="probe_id")
                if probe_id is not None:
                    filters["probe_id"] = probe_id
                if lens_slug is not None:
                    filters["lens_slug"] = lens_slug
                return await client.get("/wsp/experiments/rows", **filters)
            if action == "get":
                if (experiment_id is None) == (miforge_run_id is None):
                    return families._refusal("argument_missing_for_action", TOOL, action,
                                             f"{TOOL}(action='get') needs exactly one of 'experiment_id' or "
                                             "'miforge_run_id'.", argument="experiment_id")
                if experiment_id is None:
                    found = await client.get("/wsp/experiments/rows", miforge_run_id=miforge_run_id, limit=1)
                    rows = found.get("rows") if isinstance(found, dict) else None
                    if not rows:
                        return {"refused": "experiment_not_found",
                                "message": f"no experiment follows miForge run {miforge_run_id}",
                                "next": [next_step(TOOL, {"action": "list", "miforge_run_id": miforge_run_id},
                                                   "check the run id; a run started in miForge appears once its "
                                                   "bundle is this app's")]}
                    experiment_id = rows[0]["id"]
                return experiment_answer(await client.get(f"/wsp/experiments/{experiment_id}"))
            if action == "rescores":
                return await client.get(f"/wsp/experiments/{experiment_id}/rescores")
            if action == "submit":
                submitted: dict[str, Any] = {"program": program}
                if support_kind is not None:
                    submitted["support_kind"] = support_kind
                return submission_answer(await client.post(f"/wsp/experiments/{experiment_id}/submissions",
                                                           json_body=submitted))
            if action == "rescore":
                settings = {k: v for k, v in {"primary_sets": primary_sets, "min_gain_pp": min_gain_pp,
                                              "guards": guards, "B": B}.items() if v is not None}
                if not settings:
                    return families._refusal("argument_missing_for_action", TOOL, action,
                                             f"{TOOL}(action='rescore') changes at least one of 'primary_sets', "
                                             "'min_gain_pp', 'guards' or 'B'.", argument="min_gain_pp")
                answer = await client.post(f"/wsp/experiments/{experiment_id}/rescore", json_body=settings,
                                           headers=families.headers(approval_request_id))
                relayed = families.relayed(TOOL, answer)
                if relayed is not answer:
                    return relayed
                if isinstance(answer, dict) and answer.get("task_id"):
                    answer = {**answer, "next_steps": [
                        next_step("get_task_status", {"task_id": answer["task_id"]},
                                  "the re-score runs on the wsp worker; read it when it completes"),
                        next_step(TOOL, {"action": "rescores", "experiment_id": experiment_id},
                                  "the re-score's verdict, with per-group results")]}
                return answer
            answer = await client.post(f"/wsp/experiments/{experiment_id}/evaluate",
                                       headers=families.headers(approval_request_id))
        except BackendError as exc:
            down = forge_unavailable(exc) if action in ("start", "evaluate", "rescore", "rescores", "submit") else None
            if down is not None:
                return down
            return families.refused_recall(TOOL, approval_request_id, exc)
        relayed = families.relayed(TOOL, answer)
        return relayed if relayed is not answer else experiment_answer(answer)
