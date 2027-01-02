"""
J-space interventions as a background task (BR-016..018).

WHY THIS FILE EXISTS. `jlens_intervention.py` had NO route, NO MCP tool and NO
UI — the four primitives, the control construction and the clamp were fully
implemented and unit-tested while nothing in the product could run one. The
suite was green because every test imported the module directly.

THE CONTROL IS RUN HERE, NOT OPTIONALLY (BR-018). Both arms run on the same
prompt, the same layers and the same positions, and the finding is the DIFFERENCE
— `excess_top1_over_control`, with both sides visible. The raw intervened rate is
not a finding and is never returned without the control it is meaningless
without. The control's directions are unit-norm, so the intervened direction is
scaled to unit norm too; otherwise the arms differ in magnitude and the
comparison measures that instead.

RUNG 2, AND THIS DOCSTRING ONCE SAID OTHERWISE. The first implementation applied
a primitive to a captured activation, pushed the result through the Jacobian
transport, and reported the mean displacement in lens space — rung 1, and a
number that `jlens_causal.py` shows was independent of the prompt entirely. What
runs now perturbs inside the model's own forward pass, lets it continue, and
scores the target token's RANK in the model's real output over many trials with
Wilson intervals, which is what the source paper measures. `InterventionResult`,
`control_outcome` and `excess_over_control` are all from the old shape and none
of them exist any more.
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any, Dict, List, Optional

from ..core.celery_app import celery_app
from ..services.gpu_placement import AUTO
from .task_heartbeat import beat
from . import jlens_progress
from ..core.cancellation import refuses_terminal_row
from .gpu_job import gpu_job

logger = logging.getLogger(__name__)

#: How the control is built (BR-018, ENH-016 B1; 057 FR-057.29): seeded orthonormal unit directions
#: (`ml.random_controls.random_subspace_same_norm`, construction `qr_gaussian/1`), and each row moves along one by the
#: distance the intervention moved that row (`jlens_intervention.control_displacement`).
CONTROL_CONSTRUCTION = "qr_gaussian/1_unit_direction_displacement_matched"


def control_seeds(control_seed: int) -> List[int]:
    """057 FR-057.29: every run measures its control under TWO seeds, `control_seed + 0` and `control_seed + 1`
    (`CONTROL_SEEDS`; seeds 0 and 1 by default), and reports both, so one lucky draw cannot carry the comparison."""
    from ..ml.random_controls import CONTROL_SEEDS

    return [int(control_seed) + int(s) for s in CONTROL_SEEDS]


def _piece_names(tokenizer, ids) -> List[str]:
    """Decoded subwords, or their ids as strings when decode misbehaves.

    THESE GO INTO `interventions.json`. A tokenizer whose `decode` returns
    anything but a string makes `json.dumps` raise inside
    `record_intervention_result` — and the worker downgrades a filing failure to
    a warning, on the correct principle that the expensive half must survive the
    cheap half. The consequence is that a COMPLETED rung-2 GPU measurement is
    silently never filed, for a cosmetic reason. The endpoint already guards
    this in `_name_pieces`; the worker did not.
    """
    try:
        names = [tokenizer.decode([i]) for i in ids]
    except Exception:  # noqa: BLE001 - a label must not cost a measurement
        return [str(int(i)) for i in ids]
    if not all(isinstance(x, str) for x in names):
        return [str(int(i)) for i in ids]
    return names


def per_prompt_row(index: int, baseline_rank: Optional[int], intervened_rank: Optional[int],
                   control_ranks: List[Optional[int]], seeds: List[int], baseline_top: Optional[str],
                   intervened_top: Optional[str], control_tops: List[Optional[str]]) -> Dict[str, Any]:
    """One prompt's figures (demo gap G2): each arm's target rank (0 = top-1; None = outside the top 50 examined) and
    top-1 token, and the hit flags the aggregate counts (top-1: rank 0; top-5: rank < 5). The headline control is the
    first seed's, as in the aggregate."""
    def hit(rank: Optional[int], within: int) -> bool:
        return rank is not None and rank < within

    control_rank = control_ranks[0] if control_ranks else None
    return {
        "index": index,
        "baseline_rank": baseline_rank, "intervened_rank": intervened_rank, "control_rank": control_rank,
        "control_ranks": [{"seed": s, "rank": r} for s, r in zip(seeds, control_ranks)],
        "baseline_top_token": baseline_top, "intervened_top_token": intervened_top,
        "control_top_token": control_tops[0] if control_tops else None,
        "baseline_hit_top1": hit(baseline_rank, 1), "intervened_hit_top1": hit(intervened_rank, 1),
        "control_hit_top1": hit(control_rank, 1),
        "baseline_hit_top5": hit(baseline_rank, 5), "intervened_hit_top5": hit(intervened_rank, 5),
        "control_hit_top5": hit(control_rank, 5),
    }


def _clamp_record(clamp: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The clamp as provenance: what was held, where, and that it actually ran."""
    if not clamp:
        return None
    return {
        "tokens": clamp["tokens"],
        "token_ids": clamp["token_ids"],
        "layers": clamp["layers"],
        "positions": "all",
        "held_at": "clean-pass values, intervened and control arms",
        "basis": clamp.get("basis"),
        "convention": ("U = token_direction(mean of each token's pieces, basis) per clamp layer, "
                       "the same basis as the primitives; least-norm correction of U h"),
        "hook_applications": clamp["applied"],
    }


@celery_app.task(
    name="src.workers.jlens_intervention_tasks.run_intervention",
    bind=True,
    max_retries=0,
)
@refuses_terminal_row("jlens_task", None)
@gpu_job("jlens_intervention")
@jlens_progress.owns_its_failure
def run_intervention_task(
    self,
    model_id: str,
    prompt: str,
    primitive: str,
    #: None: the lens's WORKSPACE BAND from its band report (ENH-016 B1, the
    #: paper swaps across a band of workspace layers); refused when there is
    #: no lens or no band.
    layers: Optional[List[int]] = None,
    #: EXTRA PROMPTS FOR THE SAME EXPERIMENT. The paper reports a FRACTION of
    #: trials — 50 two-hop prompts, 192 swap trials — never one number from one
    #: prompt. A single trial has no interval and cannot be separated from its
    #: control; `prompt` alone is accepted and reported as n=1, which the Wilson
    #: interval will correctly render as almost no information.
    prompts: Optional[List[str]] = None,
    #: The token whose RANK is scored. Defaults to `direction_token`: steering
    #: along a direction and asking whether that token surfaces is the common
    #: case. A coordinate swap wants them different — push direction A, ask
    #: whether answer B arrives.
    target_token: Optional[str] = None,
    direction: Optional[List[float]] = None,
    direction_token: Optional[str] = None,
    strength: float = 1.0,
    k: int = 1,
    control_seed: int = 0,
    #: "all" (default, the paper's) | "prompt" | "last" | explicit ints.
    positions: Any = None,
    artifact_id: Optional[str] = None,
    #: "jacobian_pullback" (v = J_l^T u, per layer; default with a lens) or
    #: "unembedding" (u, the mean W_U row; default without one).
    direction_basis: Optional[str] = None,
    #: What the endpoint resolved: "auto", or the UUID of the card the caller
    #: named. A card that cannot be used fails the task with the reason.
    gpu_request: str = AUTO,
    #: PAIRED-RUN CLAMPING (BR-016, 025 task 2.3). These tokens' lens coordinates are
    #: held at their CLEAN-pass values at every position of `clamp_layers`, in the
    #: intervened and control arms. Both or neither.
    clamp_tokens: Optional[List[str]] = None,
    clamp_layers: Optional[List[int]] = None,
    #: What the route's gate judged (050 FTDD 6.4): the lens by slug and digest. Re-checked before any card is
    #: claimed; a run naming a lens without one is refused (`gate_ticket_missing`).
    gate_ticket: Optional[Dict[str, Any]] = None,
    #: The swap-demo run (`jsr_…`) this task is a dispatch of: its figures are written into that run's row when done.
    swap_demo_run_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Run one intervention AND its size-matched control, and report the excess.

    `control_seed` is required in practice for the same reason it is on the band
    report: "a random direction" is not a control, "k random directions from
    seed s" is, and a control nobody can reconstruct is not one.
    """
    import torch

    from ..core.database import get_sync_db
    from ..models.model import Model
    from ..services import jlens_gate
    from ..services.jlens_gate import PathClass
    from ..core.config import settings
    from ..services.jlens_artifact_service import JLensArtifactService
    from ..services.jlens_causal import CausalReport, Trial
    from ..services.jlens_intervention import (
        Primitive,
        apply_additive,
        apply_coordinate_swap,
        apply_projective_ablation,
        build_control,
        control_displacement,
        default_layers_from_band,
        default_swap_layers,
        resolve_positions,
        token_direction,
        DIRECTION_BASES,
        MAX_SWAP_COSINE,
        SWAP_FORMULA,
        MEASURED_POSITIONS,
        DirectionsTooSimilar,
    )
    from ..services.jlens_model_registry import (
        ModelNotAvailable,
        estimate_weights_mb,
        load_for_readout,
    )
    from ..services.jlens_readout_service import (
        IdentityTransport,
        JacobianTransport,
        ReadoutService,
        check_readout_budget,
    )

    try:
        chosen = Primitive(primitive)
    except ValueError as exc:
        raise ValueError(
            f"unknown primitive {primitive!r}; one of "
            f"{[p.value for p in Primitive]}"
        ) from exc

    # EVERY NAME THE `finally` RELEASES EXISTS BEFORE ANYTHING CAN RAISE, and the
    # load is inside the guarded block: a CUDA OOM part-way through
    # `from_pretrained` leaves allocations on the card.
    placement = None
    loaded = None
    try:
        with get_sync_db() as db:
            record = db.query(Model).filter(Model.id == model_id).first()
            if record is None:
                raise ValueError(f"No model with id {model_id!r}")
            # THE GATE AGAIN, NOW (050 FR-050.8): it can have changed while this waited in the queue.
            gate = jlens_gate.worker_recheck(gate_ticket, record, PathClass.INTERVENTION, uses_lens=bool(artifact_id))

            self.update_state(state="PROGRESS", meta=beat({"stage": "loading_model"}))
            # ON THE CARD THE CALLER CHOSE, or the one Auto picks against the
            # memory free now. This was `"cuda" if available` — the CURRENT
            # device, index 0. Released in the `finally` below — and the release
            # drops this frame's reference FIRST, because `clear_cache` runs gc
            # and `empty_cache` immediately, and a live reference here means
            # neither frees anything.
            #
            # MAY SPLIT: every perturbing hook moves its vector to the hidden
            # state's own device, and every forward's ids go to the embedding's
            # card (`service.capture_device`).
            placement = jlens_progress.place_on_card(
                self.request.id,
                gpu_request,
                required_mb=estimate_weights_mb(record),
                allow_shard=True,
            )
            try:
                loaded = load_for_readout(record, placement=placement)
            except ModelNotAvailable as exc:
                raise ValueError(str(exc)) from exc

        # RESOLVED FOR PROVENANCE AND VALIDATION, not for measurement. Building it
        # runs the artifact's publish gate, so an unvalidated lens cannot be used to
        # justify an intervention; `lens_type` is then recorded with the result. The
        # measurement itself happens inside the model, not through the transport.
        if artifact_id:
            from ..api.v1.endpoints.jlens import _jacobian_transport

            transport = _jacobian_transport(loaded, artifact_id, use="intervention")
        else:
            transport = IdentityTransport()

        service = ReadoutService(
            model=loaded.model,
            tokenizer=loaded.tokenizer,
            structure=loaded.structure,
            unembedding=loaded.unembedding,
            model_name=loaded.name,
        )

        # THE BASIS (ENH-016 B1). The paper's lens vector is `v_t = J_l^T u_t`;
        # a raw unembedding row is the logit lens's direction, not the J-lens's.
        if direction_basis is None:
            direction_basis = "jacobian_pullback" if artifact_id else "unembedding"
        if direction_basis not in DIRECTION_BASES:
            raise ValueError(
                f"direction_basis {direction_basis!r}: one of {list(DIRECTION_BASES)}"
            )
        if direction_basis == "jacobian_pullback" and not artifact_id:
            raise ValueError(
                "direction_basis 'jacobian_pullback' needs a Jacobian lens: name "
                "artifact_id, or use direction_basis 'unembedding'"
            )

        n_layers = int(loaded.structure.num_layers)

        # DEFAULT LAYERS: THE WORKSPACE BAND (ENH-016 B1). No count is derived
        # from the stack: the band is this model's own measurement, or the
        # caller names the layers.
        layers_source = "requested"
        if not layers:
            band_layers = None
            if artifact_id:
                from ..services.jlens_band_service import load_band_report

                from ..services.jlens_artifact_service import lens_key_for

                ref = JLensArtifactService(settings.jlens_artifacts_dir).find(lens_key_for(loaded.name, artifact_id))
                if ref is not None:
                    band_layers = default_layers_from_band(load_band_report(ref.directory))
                if band_layers:
                    band_layers = list(transport.covers(band_layers))
            if not band_layers:
                raise ValueError(
                    "layers are required: no workspace band is recorded for this "
                    "lens (compute_jlens_band_report derives one), or no "
                    "artifact_id was named. Name the layers to intervene at."
                )
            layers = band_layers
            layers_source = "workspace_band"
        layers = list(layers)
        out_of_range = [l for l in layers if l < 0 or l >= n_layers]
        if out_of_range:
            raise ValueError(f"layers {out_of_range} outside range 0..{n_layers - 1}")

        # ---------------------------------------------------------- the clamp
        # HELD COORDINATES (BR-016). A coordinate is a token's direction in the
        # SAME BASIS the primitives use (ENH-016 train fix b): the mean of its
        # pieces' unembedding rows, normalised (`unembedding`), or the J-lens
        # pullback `J_l^T u` at each clamp layer (`jacobian_pullback`). It used
        # to be the raw W_U row of the FIRST piece, so a pullback-basis run held
        # logit-lens coordinates and a multi-piece token held only its first
        # piece. Resolved before any pass, so a malformed clamp refuses rather
        # than running a different experiment.
        clamp = None
        if bool(clamp_tokens) != bool(clamp_layers):
            raise ValueError("clamp_tokens and clamp_layers go together")
        if clamp_tokens:
            bad = [l for l in clamp_layers if l < 0 or l >= n_layers]
            if bad:
                raise ValueError(f"clamp_layers {bad} outside range 0..{n_layers - 1}")
            clamp_pieces = []
            for tok in clamp_tokens:
                ids = service.tokenizer.encode(tok, add_special_tokens=False)
                if not ids:
                    raise ValueError(f"clamp token {tok!r} tokenises to nothing")
                clamp_pieces.append([int(i) for i in ids])
            clamp_ids = [p[0] for p in clamp_pieces]  # recorded as before: the first piece
            if direction_basis == "jacobian_pullback":
                uncovered = sorted(set(clamp_layers) - set(transport.covers(clamp_layers)))
                if uncovered:
                    raise ValueError(
                        f"clamp_layers {uncovered} are not fitted in artifact {artifact_id!r}; "
                        "a jacobian_pullback coordinate needs the lens at that layer"
                    )
            U_by_layer = {}
            for L in sorted(set(clamp_layers)):
                U = torch.stack([
                    token_direction(service.W_U, pieces, direction_basis, L, transport)
                    for pieces in clamp_pieces
                ]).to(torch.float32)  # [m, d], CPU (token_direction returns CPU)
                if torch.linalg.matrix_rank(U @ U.T) < len(clamp_pieces):
                    raise ValueError(
                        "the clamped coordinates are linearly dependent (a repeated token?); "
                        "their values cannot all be held at once"
                    )
                U_by_layer[L] = U
            clamp = {
                "tokens": list(clamp_tokens),
                "token_ids": clamp_ids,
                "layers": sorted(set(clamp_layers)),
                "basis": direction_basis,
                "U": U_by_layer,
                "modules": {L: loaded.structure.layers_module[L] for L in set(clamp_layers)},
                "applied": 0,
                "clean_cache": {},
            }

        # THE LENS MUST COVER THE LAYERS IT IS BEING CREDITED FOR.
        #
        # `artifact_id` is provenance: supplying it appends an `evidence_rung: 2`
        # record to that lens's `interventions.json`, the file that travels to
        # HuggingFace and into a serving runtime. The perturbation happens in the
        # residual stream and works at ANY layer, so nothing here used to stop a
        # swap at layers the artifact was never fitted for from being filed
        # against it — gemma-4-12b-it is fitted at L42-45 of 48, and a swap at
        # L18-63 would run, succeed, and be recorded as though the lens
        # justified it. That is false provenance, and this repo has already
        # shipped it once: an additive steer ran under the `coordinate_swap`
        # name and was written into `interventions.json` as such.
        #
        # REFUSED ONLY ON THE FILED PATH. Without `artifact_id` nothing is being
        # credited and an exploratory swap at any layer stays legitimate.
        if artifact_id:
            uncovered = sorted(set(layers) - set(transport.covers(layers)))
            if uncovered:
                raise ValueError(
                    f"layers {uncovered} are not fitted in artifact "
                    f"{artifact_id!r}, so it cannot be credited for an "
                    "intervention there. Drop artifact_id to run this as an "
                    "exploratory intervention, or choose layers the lens covers."
                )

        # THE SCALE-DERIVED BUDGET, ENFORCED WHERE THE MODEL IS. `MAX_INTERVENED_LAYERS`
        # is a flat 64 and never binds on anything this project runs, and the
        # browser's quarter-of-the-stack cap protects only clicks — an MCP agent
        # calling with every layer of a 26-layer model hooked the whole stack at
        # strength 1, which is the oversteer BR-017 v0.2 exists to prevent.
        #
        # `default_swap_layers` is the derivation, and it had no production
        # caller in EITHER language until this: the browser re-derived the same
        # quarter in TypeScript, so the rule lived in two places that could
        # disagree and in neither place that a non-browser caller reaches.
        #
        # A WARNING, NOT A REFUSAL. A deliberate whole-stack intervention is a
        # legitimate experiment; an accidental one is the common case, and the
        # difference is only knowable to the caller.
        budget = default_swap_layers(n_layers)
        if len(layers) > budget:
            logger.warning(
                "Intervening at %d of %d layers, above the scale-derived budget "
                "of %d (a quarter of the stack). Swaps and steers oversteer "
                "easily at this width on small models.",
                len(layers),
                n_layers,
                budget,
            )
            over_budget = {"requested": len(layers), "budget": budget}
        else:
            over_budget = None

        # BUDGETED AGAINST THE PROMPT THAT WILL ACTUALLY RUN. `prompt` is only
        # the trial set when `prompts` is absent — otherwise it is discarded a
        # few lines below, and checking it was checking a string this run never
        # touches. The LONGEST is the bound, because every trial pays its own
        # forward passes and one long entry costs what a long `prompt` would.
        budgeted = max(list(prompts) if prompts else [prompt], key=len)
        encoded = service.tokenizer(budgeted, return_tensors="pt")
        input_ids = encoded["input_ids"].to(service.capture_device)
        n_positions = int(input_ids.shape[-1])
        check_readout_budget(n_positions, len(layers), service.d_model)

        # NO CAPTURE PASS. The lens-space version needed the residuals to transport
        # them; this one perturbs inside the model's own forward pass and never sees
        # them, so capturing would be a full extra pass whose result is discarded.

        # THE DIRECTION'S OWN PIECES. The disclosure below used to be derived
        # from the TARGET alone while describing how the DIRECTION was built —
        # so a swap from a multi-piece token to a single-token partner reported
        # `is_multi_token: False` and filed a recipe claiming the older
        # single-token form, while the direction actually applied was a mean of
        # two rows. The mirror case wrote a caveat sentence that was simply
        # false. Both land in `interventions.json`, which travels.
        direction_pieces: List[str] = []
        direction_ids: List[int] = []
        if direction is None and direction_token:
            # A TOKEN'S DIRECTION IS ITS UNEMBEDDING ROW. Resolved here rather than
            # in the browser: the client has neither W_U nor any way to produce a
            # d_model vector, which is why this surface had no UI.
            ids = service.tokenizer.encode(direction_token, add_special_tokens=False)
            if not ids:
                raise ValueError(
                    f"{direction_token!r} does not tokenise to anything; there is "
                    "no direction to intervene along"
                )
            # A MULTI-PIECE WORD IS STILL ONE DIRECTION: THE MEAN OF ITS ROWS.
            #
            # This used to refuse anything that was not exactly one token, on
            # the reasoning that a multi-token string "has no single direction".
            # That excluded most of the interesting vocabulary: the common case
            # is not a phrase, it is an ORDINARY WORD the tokenizer splits into
            # subwords — ' Juniper' is [' Jun', 'iper'] for several tokenizers
            # this project runs — and there is nothing incoherent about the
            # concept those pieces jointly encode.
            #
            # The mean is then unit-normalised below like any other direction,
            # so the control stays norm-matched and `strength` keeps one meaning.
            # The pieces are recorded, because a direction that is not any single
            # token's row must not be reported as though it were.
            named = (
                # Gathered on the readout's device; the d_model-sized direction
                # comes back to the CPU, where the arms are built and recorded.
                service.W_U[ids].to(torch.float32).mean(dim=0).cpu()
            )
            direction_ids = [int(i) for i in ids]
            direction_pieces = _piece_names(service.tokenizer, ids)
        elif direction is not None:
            named = torch.tensor(direction, dtype=torch.float32, device="cpu")
            if named.shape[-1] != service.d_model:
                raise ValueError(
                    f"direction has {named.shape[-1]} dimensions, model has "
                    f"{service.d_model}"
                )
        elif chosen in (Primitive.ADDITIVE, Primitive.PROJECTIVE_ABLATION):
            raise ValueError(f"{chosen.value} needs a direction to act along")
        elif chosen is Primitive.COORDINATE_SWAP:
            # A SWAP NEEDS BOTH COORDINATES, AND THIS BRANCH GAVE IT ONE.
            #
            # `target_token` alone satisfied the schema validator — it only
            # checks the two are different, and `None != " dog"` — and then fell
            # through to `named = None`. With no direction there is nothing to
            # hook, so NO HOOKS WERE REGISTERED: all three arms ran the plain
            # forward pass, the intervened arm came back bit-identical to the
            # baseline, and the run was filed as `evidence_rung: 2`. A swap that
            # perturbed nothing was reported as a measurement.
            raise ValueError(
                "coordinate_swap needs a direction to exchange: pass "
                "`direction_token` (the coordinate to move) alongside "
                "`target_token` (the one to exchange it with), or an explicit "
                "`direction` vector. With only one of them there is nothing to "
                "swap and the run would report the baseline as a finding."
            )
        else:
            named = None

        # UNIT NORM, SO THE CONTROL IS ACTUALLY MATCHED (BR-018).
        #
        # `build_control` returns unit-norm random directions. An unembedding row
        # does not have unit norm and the norms vary several-fold across tokens,
        # so an additive run pushed `strength * ||W_U[t]||` while its control
        # pushed `strength * 1`. The arms were then compared as though the only
        # difference between them were semantic. On a token with a large row that
        # separates the intervals on magnitude alone, and the report says
        # "against a matched-norm random control" over the top of it.
        #
        # It also makes `strength` mean one thing. Before this, a sweep at
        # 2/10/40 on ' Paris' and the same sweep on ' dog' were different
        # experiments wearing the same numbers, and neither the recipe nor the
        # UI said so.
        #
        # `projective_ablation` and `coordinate_swap` normalise internally, so
        # this changes nothing for them; it is recorded for all of them anyway
        # because the recipe has to describe what ran (BR-007).
        direction_norm: Optional[float] = None
        if named is not None:
            direction_norm = float(torch.linalg.norm(named))
            if direction_norm == 0.0:
                raise ValueError(
                    "the direction is the zero vector; it has no orientation to "
                    "intervene along"
                )
            named = named / direction_norm

        # ONE DIRECTION PER LAYER, IN THE CHOSEN BASIS. A token direction under
        # `jacobian_pullback` is `J_l^T u / ||J_l^T u||` and differs by layer; an
        # explicit `direction` vector is applied as given at every layer.
        named_by_layer: Dict[int, Any] = {}
        pullback_norms: Optional[Dict[int, float]] = None
        if named is not None:
            if direction_ids:
                named_by_layer = {
                    L: token_direction(service.W_U, direction_ids, direction_basis, L, transport)
                    for L in layers
                }
                if direction_basis == "jacobian_pullback":
                    u = service.W_U[direction_ids].to(torch.float32).mean(dim=0)
                    pullback_norms = {
                        L: float(torch.linalg.norm(transport.pullback(u, L))) for L in layers
                    }
            else:
                named_by_layer = {L: named for L in layers}

        # THE TARGET IS SCORED BY ID, resolved once. A multi-piece target is
        # scored on its FIRST piece and the caveat says so — see the note below,
        # which this comment used to contradict outright by claiming the run was
        # refused instead.
        wanted = target_token or direction_token
        if not wanted:
            raise ValueError(
                "a target token is required: the finding is the rank of a NAMED "
                "token in the model's output, so there is nothing to score without "
                "one. Pass target_token, or direction_token to use the same token "
                "for both."
            )
        target_ids = service.tokenizer.encode(wanted, add_special_tokens=False)
        if not target_ids:
            raise ValueError(
                f"target {wanted!r} does not tokenise to anything; there is "
                "nothing to score"
            )
        # THE FIRST PIECE IS WHAT A NEXT-TOKEN DISTRIBUTION CAN ANSWER FOR.
        #
        # A rank is defined over ONE position, and the model emits one token
        # there. If ' Juniper' is [' Jun', 'iper'], the observable claim is that
        # ' Jun' arrives — the rest of the word is a later position this
        # measurement does not look at. Scoring the first piece is therefore the
        # honest reading of "did the replacement arrive", and it is WEAKER
        # evidence than a single-token target: ' Jun' also begins ' June' and
        # ' Junior', so a hit is consistent with a word the caller did not ask
        # for. That is stated in the caveat rather than left for the reader to
        # work out from the token count.
        target_id = int(target_ids[0])
        target_pieces = _piece_names(service.tokenizer, target_ids)

        trial_prompts = list(prompts) if prompts else [prompt]

        # AN UNIMPLEMENTED PRIMITIVE IS REFUSED, NOT SUBSTITUTED. The hook has
        # no branch for this one, and the old `else` quietly ran an additive
        # steer under its name. Nothing about being one enum member away from a
        # working primitive makes silently running a different experiment
        # acceptable.
        if chosen is Primitive.DYNAMIC_TOPK_ABLATION:
            raise ValueError(
                "dynamic_topk_ablation is not implemented for the forward-pass "
                "path: it needs the lens coordinates at the intervened site, "
                "which this measurement does not compute. Use additive, "
                "projective_ablation or coordinate_swap."
            )

        # A SWAP NEEDS TWO DIRECTIONS. `direction_token` is the coordinate to
        # move and `target_token` the one to exchange it with; a swap with one
        # token would be an additive push wearing the wrong name, which is the
        # defect being fixed here.
        swap_partner = None
        partner_pieces: List[str] = []
        if chosen is Primitive.COORDINATE_SWAP:
            if not target_token or target_token == direction_token:
                raise ValueError(
                    "coordinate_swap needs TWO different tokens: "
                    "`direction_token` is the coordinate to move and "
                    "`target_token` the one to exchange it with. Supplying one "
                    "token would run an additive steer under a swap's name."
                )
            partner_ids = service.tokenizer.encode(
                target_token, add_special_tokens=False
            )
            if not partner_ids:
                raise ValueError(
                    f"swap partner {target_token!r} does not tokenise to "
                    "anything; there is no coordinate to exchange with"
                )
            # SAME RULE AS THE DIRECTION: the mean of the pieces, in the same
            # basis, per layer. See above.
            swap_partner = {
                L: token_direction(service.W_U, partner_ids, direction_basis, L, transport)
                for L in layers
            }
            partner_pieces = _piece_names(service.tokenizer, partner_ids)
            # NEAR-PARALLEL PAIRS ARE REFUSED BEFORE ANY PASS, per layer, in the
            # basis that will run (the primitive checks again on every call).
            for L in layers:
                cos = float(torch.abs(named_by_layer[L] @ swap_partner[L]))
                if cos > MAX_SWAP_COSINE:
                    raise DirectionsTooSimilar(
                        f"at layer {L} the two directions have cosine {cos:.4f} in "
                        f"the {direction_basis} basis; exchanging their coordinates "
                        "would move almost nothing. Pick two tokens that differ."
                    )

        # POSITIONS ARE RESOLVED PER TRIAL. They used to be computed ONCE from
        # `prompt` and applied to every trial, so "the last position" of the
        # first prompt became an absolute index into all the others. Trials
        # shorter than that index were silently skipped by a bounds guard in the
        # hook and then scored as though the intervention HAD been applied and
        # had done nothing.
        #
        # Observed on hardware: a 24-trial sweep at strengths 2, 10 and 40
        # returned byte-identical rates — 5/24 every time. Only the prompts long
        # enough to contain absolute position 8 were ever perturbed, and those
        # saturated at the lowest strength, so a 20x change in strength moved
        # nothing. The identical numbers were the tell.
        position_spec = "all" if positions is None else positions

        def _special_mask(text):
            try:
                enc = service.tokenizer(text, return_special_tokens_mask=True)
                mask = enc.get("special_tokens_mask") if hasattr(enc, "get") else None
            except TypeError:
                return None
            if mask is None:
                return None
            return list(mask[0]) if mask and isinstance(mask[0], (list, tuple)) else list(mask)

        def _sites_for(text: str, n_tokens: int):
            return resolve_positions(
                position_spec,
                n_tokens,
                _special_mask(text) if position_spec == "prompt" else None,
            )

        # VALIDATED AGAINST EVERY TRIAL, up front. An explicit position that
        # does not exist in some prompts cannot be the experiment the caller
        # asked for, and running a mixture of perturbed and unperturbed trials
        # under one label is worse than refusing.
        impossible = []
        for text in trial_prompts:
            n_t = int(service.tokenizer(text, return_tensors="pt")["input_ids"].shape[-1])
            try:
                if not _sites_for(text, n_t):
                    impossible.append((text, n_t))
            except ValueError:
                impossible.append((text, n_t))
        if impossible:
            shown = "; ".join(f"{t!r} has {n} tokens" for t, n in impossible[:3])
            raise ValueError(
                f"positions {position_spec!r} do not exist in "
                f"{len(impossible)} of {len(trial_prompts)} trial prompts "
                f"({shown}). Use \"all\", \"prompt\" or \"last\", or supply "
                "prompts of a consistent length."
            )

        seeds = control_seeds(control_seed)
        controls_by_seed = {s: build_control(k=k, seed=s, d_model=service.d_model) for s in seeds}

        # ---------------------------------------------------------------- the pass
        # PERTURB, THEN LET THE MODEL RUN. The paper applies the primitive and
        # "allow[s] the forward pass to continue", reading the effect from the
        # model's own output. This used to stop at the lens and report the mean
        # absolute displacement of the transported activation, which measured
        # `s*J(v)` — a quantity independent of the activation, the prompt and the
        # position, because the transport is linear and `apply_additive` is
        # `h + s*v`, so `h` cancels. Two unrelated prompts returned 0.01739214 to
        # seven significant figures.
        #
        # THE HOOK TARGET IS THE WHOLE DECODER LAYER. `structure.layers_module[L]`
        # is resid_post. Hooking the discovered "residual" module instead is a
        # post-attention RMSNorm on LFM2, which renormalises the added vector away —
        # steered output came back byte-identical to unsteered. Same target the
        # serving path uses, deliberately.
        hook_layers = {}
        for L in layers:
            target_module = loaded.structure.layers_module[L]
            if target_module is None:
                raise ValueError(f"No hookable layer module for layer {L} on this model")
            hook_layers[L] = target_module

        skipped = {"n": 0}

        def _intervene(h, v, partner_v):
            """The requested primitive on rows `h` ([..., d])."""
            # EXHAUSTIVE, WITH NO `else` FALLING THROUGH TO ADDITIVE. This used
            # to be two branches — projective ablation, and everything else is
            # additive — so a request for `coordinate_swap` ran an ADDITIVE
            # steer labelled `coordinate_swap` in `interventions.json`.
            if chosen is Primitive.PROJECTIVE_ABLATION:
                return apply_projective_ablation(h, v)
            if chosen is Primitive.COORDINATE_SWAP:
                return apply_coordinate_swap(h, v, partner_v)
            return apply_additive(h, v, strength)

        def _perturbing_hook(layer, at_positions, control=None):
            """Perturb EVERY BATCH ROW at `at_positions` of `layer`'s output.

            `control` is None for the intervened arm. For the control arm it is
            a random unit direction, and each row moves along it by exactly
            the distance the intervention would have moved that row
            (`control_displacement`): the norm match holds under every basis,
            primitive and swap formula.
            """
            v_cpu = named_by_layer[layer]
            p_cpu = swap_partner[layer] if swap_partner is not None else None

            def hook(_module, _inp, output):
                is_tuple = isinstance(output, tuple)
                hidden = output[0] if is_tuple else output
                if hidden.dim() != 3:
                    return output
                with torch.no_grad():
                    v = v_cpu.to(dtype=torch.float32, device=hidden.device)
                    partner_v = (
                        p_cpu.to(dtype=torch.float32, device=hidden.device)
                        if p_cpu is not None else None
                    )
                    valid = [p for p in at_positions if 0 <= p < hidden.shape[1]]
                    # UNREACHABLE after the validation above, and counted rather
                    # than passed over: a silent skip is exactly what turned
                    # "never perturbed" into "perturbed and had no effect".
                    skipped["n"] += len(at_positions) - len(valid)
                    if not valid:
                        return output
                    idx = torch.tensor(valid, device=hidden.device, dtype=torch.long)
                    rows = hidden[:, idx].to(torch.float32)  # [batch, n_pos, d]
                    moved = _intervene(rows, v, partner_v)
                    if control is not None:
                        moved = control_displacement(
                            rows, moved, control.to(device=hidden.device)
                        )
                    hidden[:, idx] = moved.to(hidden.dtype)
                return output
            return hook

        def _clean_coordinates(ids):
            """Each clamp layer's coordinates `U h` at every position, from a CLEAN pass."""
            key = tuple(int(i) for i in ids[0])
            cached = clamp["clean_cache"].get(key)
            if cached is not None:
                return cached
            captured = {}

            def capture(layer):
                def hook(_m, _i, output):
                    hidden = output[0] if isinstance(output, tuple) else output
                    if hidden.dim() == 3:
                        U = clamp["U"][layer].to(device=hidden.device, dtype=torch.float32)
                        captured[layer] = (hidden[0].float() @ U.T).detach()
                    return output
                return hook

            handles = [clamp["modules"][L].register_forward_hook(capture(L)) for L in clamp["layers"]]
            try:
                with torch.no_grad():
                    loaded.model(input_ids=ids)
            finally:
                for h in handles:
                    h.remove()
            clamp["clean_cache"][key] = captured
            return captured

        def _clamping_hook(target, layer):
            """Hold `U h` at `target` ([positions, m]) by the least-norm correction."""
            def hook(_m, _i, output):
                hidden = output[0] if isinstance(output, tuple) else output
                if hidden.dim() != 3:
                    return output
                with torch.no_grad():
                    U = clamp["U"][layer].to(device=hidden.device, dtype=torch.float32)
                    current = hidden[0].float() @ U.T                       # [n, m]
                    delta = target.to(hidden.device) - current             # [n, m]
                    coeffs = torch.linalg.solve(U @ U.T, delta.T).T        # [n, m]
                    hidden[0] += (coeffs @ U).to(hidden.dtype)
                clamp["applied"] += 1
                return output
            return hook

        #: The arm's top-1 token id of the last `final_rank` call (demo gap G2: the per-prompt view shows it).
        last_top: List[Optional[int]] = [None]

        def final_rank(text, arm, top_k=50):
            """Rank of the target token in the model's REAL next-token distribution.

            `None` when it falls outside `top_k` — distinct from a large rank, so a
            search cutoff is never reported as a measurement.
            """
            # THE EMBEDDING'S CARD (`capture_device`), not `model.device`: that
            # is the first parameter's device, which on a split model can be a
            # later card, and the lookup then fails on the embedding's card.
            ids = service.tokenizer(text, return_tensors="pt")["input_ids"].to(
                service.capture_device
            )
            n = int(ids.shape[-1])
            sites = _sites_for(text, n)
            handles = []
            # The clean coordinates come from a pass with NO hooks, so they are read
            # before any perturbing hook is registered.
            clean = _clean_coordinates(ids) if (clamp is not None and arm is not None) else None
            if arm is not None:
                control = None if arm == "intervened" else arm
                for L in layers:
                    handles.append(
                        hook_layers[L].register_forward_hook(_perturbing_hook(L, sites, control))
                    )
            if clean is not None:
                # Registered AFTER the perturbation: at a shared layer the clamp runs
                # second and holds the named coordinates against it.
                for L in clamp["layers"]:
                    handles.append(
                        clamp["modules"][L].register_forward_hook(_clamping_hook(clean[L], L))
                    )
            try:
                with torch.no_grad():
                    logits = loaded.model(input_ids=ids).logits[0, -1]
            finally:
                for handle in handles:
                    handle.remove()
            order = torch.topk(logits.float(), k=min(top_k, int(logits.shape[-1]))).indices
            last_top[0] = int(order[0]) if order.numel() else None
            hit = (order == target_id).nonzero()
            return int(hit[0, 0]) if hit.numel() else None

        # ------------------------------------------------------------- the trials
        trials = []
        #: ONE ROW PER PROMPT (demo gap G2): ranks and top-1 tokens of each arm. Kept beside the lens with the prompts,
        #: never in the published record, the task result or the progress row.
        prompt_rows: List[Dict[str, Any]] = []

        def _top_piece(token_id):
            if token_id is None:
                return None
            try:
                return service.tokenizer.decode([token_id])
            except Exception:  # noqa: BLE001 - a display string; its absence is not a failure
                return None

        # 057 FR-057.29: the second seed's control arm, scored on the same prompts (one more pass per trial).
        trials_by_seed: Dict[int, List[Any]] = {s: [] for s in seeds}
        for i, text in enumerate(trial_prompts):
            self.update_state(
                state="PROGRESS",
                meta=beat({"stage": "trials", "trial": i + 1, "of": len(trial_prompts)}),
            )
            jlens_progress.update_row(
                self.request.id,
                status="running",
                progress=100.0 * i / max(len(trial_prompts), 1),
            )
            # ONE CONTROL DIRECTION PER TRIAL, rotating through the seeded set. Over
            # N trials this samples N control directions rather than reusing k, and
            # keeps the cost at three forward passes per trial instead of k + 2.
            baseline_rank = final_rank(text, None)
            baseline_top = last_top[0]
            intervened_rank = final_rank(text, "intervened" if named_by_layer else None)
            intervened_top = last_top[0]
            control_tops: List[Optional[int]] = []
            for s in seeds:
                control_vector = controls_by_seed[s][i % max(k, 1)].to(torch.float32)
                trials_by_seed[s].append(
                    Trial(
                        prompt=text,
                        baseline_rank=baseline_rank,
                        intervened_rank=intervened_rank,
                        control_rank=final_rank(text, control_vector if named_by_layer else None),
                    )
                )
                control_tops.append(last_top[0])
            trials.append(trials_by_seed[seeds[0]][-1])
            prompt_rows.append(per_prompt_row(
                i, baseline_rank, intervened_rank, [trials_by_seed[s][-1].control_rank for s in seeds], seeds,
                _top_piece(baseline_top), _top_piece(intervened_top), [_top_piece(t) for t in control_tops]))

        position_record = (
            list(position_spec) if not isinstance(position_spec, str) else position_spec
        )
        direction_source = (
            "explicit_vector" if direction is not None
            else ("token" if direction_ids else None)
        )

        def _report(arm_trials):
            return CausalReport(
                trials=arm_trials,
                target_token=target_token or direction_token or "<vector>",
                primitive=chosen.value,
                layers=list(layers),
                # Same rule as the recipe below: the evidence block and the recipe
                # must not disagree about what was applied.
                strength=strength if chosen is Primitive.ADDITIVE else None,
            ).summary()

        summary = _report(trials)
        # 057 FR-057.29: one control record per seed, both stored and reported. The headline stays the first seed's;
        # `separated_from_control_all_seeds` is the claim that survives the second draw.
        control_arms = [
            {"seed": s, "k": k, "construction": CONTROL_CONSTRUCTION,
             **{key: value for key, value in _report(trials_by_seed[s]).items()
                if key.startswith("control_") or key.startswith("excess_") or key == "separated_from_control"}}
            for s in seeds
        ]
        separated_all = all(bool(arm.get("separated_from_control")) for arm in control_arms)

        # THE CAVEAT IS BUILT ONCE, HERE, AND SHARED.
        #
        # It used to be assembled only while composing the task's return value,
        # while the on-disk record stores `"evidence": summary` — so the
        # multi-piece disclosure never reached `interventions.json`, the file
        # the disclosure exists for, the one that travels to HuggingFace and
        # into a serving runtime. The reader who most needs to know that only
        # the first subword was scored is the one holding the published lens.
        multi_piece_notes = [
            # THE SCORED SIDE.
            (
                f"The target {wanted!r} is {len(target_pieces)} tokens "
                f"{target_pieces!r}, so the score is the rank of the FIRST piece "
                f"{target_pieces[0]!r} alone. That piece may begin other words, "
                "so a hit is weaker evidence than a single-token target."
                if len(target_pieces) > 1
                else None
            ),
            # THE PERTURBED SIDE, SEPARATELY. These are two different tokens on
            # a swap and either can be split; one sentence covering both said
            # something false whenever they disagreed.
            (
                f"The direction {direction_token!r} is {len(direction_pieces)} "
                f"tokens {direction_pieces!r}, so what was perturbed is the MEAN "
                "of their unembedding rows and is not any single token's "
                "direction."
                if len(direction_pieces) > 1
                else None
            ),
            # THE PARTNER, WHICH IS A THIRD TOKEN. On a swap the partner supplies
            # the coordinate exchanged IN, and it can split independently of the
            # other two — keying this note off `direction_pieces` alone left a
            # multi-piece partner exchanged in as a mean with nothing saying so.
            (
                f"The swap partner {target_token!r} is {len(partner_pieces)} "
                f"tokens {partner_pieces!r}, so the coordinate exchanged in is "
                "the MEAN of their rows."
                if len(partner_pieces) > 1
                else None
            ),
        ]
        full_caveat = " ".join(
            filter(
                None,
                [
                    "The FINDING is the separation between the intervened "
                    "and control rates, not the intervened rate alone. "
                    "Overlapping intervals mean no effect was demonstrated "
                    "here — never that none exists. A baseline rate near "
                    "the intervened rate means the prompts were already "
                    "answering that way and the intervention moved nothing.",
                    summary.get("caveat"),
                    *multi_piece_notes,
                ],
            )
        )
        # The recorded evidence carries it too, not just the response.
        summary = {**summary, "caveat": full_caveat}

        # ---------------------------------------------- record it beside the lens
        # SO IT TRAVELS. A lens is consumed by mounting its directory: published
        # to HuggingFace and pulled down by a serving runtime, it arrives as
        # files and nothing else. Evidence living only in this task result would
        # not make that journey, and the consumer would have a dictionary it can
        # read with no idea which directions actually move the model.
        #
        # ONLY WHEN AN ARTIFACT WAS ACTUALLY USED. An intervention run without
        # `artifact_id` steered along a raw unembedding direction and has
        # nothing to do with any lens, so attaching its result to one would
        # credit the lens for a finding it played no part in.
        if artifact_id:
            record = {
                # WHAT A CONSUMER APPLIES. Scores alone say something worked
                # without saying what to do; this block is the experiment,
                # restated as instructions.
                "steering_recipe": {
                    "primitive": chosen.value,
                    "direction_token": direction_token,
                    "target_token": wanted,
                    "layers": list(layers),
                    "positions": position_record,
                    "layers_source": layers_source,
                    # THE BASIS AND THE SWAP FORMULA (ENH-016 B1). Absent in a
                    # record means the older convention: raw unembedding rows and
                    # the unit-projection exchange.
                    "direction_basis": direction_basis,
                    "direction_source": direction_source,
                    # 054 FR-1: a raw `direction` vector's digest, so two runs with different raw vectors on the
                    # same layers and prompts are two experiments (`_recipe_key`), not one evicting the other.
                    "direction_sha256": (
                        hashlib.sha256(json.dumps([float(x) for x in direction]).encode("utf-8")).hexdigest()
                        if direction is not None else None
                    ),
                    "swap_formula": (
                        SWAP_FORMULA if chosen is Primitive.COORDINATE_SWAP else None
                    ),
                    "pullback_norms": pullback_norms,
                    # STRENGTH ONLY WHERE STRENGTH DID SOMETHING. The hook passes
                    # it to `apply_additive` alone; an ablation and a swap ignore
                    # it entirely. Recording 40.0 on an ablation invites a
                    # consumer to apply one at 40, and made two bit-identical
                    # runs look like two experiments to `_recipe_key`.
                    "strength": (
                        strength if chosen is Primitive.ADDITIVE else None
                    ),
                    # WHAT `strength` IS MEASURED IN. The direction is unit-norm
                    # at the point of use, so strength is an absolute
                    # displacement and comparable across tokens. Its absence in a
                    # record marks the older convention, where strength was
                    # scaled by the unembedding row's own norm and was NOT
                    # comparable across tokens or matched to the control.
                    "direction_scaling": "unit",
                    "direction_norm_before_scaling": direction_norm,
                    "hook_target": "layers_module[L] (resid_post)",
                    # WHAT THE DIRECTION ACTUALLY WAS. A subword-split word is
                    # steered along the MEAN of its pieces' rows, which is not
                    # any single token's direction — a consumer re-applying this
                    # recipe has to know that, and the token string alone does
                    # not say it. Absent-or-1 means the older single-token form.
                    "target_token_pieces": target_pieces,
                    "target_is_multi_token": len(target_pieces) > 1,
                    "direction_token_pieces": direction_pieces,
                    "direction_is_multi_token": len(direction_pieces) > 1,
                    "partner_token_pieces": partner_pieces,
                    "partner_is_multi_token": len(partner_pieces) > 1,
                    # RECORDED WHEN IT APPLIES. A consumer reading a recipe that
                    # hooks most of the stack should be able to see that it was
                    # above the scale-derived budget without recomputing it.
                    "over_layer_budget": over_budget,
                    # THE TRIAL SET IS PART OF THE EXPERIMENT. Without it, a
                    # 50-prompt run and a one-click one-prompt run on the same
                    # direction and layers were the same key, and the click
                    # DELETED the 50-prompt record from the file whose whole
                    # purpose is carrying evidence off this machine. A digest
                    # rather than the prompts themselves: the record travels,
                    # and a user's prompt text is not something to publish to
                    # HuggingFace by default.
                    "clamp": _clamp_record(clamp),
                    "n_trials": len(trials),
                    "prompts_sha256": hashlib.sha256(
                        "\u0000".join(trial_prompts).encode("utf-8")
                    ).hexdigest(),
                },
                "evidence": summary,
                "evidence_rung": 2,
                # WHAT GATE IT RAN UNDER (050 FR-050.10): the record travels with the lens (exports), so a result
                # made under GO-AT-LARGER-SCALE or an override says so wherever it is read.
                "gate": gate.to_dict(),
                "n_trials": len(trials),
                "control": {
                    "k": k,
                    "seed": control_seed,
                    # MATCHED BECAUSE BOTH ARE UNIT (BR-018), not because the
                    # word "matched" appears next to it.
                    "construction": CONTROL_CONSTRUCTION,
                    "norm_matched_to_intervention": True,
                    # 057 FR-057.29: both seeds' control records.
                    "seeds": seeds,
                    "arms": control_arms,
                    "separated_from_control_all_seeds": separated_all,
                },
            }
            try:
                service = JLensArtifactService(settings.jlens_artifacts_dir)
                from ..services.jlens_artifact_service import lens_key_for

                # ENH-016 B5: FILED BESIDE THE LENS THAT WAS CREDITED, which may be a non-default variant.
                service.record_intervention_result(lens_key_for(loaded.name, artifact_id), record)
                # 057 FTDD section 3: the control is the QR subspace under two seeds (FR-057.29).
                from ..services import math_fix_stamps
                from ..services.jlens_handoff_builder import record_key

                credited = service.find(lens_key_for(loaded.name, artifact_id))
                if credited is not None:
                    math_fix_stamps.stamp_artifact_sync(
                        "jlens_intervention", f"{credited.slug}:{record_key(record)}", ["057.jlens_control"])
            except Exception as exc:  # noqa: BLE001 - narration must not fail the run
                # The measurement succeeded; only its filing did. Losing the
                # result because a directory was read-only would be worse than
                # a warning nobody has to act on immediately.
                logger.warning("Could not record the intervention result: %s", exc)
            else:
                # THE PROMPTS GO BESIDE THE RECORD, NOT IN IT (G2/G3): `interventions.json` is published with the
                # lens, so the text and the per-prompt rows are kept in its unpublished `intervention_prompts/`.
                try:
                    from ..services.jlens_handoff_builder import record_key as _record_key

                    service.record_intervention_prompts(lens_key_for(loaded.name, artifact_id), _record_key(record),
                                                        trial_prompts, prompt_rows)
                except Exception as exc:  # noqa: BLE001 - the record stands; only the reusable prompts are lost
                    logger.warning("Could not keep the intervention prompts: %s", type(exc).__name__)

        jlens_progress.update_row(self.request.id, status="completed", progress=100.0)
        from ..services.jlens_gate import identity_fields

        answer = {
            "model": loaded.name,
            "primitive": chosen.value,
            **identity_fields(transport),
            "gate": gate.to_dict(),
            "parameters": {
                # THE THIRD SITE. The evidence block and the recipe were both
                # nulled for primitives that ignore strength, under a comment
                # saying the two "must not disagree about what was applied" —
                # and this one was left reporting the nominal value, so a swap
                # at strength 40 returned `parameters.strength: 40.0` beside
                # `strength: null` in the same payload.
                "strength": strength if chosen is Primitive.ADDITIVE else None,
                "requested_strength": strength,
                "k": k,
                "artifact_id": artifact_id,
                "lens_type": transport.lens_type,
                "positions": position_record,
                # The handoff contract's Evidence.measured_positions vocabulary
                # (miworkbench-jlens-handoff-v1.json): "last-per-prompt" or a
                # list. "last" is NOT in it, so a profile built from this record
                # would be refused by every consumer of the schema.
                "measured_positions": MEASURED_POSITIONS,
                "layers": list(layers),
                "layers_source": layers_source,
                "direction_basis": direction_basis,
                "direction_source": direction_source,
                "swap_formula": SWAP_FORMULA if chosen is Primitive.COORDINATE_SWAP else None,
                "pullback_norms": pullback_norms,
                "over_layer_budget": over_budget,
                # THE SAME NUMBER THE RECIPE RECORDS. It was written to disk and
                # omitted from the response, so a caller without an
                # `artifact_id` — every exploratory run — could not see what the
                # direction was normalised from. The recipe and the result must
                # not disagree about what was applied, and the way to guarantee
                # that is for both to report it.
                "direction_norm_before_scaling": direction_norm,
                # WHICH ID THE RANK IS ACTUALLY ABOUT.
                #
                # For a single token this is obvious; for a subword-split target
                # it is the FIRST piece, and that choice is the whole meaning of
                # the number being reported. It was described in prose and
                # nowhere in the data, so scoring a different piece would have
                # changed the finding while every test and the caveat still said
                # "first". A reader comparing two runs needs the id, not an
                # adjective.
                "scored_token_id": target_id,
                # WHAT WAS HELD (BR-016), or None for an unclamped run.
                "clamp": _clamp_record(clamp),
            },
            "control": {
                "k": k,
                "seed": control_seed,
                "construction": CONTROL_CONSTRUCTION,
                "matched": "one direction per trial, rotating through the seeded set",
                "seeds": seeds,
                "arms": control_arms,
                "separated_from_control_all_seeds": separated_all,
            },
            **summary,
        # MUST BE ZERO. Non-zero means some trials were scored without the
        # perturbation ever being applied, and their "no effect" is an artefact
        # of the harness rather than a measurement of the model.
        "positions_skipped": skipped["n"],
            # RUNG 2. The perturbation is applied to the residual stream and the
            # model is RUN — this measures the model's behaviour, not the lens's
            # geometry. It remains one model, one direction and one prompt set: it
            # is evidence that this coordinate MOVES this model here, not that it is
            # the only direction that would.
            "evidence_rung": 2,
            "method": (
                "Perturb the residual at the named layers and positions, continue "
                "the forward pass, and score the rank of the target token in the "
                "model's own next-token distribution. Reported as top-1 and top-5 "
                "rates with Wilson 95% intervals, against a matched-norm random "
                "control run on the same prompts."
            ),
            # THE GENERAL CAVEAT, AND THEN THE SPECIFIC ONE IF THERE IS ONE.
            #
            # This key sits AFTER `**summary` in the same dict, so a literal
            # here silently overwrote whatever `summary()` derived. A 1-trial
            # run therefore returned the generic "overlapping intervals mean no
            # effect was demonstrated here" — precisely the reading the
            # sample-size caveat exists to prevent — while the derived text
            # survived only in the on-disk record, and only when an artifact_id
            # was supplied.
            "caveat": full_caveat,
            # MACHINE-READABLE, not only prose. A consumer deciding whether to
            # trust a recipe should not have to parse a caveat sentence.
            "target_token_pieces": target_pieces,
            "target_is_multi_token": len(target_pieces) > 1,
            "direction_token_pieces": direction_pieces,
            "direction_is_multi_token": len(direction_pieces) > 1,
            "partner_token_pieces": partner_pieces,
            "partner_is_multi_token": len(partner_pieces) > 1,
        }
        # THE SWAP DEMO'S FIGURES, KEPT (2026-12-19): the demo reads them from the result backend, which expires;
        # written into the run row here, under a row lock. A failure leaves the read path to keep them.
        if swap_demo_run_id:
            try:
                from ..services.jlens_swap_demo import figures_of, persist_dispatch_result

                persist_dispatch_result(swap_demo_run_id, self.request.id, figures_of(answer))
            except Exception as exc:  # noqa: BLE001 - the result still returns; the read path keeps it
                logger.warning("Could not keep swap-demo figures for %s: %s", swap_demo_run_id, type(exc).__name__)
        return answer

    finally:
        # DROP EVERY REFERENCE, NOT JUST `loaded`. `clear_cache` nulls the
        # cache entry then runs gc + `empty_cache()`, so anything still
        # holding the model keeps every block allocated.
        #
        # `loaded = None` alone was NOT enough here and the hardware said so:
        # 2570 MiB stayed resident after a 3-strength sweep. `ReadoutService`
        # is constructed with `model=loaded.model` and holds its own strong
        # reference, entirely independent of the name `loaded`; `hook_layers`
        # holds decoder modules, which are part of the same graph.
        #
        # The fit task's version works because it hands `loaded` to a helper
        # and keeps nothing else. This one builds a service, so it has more
        # to put down. Rebinding a closed-over name updates the cell, so
        # `final_rank` and the hook let go with it. `release_card` does
        # nothing for a CPU placement.
        loaded = None  # noqa: F841 - the assignment IS the release
        service = None  # noqa: F841 - holds model=loaded.model independently
        hook_layers = None  # noqa: F841 - holds the decoder modules
        transport = None  # noqa: F841
        clamp = None  # noqa: F841 - holds decoder modules and the clean coordinates
        jlens_progress.release_card(placement)
