"""The J-Lens handoff export (ENH-016 051-B, FR-051.8 to FR-051.13; FTID 3.6; FTDD §4).

Builds one `miworkbench.jlens-handoff/v1` document for a lens: the unchanged artifact document, the publication with
both digests, the weights identity, the gate block or override record, the watchlists with complete scoring blocks
(test vectors included) and the intervention profiles with their directions as bytes. The document is validated by
`jlens_handoff_validator.validate` before it is written, and again whenever it is read back.

THE LENS IS NAMED BY ITS LENS ID (`ArtifactRef.slug`): `<model-slug>` for a model's default lens and, once ENH-016 B5
lands, `<model-slug>@<variant>` for another. The id travels as `lens.slug` and in every lens ref; this module never
derives it from the model.

EVERY INPUT THAT NEEDS THE MODEL comes through an `Engine` (the unembedding, the tokenizer, the lens transport, a
residual capture), so the assembly runs on CPU in tests with small tensors, and the worker builds the real one from
`load_for_readout`. Nothing here chooses a field the producing record did not state: `window_aggregation` is copied
from the calibration (R8), a direction's basis from its intervention record (R1), the gate from the route's block.

NO USER TEXT IS LOGGED: watchlists are named by id and concepts by `concept_index` (FTID §12).
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple, Union

import torch

from ..schemas.jlens_handoff import KIND_HANDOFF, KIND_PROFILE, LENS_GATE_OF_STATE, DirectionTolerance
from . import jlens_scoring_definitions as defs
from .jlens_gate import JLensRefusal
from .jlens_handoff_validator import validate

logger = logging.getLogger(__name__)

HANDOFF_DIR = "handoffs"
HANDOFF_ID_RE = re.compile(r"^ho_[0-9a-f]{16}$")
RECORD_KEY_RE = re.compile(r"^ir_[0-9a-f]{16}$")

#: The tolerance rule recorded on every test-vector block (TQ10, PD-051-19).
TOLERANCE_RULE = "max(2x_measured_float32_vs_served_dtype, 1e-4, requested_floor)"
TOLERANCE_MIN = 1e-4

#: The intervention record's basis words (`jlens_intervention.DIRECTION_BASES`) to the contract's (R1). Absent means
#: the record predates ENH-016 B1, whose direction was the unit mean of the unembedding rows (FTID 3.6 step 5).
_BASIS_OF_RECORD = {None: "unembedding_row_mean_unit", "unembedding": "unembedding_row_mean_unit",
                    "jacobian_pullback": "jacobian_pullback"}

_TORCH_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def handoff_refusal(status: int, code: str, message: str, details: Optional[Dict[str, Any]] = None,
            next_calls: Optional[List[Dict[str, Any]]] = None) -> JLensRefusal:
    return JLensRefusal(status, code, message, details or {}, next=next_calls or [])


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


# ── intervention records ───────────────────────────────────────────────────────────────────────────────────────────


def record_key(record: Dict[str, Any]) -> str:
    """A stable id for one intervention record: the digest of the artifact service's own recipe key, so two records
    are the same profile exactly when `interventions.json` treats them as the same experiment."""
    from .jlens_artifact_service import JLensArtifactService

    return "ir_" + hashlib.sha256(JLensArtifactService._recipe_key(record).encode("utf-8")).hexdigest()[:16]


def _evidence_of(record: Dict[str, Any]) -> Dict[str, Any]:
    return record.get("evidence") or {}


def ineligibility(record: Dict[str, Any]) -> Optional[str]:
    """Why a record cannot be a profile WITHOUT an acknowledgement (rung 2 and separated from control, FR-051.9), or
    None. A structural problem (a held-coordinate clamp, an unknown primitive) is `unexportable`, not this."""
    rung = record.get("evidence_rung")
    if not isinstance(rung, int) or rung < 2:
        return f"evidence rung {rung} is below 2"
    if _evidence_of(record).get("separated_from_control") is not True:
        return "the intervened arm is not separated from its control"
    return None


def unexportable(record: Dict[str, Any]) -> Optional[str]:
    """Why a record cannot become a profile at all, or None."""
    recipe = record.get("steering_recipe") or {}
    if recipe.get("primitive") not in ("additive", "projective_ablation", "coordinate_swap"):
        return f"primitive {recipe.get('primitive')!r} has no profile form"
    if recipe.get("clamp"):
        return ("the run held coordinates at their clean-pass values; the contract's clamp carries authored values "
                "only, so a consumer could not replay it")
    if not recipe.get("direction_token"):
        return "the run's direction was an explicit vector, not a token; a consumer cannot recompute it"
    if recipe.get("direction_basis") not in _BASIS_OF_RECORD:
        return f"direction_basis {recipe.get('direction_basis')!r} is not a contract basis"
    if not recipe.get("layers"):
        return "the record names no layers"
    return None


def profile_candidates(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """What the export card and `list_jlens_handoffs` show for each intervention record of this lens: its key, what
    it did, and whether it can be exported as is (`eligible`), only with an acknowledgement, or not at all."""
    out = []
    for record in records:
        recipe = record.get("steering_recipe") or {}
        evidence = _evidence_of(record)
        blocked = unexportable(record)
        weak = ineligibility(record)
        out.append({
            "record_key": record_key(record),
            "primitive": recipe.get("primitive"),
            "direction_token": recipe.get("direction_token"),
            "target_token": recipe.get("target_token"),
            "layers": list(recipe.get("layers") or []),
            "direction_basis": _BASIS_OF_RECORD.get(recipe.get("direction_basis")),
            "strength": recipe.get("strength"),
            "evidence_rung": record.get("evidence_rung"),
            "separated_from_control": evidence.get("separated_from_control"),
            "n_trials": record.get("n_trials"),
            "exportable": blocked is None,
            "eligible": blocked is None and weak is None,
            "needs_acknowledgement": blocked is None and weak is not None,
            "reason": blocked or weak,
            "rerun": rerun_recipe(record),
        })
    return out


def _rate(evidence: Dict[str, Any], arm: str) -> Optional[float]:
    block = evidence.get(arm)
    rate = block.get("rate") if isinstance(block, dict) else None
    return rate if isinstance(rate, (int, float)) else None


def intervention_summaries(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The COMPACT form of a lens's intervention records (gap G-J, 2026-12-19): one row per record with its
    `record_key` (what `get_jlens_intervention_record`, the prompts view and the handoff export take), what it did,
    its headline top-1 rates and whether it can be a profile; the per-seed arms, gate block and full evidence stay in
    the full record."""
    out = []
    for record, row in zip(records, profile_candidates(records)):
        evidence = _evidence_of(record)
        row = dict(row)
        row["intervened_top1_rate"] = _rate(evidence, "intervened_top1")
        row["control_top1_rate"] = _rate(evidence, "control_top1")
        row["baseline_top1_rate"] = _rate(evidence, "baseline_top1")
        out.append(row)
    return out


def rerun_recipe(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The run_jlens_intervention arguments that repeat a record's experiment (demo gap G3: with
    `prompts_from_record_key`, on its own prompts), or None when the record cannot be restated that way (a raw
    vector, a held clamp, an unknown basis)."""
    recipe = record.get("steering_recipe") or {}
    control = record.get("control") or {}
    if recipe.get("direction_source") == "explicit_vector" or recipe.get("clamp"):
        return None
    if not recipe.get("primitive") or not recipe.get("direction_token") or not recipe.get("layers"):
        return None
    basis = recipe.get("direction_basis")
    return {
        "primitive": recipe["primitive"], "direction_token": recipe["direction_token"],
        "target_token": recipe.get("target_token"), "layers": [int(l) for l in recipe["layers"]],
        "positions": recipe.get("positions"), "strength": recipe.get("strength"),
        "direction_basis": basis if basis in ("jacobian_pullback", "unembedding") else None,
        "control_seed": control.get("seed"), "k": control.get("k"),
    }


def select_profiles(records: Sequence[Dict[str, Any]], keys: Sequence[str],
                    acknowledge: Mapping[str, str]) -> List[Tuple[Dict[str, Any], Optional[str]]]:
    """The records named by `keys`, each with its acknowledgement reason (or None), refusing an unknown key, a record
    with no profile form, and a record below rung 2 or not separated that carries no acknowledgement (FR-051.9)."""
    by_key = {record_key(r): r for r in records}
    out = []
    for key in keys:
        record = by_key.get(key)
        if record is None:
            raise handoff_refusal(404, "jlens_profile_unknown",
                          f"No intervention record {key!r} describes this lens file (records of an earlier lens file "
                          "are not this lens's evidence).", {"record_key": key, "known": sorted(by_key)})
        blocked = unexportable(record)
        if blocked:
            raise handoff_refusal(422, "jlens_handoff_invalid", f"Intervention record {key!r} cannot be a profile: {blocked}.",
                          {"rule": "R5", "record_key": key})
        weak = ineligibility(record)
        reason = (acknowledge.get(key) or "").strip() or None
        if weak and reason is None:
            raise handoff_refusal(409, "jlens_profile_unvalidated",
                          f"Intervention record {key!r} is not validated evidence ({weak}). Leave it out, or "
                          "acknowledge it with a reason; the profile then carries the acknowledgement.",
                          {"record_key": key, "evidence_rung": record.get("evidence_rung"),
                           "separated_from_control": _evidence_of(record).get("separated_from_control")})
        out.append((record, reason if weak else None))
    return out


# ── publication ────────────────────────────────────────────────────────────────────────────────────────────────────


def current_publication(directory: Path, lens_sha256: str, *, model_id: Optional[str] = None) -> Dict[str, Any]:
    """The latest publication, refused unless it published THIS lens file and recorded a Hub commit (FR-051.6)."""
    from . import jlens_publications

    latest = jlens_publications.latest(directory)
    next_calls = [next_publish(model_id)] if model_id else []
    if latest is None:
        raise handoff_refusal(409, "jlens_not_published",
                      "The lens has never been published to the Hub from here; miServer mounts published bytes only, "
                      "so publish it first.", {}, next_calls)
    if latest.get("local_lens_sha256") != lens_sha256:
        raise handoff_refusal(409, "jlens_publication_stale",
                      "The latest publication is of another lens file (it was refitted or replaced since); publish "
                      "this one.", {"published_local_lens_sha256": latest.get("local_lens_sha256"),
                                    "lens_sha256": lens_sha256}, next_calls)
    if not latest.get("revision"):
        raise handoff_refusal(409, "jlens_publication_stale",
                      "The latest publication recorded no Hub commit, so the bytes miServer would fetch cannot be "
                      "pinned; publish again.", {"lens_sha256": lens_sha256}, next_calls)
    return latest


def next_publish(model_id: str) -> Dict[str, Any]:
    from .jlens_next import next_publish as build

    return build.build(model_id)


# ── the engine ─────────────────────────────────────────────────────────────────────────────────────────────────────


class Engine(Protocol):
    """What the export needs from a loaded model: the unembedding, the tokenizer, the lens transport (`apply`,
    `pullback`) and a residual capture `{layer: [positions, d_model]}` at the hook `layers_module[L]`."""

    W_U: torch.Tensor
    tokenizer: Any
    transport: Any

    def capture(self, input_ids: Sequence[int], layers: Sequence[int]) -> Dict[int, torch.Tensor]: ...


def _rows(engine: Engine, ids: Sequence[int]) -> torch.Tensor:
    return torch.stack([engine.W_U[int(i)].detach().to("cpu", torch.float32) for i in ids])


def _encode(engine: Engine, token: str) -> List[int]:
    return [int(i) for i in engine.tokenizer.encode(token, add_special_tokens=False)]


def build_directions(record: Dict[str, Any], engine: Engine, positions: str) -> List[Dict[str, Any]]:
    """A profile's directions by the record's basis (R1): `unembedding_row_mean_unit` → one direction with ONE shared
    vector across its layers; `jacobian_pullback` → one vector per layer in `layers` order. Computed by the
    intervention worker's own `token_direction`, so the bytes are the direction the evidence measured."""
    from ..api.jlens_handoff_contract import vector_from_tensor
    from .jlens_intervention import token_direction

    recipe = record["steering_recipe"]
    basis = _BASIS_OF_RECORD[recipe.get("direction_basis")]
    layers = [int(l) for l in recipe["layers"]]
    roles = [("direction", recipe["direction_token"])]
    if recipe["primitive"] == "coordinate_swap":
        roles.append(("partner", recipe["target_token"]))
    out = []
    for role, token in roles:
        ids = _encode(engine, token)
        if not ids:
            raise handoff_refusal(422, "jlens_handoff_invalid", f"A {role} token of the record tokenises to nothing.",
                          {"rule": "R5"})
        if basis == "jacobian_pullback":
            tensors = [token_direction(engine.W_U, ids, "jacobian_pullback", L, engine.transport) for L in layers]
        else:
            tensors = [token_direction(engine.W_U, ids, "unembedding", layers[0], None)]
        out.append({"role": role, "token": token, "token_ids": ids, "direction_basis": basis,
                    "positions": positions, "layers": layers,
                    "vectors": [vector_from_tensor(t) for t in tensors]})
    return out


def build_profile(record: Dict[str, Any], acknowledgement: Optional[str], *, engine: Engine, lens_ref: Dict[str, Any],
                  gate: Dict[str, Any], positions: str = "all", by: str = "operator",
                  at: Optional[str] = None) -> Dict[str, Any]:
    recipe = record["steering_recipe"]
    evidence = _evidence_of(record)
    key = record_key(record)
    control = record.get("control") or {}
    return {
        "kind": KIND_PROFILE,
        "profile_id": "pr_" + hashlib.sha256(f"{key}|{lens_ref['lens_sha256']}".encode()).hexdigest()[:16],
        "lens": dict(lens_ref),
        "primitive": recipe["primitive"],
        "layers": [int(l) for l in recipe["layers"]],
        "strength": recipe.get("strength"),
        "clamp": None,
        "direction_tolerance": DirectionTolerance().model_dump(mode="json"),
        "directions": build_directions(record, engine, positions),
        "evidence": {
            "record_key": key,
            "evidence_rung": int(record.get("evidence_rung") or 0),
            "separated_from_control": evidence.get("separated_from_control"),
            "n_trials": record.get("n_trials"),
            "measured_positions": record.get("measured_positions") or _measured_positions(),
            "excess_top1_over_control": evidence.get("excess_top1_over_control"),
            "excess_top5_over_control": evidence.get("excess_top5_over_control"),
            "control": {"k": control.get("k"), "seed": control.get("seed"),
                        "construction": control.get("construction")},
        },
        "acknowledged_unvalidated": (None if acknowledgement is None
                                     else {"reason": acknowledgement, "at": at or now_iso(), "by": by}),
        "gate": dict(gate),
    }


def _measured_positions() -> str:
    from .jlens_intervention import MEASURED_POSITIONS

    return MEASURED_POSITIONS


# ── watchlists ─────────────────────────────────────────────────────────────────────────────────────────────────────


@dataclass
class WatchlistInput:
    """One saved watchlist version as the export reads it (054's store supplies it; `load_watchlists`)."""

    watchlist_id: str
    document: Dict[str, Any]
    layers: List[int]
    concepts: List[Dict[str, Any]]                 # [{token, threshold}], in concept_index order
    control_tokens: List[str]
    control_source: Dict[str, Any]
    definition_id: Optional[str]
    calibration: Optional[Dict[str, Any]]
    stale: bool = False


def _incomplete(watchlist_id: str, field_name: str, why: str) -> JLensRefusal:
    return handoff_refusal(409, "jlens_watchlist_incomplete",
                   f"Watchlist {watchlist_id!r} cannot travel: {why} (field {field_name!r}).",
                   {"watchlist_id": watchlist_id, "field": field_name})


def load_watchlists(ids: Sequence[str], artifact_service: Any) -> List[WatchlistInput]:
    """The saved watchlist versions named by `ids`, from 054's store. The store's reader is
    `jlens_watchlist_store.handoff_input(watchlist_id, artifact_service) -> dict` with `WatchlistInput`'s fields;
    on a build without the store every named watchlist refuses `jlens_watchlist_incomplete` (field `watchlist_store`),
    and a handoff without watchlists still exports."""
    if not ids:
        return []
    try:
        from . import jlens_watchlist_store as store  # type: ignore[attr-defined]
        reader = store.handoff_input
    except (ImportError, AttributeError):
        raise _incomplete(ids[0], "watchlist_store", "saved watchlists (054) are not on this build") from None
    return [WatchlistInput(**reader(wid, artifact_service)) for wid in ids]


def _first_pieces(engine: Engine, tokens: Sequence[str], watchlist_id: str, what: str) -> List[List[int]]:
    out = []
    for i, token in enumerate(tokens):
        ids = _encode(engine, token)
        if not ids:
            raise _incomplete(watchlist_id, f"{what}[{i}]", "a token tokenises to nothing")
        out.append(ids)
    return out


def score_prompt(engine: Engine, input_ids: Sequence[int], layers: Sequence[int], definition_id: str,
                 concept_ids: Sequence[Sequence[int]], control_ids: Sequence[Sequence[int]],
                 dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """`[positions, n_concepts]` per-position scores of one prompt through the lens, by the registry's definition.
    `dtype` other than float32 reproduces the arithmetic in the served dtype (TQ10's measured difference)."""
    definition = defs.get(definition_id)
    residuals = engine.capture(list(input_ids), list(layers))
    first = [ids[0] for ids in concept_ids] + [ids[0] for ids in control_ids]
    rows = _rows(engine, first).to(dtype)
    logits = {}
    for layer in layers:
        h = residuals[layer].to("cpu", torch.float32).to(dtype).to(torch.float32)
        transported = engine.transport.apply(h.T, layer).T.to("cpu").to(dtype)
        logits[layer] = (transported @ rows.T).to(torch.float32)
    return definition.score(logits, len(concept_ids))


def build_test_vectors(engine: Engine, prompts: Sequence[str], *, layers: Sequence[int], definition_id: str,
                       concept_ids: Sequence[Sequence[int]], control_ids: Sequence[Sequence[int]], how: str,
                       served_dtype: str, floor: Optional[float]) -> Dict[str, Any]:
    """Arm-time parity vectors over the public prompt list (FR-051.10, TQ10): per-position and aggregated expected
    scores in float32, and an ABSOLUTE tolerance `max(2 × measured float32-vs-served difference, 1e-4, floor)`."""
    served = _TORCH_DTYPES.get(served_dtype, torch.float32)
    vectors, worst = [], 0.0
    for index, prompt in enumerate(prompts):
        ids = [int(i) for i in engine.tokenizer.encode(prompt)]
        exact = score_prompt(engine, ids, layers, definition_id, concept_ids, control_ids)
        approx = score_prompt(engine, ids, layers, definition_id, concept_ids, control_ids, dtype=served)
        mask = [True] * exact.shape[0]
        agg_exact = defs.aggregate(exact, mask, how)
        agg_approx = defs.aggregate(approx, mask, how)
        # Review 051 r6: `max(0.0, nan)` is 0.0, so a NaN difference vanished here and the finite check below never
        # saw it. A non-finite difference poisons `worst` instead.
        diff = float((agg_exact - agg_approx).abs().max())
        worst = diff if not math.isfinite(diff) else (worst if not math.isfinite(worst) else max(worst, diff))
        vectors.append({
            "prompt_index": index, "prompt_token_ids": ids, "window": "all",
            "expected": [{"concept_index": c, "per_position": [float(x) for x in exact[:, c]],
                          "aggregated": float(agg_exact[c])} for c in range(exact.shape[1])],
        })
    # 051-B debt: a non-finite floor (or measured difference) made the tolerance infinite or NaN, so the arm-time parity
    # check could never fail. Refuse it rather than publish a vector that accepts any score.
    if floor is not None and not math.isfinite(float(floor)):
        raise ValueError(f"test_vector_tolerance must be a finite number, not {floor!r}")
    if not math.isfinite(worst):
        raise ValueError(f"the measured float32-vs-{served_dtype} difference is not finite ({worst!r})")
    tolerance = max(2.0 * worst, TOLERANCE_MIN, float(floor or 0.0))
    return {"tolerance": tolerance, "tolerance_rule": TOLERANCE_RULE, "tolerance_measured_difference": worst,
            "served_dtype": served_dtype, "vectors": vectors}


def build_scoring_block(w: WatchlistInput, *, engine: Engine, lens_ref: Dict[str, Any], prompts: Sequence[str],
                        served_dtype: str, floor: Optional[float] = None) -> Dict[str, Any]:
    """A complete scoring block, refusing by field what is missing (FR-051.8). `window_aggregation` is COPIED from
    the calibration record, never chosen here (R8)."""
    wid = w.watchlist_id
    if w.stale:
        raise _incomplete(wid, "lens_sha256", "the version was calibrated on another lens file; recalibrate it")
    if not w.definition_id:
        raise _incomplete(wid, "scoring_definition", "no scoring definition is recorded")
    if w.definition_id not in defs.REGISTRY:
        raise handoff_refusal(422, "jlens_scoring_definition_unknown",
                      f"Watchlist {wid!r} names a scoring definition outside the closed registry.",
                      {"watchlist_id": wid, "definition_id": w.definition_id, "registered": sorted(defs.REGISTRY)})
    calibration = w.calibration
    if not calibration:
        raise _incomplete(wid, "calibration", "the version has no calibration record")
    for name in ("scope", "window_aggregation"):
        if not calibration.get(name):
            raise _incomplete(wid, f"calibration.{name}", f"the calibration record does not state {name}")
    if not w.layers:
        raise _incomplete(wid, "layers", "no layers are recorded")
    if not w.control_tokens:
        raise _incomplete(wid, "control_set", "no control tokens are recorded")
    if not w.concepts:
        raise _incomplete(wid, "concepts", "no concepts are recorded")
    for i, c in enumerate(w.concepts):
        if c.get("threshold") is None:
            raise _incomplete(wid, f"concepts[{i}].threshold", "a concept has no calibrated threshold")
    how = calibration["window_aggregation"]
    concept_ids = _first_pieces(engine, [c["token"] for c in w.concepts], wid, "concepts")
    control_ids = _first_pieces(engine, w.control_tokens, wid, "control_set")
    layers = [int(l) for l in w.layers]
    return {
        "definition_id": w.definition_id,
        "window_aggregation": how,
        "lens": dict(lens_ref),
        "layers": layers,
        "control_set": {"tokens": list(w.control_tokens), "token_ids": control_ids, "source": dict(w.control_source)},
        "concepts": [{"concept_index": i, "token": c["token"], "token_ids": concept_ids[i],
                      "threshold": float(c["threshold"])} for i, c in enumerate(w.concepts)],
        "calibration": dict(calibration),
        "test_vectors": build_test_vectors(engine, prompts, layers=layers, definition_id=w.definition_id,
                                           concept_ids=concept_ids, control_ids=control_ids, how=how,
                                           served_dtype=served_dtype, floor=floor),
    }


def public_prompts() -> List[str]:
    """The public prompt list: the package copy `schemas/vendored/jlens-test-vector-prompts.json` (the image's build
    context is `backend/`, so `docs/` is not in it), pinned byte-equal to `docs/schemas/` by
    `test_jlens_handoff_builder.py::test_prompt_copy_is_byte_equal`."""
    path = Path(__file__).resolve().parents[1] / "schemas" / "vendored" / "jlens-test-vector-prompts.json"
    return list(json.loads(path.read_text(encoding="utf-8"))["prompts"])


# ── assembly ───────────────────────────────────────────────────────────────────────────────────────────────────────


@dataclass
class LensFacts:
    """What the export states about the lens, read by the worker from the artifact directory."""

    slug: str
    lens_sha256: str
    band_report_sha256: Optional[str]
    artifact: Dict[str, Any]
    weights_identity: Dict[str, Any]
    publication: Dict[str, Any]


def lens_ref_of(facts: LensFacts) -> Dict[str, Any]:
    return {"slug": facts.slug, "lens_sha256": facts.lens_sha256,
            "shipped_lens_sha256": facts.publication["shipped_lens_sha256"]}


def new_handoff_id() -> str:
    return "ho_" + os.urandom(8).hex()


def assemble(facts: LensFacts, gate: Dict[str, Any], *, watchlists: Sequence[Dict[str, Any]],
             profiles: Sequence[Dict[str, Any]], handoff_id: Optional[str] = None,
             created_at: Optional[str] = None, commit: Optional[str] = None) -> Dict[str, Any]:
    """The top-level document (FTDD 4.1). `gate` is the route's block as the worker re-checked it: carried when a
    decision is recorded; `lens_gate` is its state mapped (`none|stale → ungated`); an override record rides beside."""
    publication = {k: facts.publication.get(k) for k in ("repo", "revision", "path_in_repo", "files",
                                                         "local_lens_sha256", "shipped_lens_sha256",
                                                         "published_at", "published_by")}
    has_decision = bool(gate.get("applies") and gate.get("decision"))
    return {
        "kind": KIND_HANDOFF,
        "handoff_id": handoff_id or new_handoff_id(),
        "created_at": created_at or now_iso(),
        "producer": {"app": "miworkbench", "commit": commit},
        "lens": {"slug": facts.slug, "lens_sha256": facts.lens_sha256,
                 "band_report_sha256": facts.band_report_sha256, "artifact": facts.artifact,
                 "publication": publication},
        "weights_identity": facts.weights_identity,
        "identity_check": "match",
        "gate": dict(gate) if has_decision else None,
        "lens_gate": LENS_GATE_OF_STATE.get(gate.get("state"), "ungated") if has_decision else "ungated",
        "override": gate.get("override"),
        "watchlists": list(watchlists),
        "profiles": list(profiles),
    }


def check(document: Dict[str, Any]) -> None:
    """Refuse `jlens_handoff_invalid` with the first violation (FTID 3.3): a document that breaks a rule is never
    written."""
    violations = validate(document)
    if violations:
        first = violations[0]
        raise handoff_refusal(422, "jlens_handoff_invalid",
                      f"The handoff breaks contract rule {first['rule']} at {first['path'] or '/'}: {first['message']}",
                      {"rule": first["rule"], "path": first["path"], "violations": violations[:20]})


def write(directory: Path, document: Dict[str, Any]) -> Path:
    """`handoffs/<id>.json` in the artifact directory, written beside and renamed (atomic)."""
    target_dir = Path(directory) / HANDOFF_DIR
    target_dir.mkdir(exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".handoff.", dir=target_dir)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(document, fh, indent=1, sort_keys=True)
    target = target_dir / f"{document['handoff_id']}.json"
    os.replace(tmp, target)
    return target


#: THE NAMES CHOSEN AT EXPORT (demo gap G1, 2026-12-19), kept BESIDE the document, never in it: the profile document
#: (`miworkbench.jlens-intervention-profile/v1`) is closed (`additionalProperties: false`) and miServer validates it
#: against its vendored copy, so a name field would be refused there. `handoffs/names/<handoff_id>.json` maps
#: `record_key -> name`; send_jlens_handoff_to_miserver applies each with miServer's rename after the import.
NAMES_DIR = "names"
PROFILE_NAME_MAX = 128


def clean_profile_names(names: Optional[Dict[str, str]]) -> Dict[str, str]:
    """`record_key -> name`, each name trimmed; a blank or over-long name is refused (as miServer's rename does)."""
    out: Dict[str, str] = {}
    for key, name in (names or {}).items():
        trimmed = (name or "").strip()
        if not 1 <= len(trimmed) <= PROFILE_NAME_MAX:
            raise ValueError(f"profile_names[{key!r}] must be 1 to {PROFILE_NAME_MAX} characters after trimming")
        out[str(key)] = trimmed
    return out


def write_profile_names(directory: Path, handoff_id: str, names: Dict[str, str]) -> Optional[Path]:
    """Store the export's profile names beside the handoff (atomic); nothing is written when none were given."""
    if not names:
        return None
    target_dir = Path(directory) / HANDOFF_DIR / NAMES_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".names.", dir=target_dir)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(names, fh, indent=1, sort_keys=True)
    target = target_dir / f"{handoff_id}.json"
    os.replace(tmp, target)
    return target


def read_profile_names(directory: Path, handoff_id: str) -> Dict[str, str]:
    """The names stored with a handoff at export (`record_key -> name`), or `{}`."""
    if not HANDOFF_ID_RE.match(handoff_id or ""):
        return {}
    loaded = _load(Path(directory) / HANDOFF_DIR / NAMES_DIR / f"{handoff_id}.json")
    return {str(k): str(v) for k, v in (loaded or {}).items() if isinstance(v, str)}


@dataclass
class ExportRequest:
    watchlist_ids: List[str] = field(default_factory=list)
    profile_record_keys: List[str] = field(default_factory=list)
    acknowledge_unvalidated: Dict[str, str] = field(default_factory=dict)
    positions_scope: Dict[str, str] = field(default_factory=dict)
    test_vector_tolerance: Optional[float] = None
    requested_by: str = "operator"


def build(facts: LensFacts, gate: Dict[str, Any], request: ExportRequest, *, engine: Engine,
          records: Sequence[Dict[str, Any]], watchlists: Sequence[WatchlistInput], prompts: Sequence[str],
          served_dtype: str, progress: Optional[Callable[[float], None]] = None) -> Dict[str, Any]:
    """Assemble and validate a handoff (FTID 3.6 steps 3 to 6, without the write)."""
    lens_ref = lens_ref_of(facts)
    chosen = select_profiles(records, request.profile_record_keys, request.acknowledge_unvalidated)
    total = max(1, len(chosen) + len(watchlists))
    done = 0
    profiles = []
    for record, ack in chosen:
        positions = request.positions_scope.get(record_key(record), "all")
        profiles.append(build_profile(record, ack, engine=engine, lens_ref=lens_ref, gate=gate, positions=positions,
                                      by=request.requested_by))
        done += 1
        if progress:
            progress(done / total)
    blocks = []
    for w in watchlists:
        blocks.append({"document": w.document,
                       "scoring": build_scoring_block(w, engine=engine, lens_ref=lens_ref, prompts=prompts,
                                                      served_dtype=served_dtype,
                                                      floor=request.test_vector_tolerance)})
        done += 1
        if progress:
            progress(done / total)
    document = assemble(facts, gate, watchlists=blocks, profiles=profiles)
    check(document)
    return document


# ── reading back ───────────────────────────────────────────────────────────────────────────────────────────────────


def _load(path: Path) -> Optional[Dict[str, Any]]:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return loaded if isinstance(loaded, dict) else None


def staleness(document: Dict[str, Any], *, lens_sha256: Optional[str],
              latest_publication: Optional[Dict[str, Any]]) -> List[str]:
    """Why a stored handoff no longer describes the lens (FTID §7): its lens file changed, or the lens was published
    again since (miServer would fetch other bytes). Empty when current."""
    reasons = []
    lens = document.get("lens") or {}
    if lens_sha256 is not None and lens.get("lens_sha256") != lens_sha256:
        reasons.append("lens_changed")
    shipped = (lens.get("publication") or {}).get("shipped_lens_sha256")
    if latest_publication is None or latest_publication.get("shipped_lens_sha256") != shipped:
        reasons.append("publication_changed")
    return reasons


def summarise(document: Dict[str, Any], stale_reasons: List[str], violations: List[Dict[str, str]]) -> Dict[str, Any]:
    lens = document.get("lens") or {}
    return {
        "handoff_id": document.get("handoff_id"),
        "created_at": document.get("created_at"),
        "slug": lens.get("slug"),
        "lens_sha256": lens.get("lens_sha256"),
        "shipped_lens_sha256": (lens.get("publication") or {}).get("shipped_lens_sha256"),
        "lens_gate": document.get("lens_gate"),
        "watchlists": len(document.get("watchlists") or []),
        "profiles": len(document.get("profiles") or []),
        "stale": bool(stale_reasons),
        "stale_reasons": stale_reasons,
        "valid": not violations,
    }


def list_handoffs(directory: Path, *, lens_sha256: Optional[str]) -> List[Dict[str, Any]]:
    """Every stored handoff of the lens, newest first, each re-validated and marked `stale` against the lens now."""
    from . import jlens_publications

    folder = Path(directory) / HANDOFF_DIR
    if not folder.is_dir():
        return []
    latest = jlens_publications.latest(directory)
    out = []
    for path in sorted(folder.glob("ho_*.json")):
        document = _load(path)
        if document is None:
            continue
        out.append(summarise(document, staleness(document, lens_sha256=lens_sha256, latest_publication=latest),
                             validate(document)))
    out.sort(key=lambda s: s.get("created_at") or "", reverse=True)
    return out


def read_handoff(directory: Path, handoff_id: str, *,
                 lens_sha256: Union[Optional[str], Callable[[], Optional[str]]]) -> Optional[Dict[str, Any]]:
    """`{document, stale, stale_reasons, violations, warning}` for one stored handoff, or None. A stale or invalid
    document is served marked, never as current (FTID §7).

    `lens_sha256` may be a callable, called only once the document is found: a lookup across every lens then hashes
    only the lens holding the handoff (backend restart 2026-12-25), not ~1 GB per lens in the registry."""
    from . import jlens_publications

    if not HANDOFF_ID_RE.match(handoff_id or ""):
        return None
    document = _load(Path(directory) / HANDOFF_DIR / f"{handoff_id}.json")
    if document is None:
        return None
    if callable(lens_sha256):
        lens_sha256 = lens_sha256()
    reasons = staleness(document, lens_sha256=lens_sha256, latest_publication=jlens_publications.latest(directory))
    violations = validate(document)
    warning = None
    if reasons:
        warning = ("This handoff no longer describes the lens (" + ", ".join(reasons) + "); export a new one before "
                   "importing it into miServer.")
    elif violations:
        warning = "This handoff breaks the contract as it reads now; export a new one."
    return {"document": document, "stale": bool(reasons), "stale_reasons": reasons, "violations": violations,
            "warning": warning}
