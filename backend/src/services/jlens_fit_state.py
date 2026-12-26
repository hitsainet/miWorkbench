"""The saved state of a J-lens fit, so a part can be FITTED FURTHER with more prompts (ENH-016 B4, Part B).

PLAN_resumable_fit.md. A part fitted after this change keeps, beside its lens, `fit_state.pt`: the fp32 halves and
their counts, the SHA-256 of every prompt consumed (counted or skipped, in order), the running-mean snapshot, the
stop counters, the residual statistics, the corpus chain and the delta trajectory. A continuation loads it and is
the same computation as one uninterrupted run (proved bitwise on CPU by `test_jlens_resumable_fit.py`).

A small sidecar `fit_state.json` carries the summary a listing or a route reads (prompts so far, the last delta,
the recipe, the weights identity, the size) without loading the tensors, which are ~2 x d_model^2 x 4 B per layer.

WRITES ARE ATOMIC, as the reference fitter's `_atomic_save`: `torch.save` to a temp file in the same directory,
then `os.replace`, so a crash never leaves a half-written state. A running fit checkpoints to
`<slug>.parts/.checkpoint-<label>.pt` every N counted prompts; a re-run of the same fit recovers from it.

Neither file is served or published: the parts directory is skipped by discovery and the checkpoint is dot-named.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch

from ..ml.jlens_fitter import FitState, FitStateMismatch

STATE_FILE = "fit_state.pt"
SUMMARY_FILE = "fit_state.json"
STATE_VERSION = 1
DEFAULT_CHECKPOINT_EVERY = 50

#: Provenance a continuation must share with the saved state (the fitter compares its own recipe fields).
PROVENANCE_FIELDS = ("weights_identity", "dtype", "library_versions")


def _plain(tensors: Dict[int, torch.Tensor]) -> Dict[int, torch.Tensor]:
    return {int(k): v.detach().to("cpu", torch.float32).contiguous() for k, v in tensors.items()}


def state_to_dict(state: FitState, provenance: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "version": STATE_VERSION,
        "provenance": dict(provenance),
        "recipe": dict(state.recipe),
        "layers": list(state.layers),
        "half_a": _plain(state.half_a),
        "half_b": _plain(state.half_b),
        "count_a": int(state.count_a),
        "count_b": int(state.count_b),
        "consumed": list(state.consumed),
        "skipped": list(state.skipped),
        "snapshot": _plain(state.snapshot),
        "snapshot_n": int(state.snapshot_n),
        "stable": int(state.stable),
        "last_running_mean_change": state.last_running_mean_change,
        "last_split_half": state.last_split_half,
        "converged": bool(state.converged),
        "deltas": [float(d) for d in state.deltas],
        "delta_statistic": state.delta_statistic,
        "delta_statistic_since": int(state.delta_statistic_since),
        "delta_statistic_since_prompt": state.delta_statistic_since_prompt,
        "last_max_layer_change": state.last_max_layer_change,
        "trajectory": [list(t) for t in state.trajectory],
        "residual_sums": {int(k): float(v) for k, v in state.residual_sums.items()},
        "residual_max": {int(k): float(v) for k, v in state.residual_max.items()},
        "residual_counts": {int(k): int(v) for k, v in state.residual_counts.items()},
        "seq_len_sum": int(state.seq_len_sum),
        "segments": json.dumps(state.segments),
    }


def state_from_dict(data: Dict[str, Any]) -> Tuple[FitState, Dict[str, Any]]:
    if data.get("version") != STATE_VERSION:
        raise FitStateMismatch("state_version", data.get("version"), STATE_VERSION)
    state = FitState(recipe=dict(data["recipe"]), layers=list(data["layers"]))
    state.half_a = {int(k): v for k, v in data["half_a"].items()}
    state.half_b = {int(k): v for k, v in data["half_b"].items()}
    state.count_a, state.count_b = int(data["count_a"]), int(data["count_b"])
    state.consumed, state.skipped = list(data["consumed"]), list(data["skipped"])
    state.snapshot = {int(k): v for k, v in data["snapshot"].items()}
    state.snapshot_n, state.stable = int(data["snapshot_n"]), int(data["stable"])
    state.last_running_mean_change = data["last_running_mean_change"]
    state.last_split_half = data["last_split_half"]
    state.converged = bool(data["converged"])
    state.deltas = list(data["deltas"])
    # ABSENT IS MEANINGFUL: a state saved before 2026-12-16 holds deltas of the old statistic (max over layers,
    # previous-mean denominator). None marks it; the fitter restarts the stop window rather than mix the two.
    state.delta_statistic = data.get("delta_statistic")
    state.delta_statistic_since = int(data.get("delta_statistic_since", 0))
    state.delta_statistic_since_prompt = data.get("delta_statistic_since_prompt")
    state.last_max_layer_change = data.get("last_max_layer_change")
    state.trajectory = [list(t) for t in data["trajectory"]]
    state.residual_sums = dict(data["residual_sums"])
    state.residual_max = dict(data["residual_max"])
    state.residual_counts = dict(data["residual_counts"])
    state.seq_len_sum = int(data["seq_len_sum"])
    state.segments = json.loads(data["segments"])
    return state, dict(data["provenance"])


def summary(state: FitState, provenance: Dict[str, Any], state_bytes: int) -> Dict[str, Any]:
    return {
        "version": STATE_VERSION,
        "resumable": True,
        "prompts_total": state.counted,
        "prompts_consumed": len(state.consumed),
        "prompts_skipped": len(state.skipped),
        "last_delta": state.last_running_mean_change,
        "last_max_layer_change": state.last_max_layer_change,
        "delta_statistic": state.delta_statistic,
        "delta_statistic_since": state.delta_statistic_since,
        "delta_statistic_since_prompt": state.delta_statistic_since_prompt,
        "split_half_delta": state.last_split_half,
        "converged": state.converged,
        "trajectory": state.trajectory,
        "segments": state.segments,
        "recipe": state.recipe,
        "provenance": provenance,
        "state_bytes": state_bytes,
    }


def _atomic(path: Path, write) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def save_state(path: Path, state: FitState, provenance: Dict[str, Any]) -> Dict[str, Any]:
    """Write `state` to `path` and its summary beside it (`<stem>.json`), each atomically. Returns the summary."""
    path = Path(path)
    _atomic(path, lambda tmp: torch.save(state_to_dict(state, provenance), tmp))
    info = summary(state, provenance, path.stat().st_size)
    _atomic(summary_path(path), lambda tmp: tmp.write_text(json.dumps(info, sort_keys=True)))
    return info


def load_state(path: Path) -> Tuple[FitState, Dict[str, Any]]:
    """Load a state with weights-only deserialisation (no code runs from the file)."""
    data = torch.load(Path(path), map_location="cpu", weights_only=True)
    return state_from_dict(data)


def summary_path(state_path: Path) -> Path:
    state_path = Path(state_path)
    return state_path.with_name(SUMMARY_FILE) if state_path.name == STATE_FILE else state_path.with_suffix(".json")


def read_summary(state_path: Path) -> Optional[Dict[str, Any]]:
    """The sidecar summary, or None when the state or its summary is absent or unreadable."""
    state_path = Path(state_path)
    side = summary_path(state_path)
    if not state_path.is_file() or not side.is_file():
        return None
    try:
        return json.loads(side.read_text())
    except (OSError, ValueError):
        return None


#: The library_versions key that names the whole miWorkbench build. Every deploy changes it, so comparing it made
#: every saved part unresumable after any push (2026-12-14: step 2 of the prompt-count run was refused although no
#: fitter line had changed). A continuation compares `fitter_code` (a digest of the fitter's own source) instead.
BUILD_KEY = "mistudio"

#: The source files whose lines decide a fit's numbers; their digest is `fitter_code` in the provenance.
FITTER_SOURCES = ("ml/jlens_fitter.py", "services/jlens_fit_state.py")


def fitter_code_digest() -> str:
    """sha256 over the fitter's own source files, in order: what a continuation must share, not the build tag."""
    import hashlib
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    h = hashlib.sha256()
    for rel in FITTER_SOURCES:
        h.update(rel.encode())
        h.update((root / rel).read_bytes())
    return h.hexdigest()


def _libraries_without_build(raw: Any) -> Any:
    """library_versions (a JSON string) without the build key; anything unparseable is compared as given."""
    if not isinstance(raw, str):
        return raw
    try:
        parsed = json.loads(raw)
    except ValueError:
        return raw
    if not isinstance(parsed, dict):
        return raw
    parsed.pop(BUILD_KEY, None)
    return json.dumps(parsed, sort_keys=True)


class FitterCodeChanged(FitStateMismatch):
    """The saved state was fitted by other fitter source than this build's: refused unless acknowledged."""

    def __init__(self, saved: Any, requested: Any) -> None:
        super().__init__("fitter_code", saved, requested)
        self.args = (str(self) + "; to continue anyway pass acknowledge_fitter_change=true: the continuation then "
                     "spans two fitter versions and the part records both digests (fitter_code_chain)",)


def check_provenance(saved: Dict[str, Any], requested: Dict[str, Any], *,
                     acknowledge_fitter_change: bool = False) -> None:
    """Refuse a continuation on different weights, dtype, libraries or fitter code, naming the field.

    The build tag inside library_versions is not compared: the fitter's source digest (`fitter_code`) is. A state
    saved before the digest existed has none, and is admitted on its libraries alone. A differing `fitter_code` is
    ADMITTED only with `acknowledge_fitter_change` (2026-12-15: a change to how a fixed_count fit measures
    convergence made a 500-prompt part unresumable); every other field is still compared, and the continuation
    records both digests in `fitter_code_chain` (see `fitter_code_chain`).
    """
    for key in PROVENANCE_FIELDS:
        a, b = saved.get(key), requested.get(key)
        if key == "library_versions":
            a, b = _libraries_without_build(a), _libraries_without_build(b)
        if a != b:
            raise FitStateMismatch(key, saved.get(key), requested.get(key))
    if saved.get("fitter_code") is not None and saved.get("fitter_code") != requested.get("fitter_code") \
            and not acknowledge_fitter_change:
        raise FitterCodeChanged(saved.get("fitter_code"), requested.get("fitter_code"))
    # The corpus construction (records / chunks); a state saved before it existed drew records.
    # `as_given` (inline prompts, a version) has no construction to compare.
    saved_c, requested_c = (d.get("corpus_construction") or "records" for d in (saved, requested))
    if saved_c != requested_c and "as_given" not in (saved_c, requested_c):
        raise FitStateMismatch("corpus_construction", saved_c, requested_c)


def prior_fitter_chain(saved: Dict[str, Any], counted: int, current: Optional[str]) -> list:
    """The fitter digests that produced the `counted` prompts already in a saved state, oldest first, as
    `[{"fitter_code", "prompts"}]`, WITHOUT a trailing entry for `current` (this run extends that one).

    A state that recorded a chain gives it; one that did not was fitted wholly by its `fitter_code` (or, before the
    digest existed, by code admitted as this build's, as `check_provenance` admits it)."""
    chain = [dict(e) for e in (saved.get("fitter_code_chain") or [])]
    if not chain:
        code = saved.get("fitter_code") or current
        chain = [{"fitter_code": code, "prompts": int(counted)}] if counted else []
    if chain and chain[-1].get("fitter_code") == current:
        chain.pop()
    return chain


def fitter_chain(prior: list, current: Optional[str], counted: int) -> list:
    """`prior` plus this build's digest covering the prompts after them; the full chain for `counted` prompts."""
    covered = sum(int(e.get("prompts") or 0) for e in prior)
    return [*prior, {"fitter_code": current, "prompts": int(counted) - covered}]


def remove_state(path: Path) -> None:
    path = Path(path)
    for p in (path, summary_path(path)):
        if p.exists():
            p.unlink()
