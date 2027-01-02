"""The consumer checks: CROSS_IMPLEMENTATION and ROUND_TRIP against a live miServer (ENH-016 053, FR-8; D25).

RE-SCOPED 2026-12-12 AGAINST miServer B2 (`49299e99`). miServer now validates a lens AT MOUNT itself: it computes the
multihop pass@10 ACCEPTANCE (the lens against the logit lens) and runs its own ROUND_TRIP on the eval set's first
prompt, and refuses a mount that fails. What miServer cannot do is compare ITS reader with OURS. So this module:

* CROSS_IMPLEMENTATION (only miWorkbench can run it): for each case, miWorkbench's own readout and miServer's readout
  of the same text through the same lens bytes, in both modes (Jacobian and logit), compared top-k per layer at the
  last position by `check_cross_implementation`. Any disagreement is FAIL; never PASS on a mismatch.
* ROUND_TRIP from our side: `check_round_trip` on what miServer SERVED for those requests (a mounted lens that answers
  nothing is a FAIL). miServer's own mount-time ROUND_TRIP and ACCEPTANCE are read from its lens and recorded beside
  ours (`miserver_validation`), not re-derived.

miServer ABSENT, not holding these bytes, or not mounting them: the answer is `not_run` with the reason and `next`, and
`validation.json` keeps both classes DEFERRED (the four local classes still decide serviceability).

The cases are the published file's (`jlens-readout-cases.json`, 051): its `cases` for this model when it has any, else
its SEMANTIC case's prompt and control prompt, the same text miServer's mount reads. Never a constant here.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from . import miserver_jlens_readout as miserver
from .jlens_validation import CheckClass, CheckStatus, check_cross_implementation, check_round_trip
from .miserver_read import NotConfigured, Unknown

#: Our readout's lens names → miServer's.
TYPES = {"JACOBIAN_LENS": "jacobian", "LOGIT_LENS": "logit"}
TOP_K = 5


def case_prompts(model_repo: Optional[str], path: Optional[Path] = None) -> List[str]:
    """The texts the checks read: the cases file's `cases` for this model, else its semantic prompt and control."""
    from .jlens_readout_cases import CASES_PATH, _load, semantic_case

    document = _load(str(path or CASES_PATH))
    texts = [c["prompt"] for c in document.get("cases", [])
             if isinstance(c, dict) and c.get("prompt") and c.get("model_repo") in (None, model_repo)]
    if texts:
        return texts
    case = semantic_case(model_repo, path)
    return [case.prompt, case.control_prompt]


def not_run(reason: str, next_tool: str) -> Dict[str, Any]:
    return {"status": "not_run", "reason": reason, "next": [{"tool": next_tool, "args": {}}],
            "results": {CheckClass.CROSS_IMPLEMENTATION.value: "deferred", CheckClass.ROUND_TRIP.value: "deferred"}}


def locate(lens_sha256: str) -> Dict[str, Any]:
    """miServer's mounted lens for these bytes, or a `not_run` answer saying why the checks cannot run. No GPU."""
    lens = miserver.find_lens(lens_sha256)
    if isinstance(lens, NotConfigured):
        return not_run(lens.reason, "miserver_status")
    if isinstance(lens, Unknown):
        return not_run(lens.reason, "miserver_status")
    if lens is None:
        return not_run("miServer holds no lens with these bytes; hand the lens off and import it there first",
                       "miserver_import_jlens_lens")
    if not lens.get("mounted"):
        return not_run(f"miServer's lens {lens.get('id')} holds these bytes but is not mounted", "miserver_mount_jlens_lens")
    return {"status": "located", "lens": lens}


def run(*, lens: Dict[str, Any], prompts: Sequence[str], layers: Sequence[int],
        local_readout: Callable[[str], Dict[str, Any]]) -> Dict[str, Any]:
    """Both classes, given miServer's mounted lens and our readout (a function of the text returning our wire format).

    Each text is read ONCE by each implementation, both modes together."""
    lens_id = str(lens["id"])
    comparisons: List[Dict[str, Any]] = []
    served_tokens: List[str] = []
    cross = []
    for text in prompts:
        ours_answer = local_readout(text)
        theirs_answer = miserver.readout(lens_id, text, layers=list(layers), top_n=max(8, TOP_K))
        if isinstance(theirs_answer, (Unknown, NotConfigured)):
            # THE CONSUMER FAILED MID-RUN: the comparison was not made, which is NOT_RUN, never a pass.
            return {**not_run(theirs_answer.reason, "miserver_status"), "partial": comparisons}
        ours = miserver.last_position_tops(ours_answer)
        theirs = miserver.last_position_tops(theirs_answer)
        for our_type, their_type in TYPES.items():
            for layer, our_tokens in sorted(ours.get(our_type, {}).items()):
                their_tokens = theirs.get(their_type, {}).get(layer)
                served_tokens.extend(their_tokens or [])
                result = check_cross_implementation(our_tokens, their_tokens, top_k=TOP_K)
                cross.append(result)
                comparisons.append({"text_sha256": _sha(text), "type": their_type, "layer": layer,
                                    "status": result.status.value, "ours": our_tokens[:TOP_K],
                                    "theirs": (their_tokens or [])[:TOP_K]})
    if not cross:
        cross_status, cross_detail = CheckStatus.FAIL, "no layer was read by both implementations"
    elif any(r.status is CheckStatus.FAIL for r in cross):
        failed = sum(r.status is CheckStatus.FAIL for r in cross)
        cross_status, cross_detail = CheckStatus.FAIL, f"{failed} of {len(cross)} comparisons disagree at top-{TOP_K}"
    elif all(r.status is CheckStatus.PASS for r in cross):
        cross_status, cross_detail = CheckStatus.PASS, f"all {len(cross)} comparisons identical at top-{TOP_K}"
    else:
        cross_status, cross_detail = CheckStatus.NOT_RUN, "some comparisons could not be made"
    trip = check_round_trip(served_tokens or None)
    return {
        "status": "ran",
        "results": {CheckClass.CROSS_IMPLEMENTATION.value: cross_status.value, CheckClass.ROUND_TRIP.value: trip.status.value},
        "details": {CheckClass.CROSS_IMPLEMENTATION.value: cross_detail, CheckClass.ROUND_TRIP.value: trip.detail},
        "comparisons": comparisons,
        "miserver_lens_id": lens_id,
        "miserver_validation": {k: lens.get("validation", {}).get(k) for k in ("ACCEPTANCE", "ROUND_TRIP")}
        if isinstance(lens.get("validation"), dict) else None,
        "miserver_version": miserver.version(),
        "texts": len(prompts),
    }


def _sha(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def record(directory: Path, lens_sha256: str, outcome: Dict[str, Any]) -> None:
    """Rewrite the two classes in the lens's `validation.json`, bound to the lens digest, naming miServer's version.

    Only for a run that RAN: a `not_run` leaves the file (and its DEFERRED entries) untouched. A file describing other
    bytes is refused, never edited."""
    if outcome.get("status") != "ran":
        return
    path = Path(directory) / "validation.json"
    stored = json.loads(path.read_text())
    if stored.get("sha256") != lens_sha256:
        raise ValueError("validation.json describes other bytes than the lens the consumer checks read; revalidate first")
    results = [r for r in stored.get("results", [])
               if r.get("check") not in (CheckClass.CROSS_IMPLEMENTATION.value, CheckClass.ROUND_TRIP.value)]
    for check in (CheckClass.CROSS_IMPLEMENTATION.value, CheckClass.ROUND_TRIP.value):
        results.append({"check": check, "status": outcome["results"][check], "detail": outcome["details"][check]})
    stored["results"] = results
    deferrable = {CheckClass.CROSS_IMPLEMENTATION.value, CheckClass.ROUND_TRIP.value}
    stored["passed"] = len({r["check"] for r in results}) == len(CheckClass) and all(
        r["status"] == CheckStatus.PASS.value or (r["status"] == CheckStatus.DEFERRED.value and r["check"] in deferrable)
        for r in results)
    stored["consumer_checks"] = {
        "ran_at": datetime.now(timezone.utc).isoformat(), "lens_sha256": lens_sha256,
        "miserver_version": outcome.get("miserver_version"), "miserver_lens_id": outcome.get("miserver_lens_id"),
        "miserver_validation": outcome.get("miserver_validation"), "texts": outcome.get("texts"),
    }
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(stored, indent=2, default=str))
    tmp.replace(path)
