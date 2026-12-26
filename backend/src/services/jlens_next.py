"""The `next` calls of the J-Lens gate's refusals (050 FR-050.8, FTDD §5): each refusal names the call that fixes it.

One constructor per kind of `next` entry, in the shape Feature 039 defined (`next_calls.NextCall`: `{tool,
arguments, why}`, plus `needs` for an argument only the agent can supply). Every constructor registers itself in
`JLENS_NEXT` with an example, and `tests/unit/test_jlens_next_is_live.py` checks each example against the LIVE MCP
registry and the tool's input schema, so a renamed tool or argument fails a test rather than an agent.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from .detector_next import Constructor
from .next_calls import NextCall

#: name -> constructor. Filled by `@jlens_next`; read by the live test.
JLENS_NEXT: Dict[str, Constructor] = {}


def jlens_next(tool: str, **example_kwargs: Any) -> Callable[[Callable[..., NextCall]], Constructor]:
    def register(build: Callable[..., NextCall]) -> Constructor:
        made = Constructor(tool=tool, build=build, example_kwargs=example_kwargs)
        JLENS_NEXT[build.__name__] = made
        return made

    return register


def _call(tool: str, arguments: Dict[str, Any], why: str, needs: Optional[List[str]] = None) -> NextCall:
    entry: NextCall = {"tool": tool, "arguments": {k: v for k, v in arguments.items() if v is not None}, "why": why}
    if needs:
        entry["needs"] = list(needs)
    return entry


@jlens_next("get_jlens_gate", slug="org--model")
def next_read_gate(slug: str) -> NextCall:
    return _call("get_jlens_gate", {"slug": slug},
                 "Read the lens's gate state: its decision, what it is bound to and any standing override.")


@jlens_next("request_jlens_override", slug="org--model", path_class="intervention")
def next_request_override(slug: str, path_class: str) -> NextCall:
    return _call("request_jlens_override", {"slug": slug, "path_class": path_class},
                 "Ask the operator to let this use run on the lens while its gate blocks it; the request waits for the "
                 "operator, and once approved the same request is sent again unchanged.", needs=["reason"])


@jlens_next("record_jlens_gate", model_id="m1", claim_set_replicated=False, rationale="why")
def next_request_gate_record(model_id: str, claim_set_replicated: bool, rationale: str,
                             larger_scale_indicated: bool = False,
                             replication_report_id: Optional[str] = None) -> NextCall:
    return _call("record_jlens_gate", {"model_id": model_id, "claim_set_replicated": claim_set_replicated,
                                       "rationale": rationale, "larger_scale_indicated": larger_scale_indicated,
                                       "replication_report_id": replication_report_id},
                 "An agent's gate record waits for the operator: this files it for approval (POST "
                 "/jlens/gate-requests); once approved, call it again with the same arguments plus "
                 "approval_request_id.")


@jlens_next("compute_jlens_band_report", model_id="m1")
def next_recompute_band_report(model_id: str) -> NextCall:
    return _call("compute_jlens_band_report", {"model_id": model_id},
                 "The stored band report cannot be weighed as it stands; compute it again (with its control seed) "
                 "before recording a gate.", needs=["prompts", "control_seed"])


@jlens_next("get_jlens_replication_report", slug="org--model")
def next_read_replication(slug: str) -> NextCall:
    return _call("get_jlens_replication_report", {"slug": slug},
                 "A GO or GO-AT-LARGER-SCALE gate cites a stored replication report measured on this same lens "
                 "file; read which reports exist.")


@jlens_next("fit_jlens_artifact", model_id="m1", resume_from_part="pc-step")
def next_continue_across_fitter_change(model_id: str, resume_from_part: str) -> NextCall:
    return _call("fit_jlens_artifact", {"model_id": model_id, "resume_from_part": resume_from_part,
                                        "acknowledge_fitter_change": True},
                 "The part was fitted by other fitter source; this continues it anyway. The continuation spans two "
                 "fitter versions and the part records both digests with the prompts each produced "
                 "(fitter_code_chain). Otherwise fit a new part from scratch.", needs=["max_prompts"])


@jlens_next("fit_jlens_artifact", model_id="m1")
def next_refit(model_id: str) -> NextCall:
    return _call("fit_jlens_artifact", {"model_id": model_id},
                 "Fit the lens again on the weights loaded now; a new fit records the weights identity it was fitted "
                 "on.", needs=["prompts"])


@jlens_next("record_jlens_identity", slug="org--model")
def next_record_identity(slug: str) -> NextCall:
    return _call("record_jlens_identity", {"slug": slug},
                 "An acquired lens records no weights identity of its own: state the weights it was fitted on (the "
                 "model's loaded weights, or the commit its publisher names). An agent's record waits for the "
                 "operator.", needs=["reason"])


@jlens_next("publish_jlens_artifact", model_id="m1")
def next_publish(model_id: str) -> NextCall:
    return _call("publish_jlens_artifact", {"model_id": model_id},
                 "A handoff names the bytes miServer fetches from the Hub, so the lens file must be published first "
                 "(its publication records both digests); then export again.", needs=["target_repo"])


@jlens_next("download_dataset", repo_id="org/fit-corpus", split="fit",
            revision="cccccccccccccccccccccccccccccccccccccccc")
def next_download_version(repo_id: str, split: str, revision: str) -> NextCall:
    """052 PD-052-2: a miDataworks version not downloaded here; its split at the publish commit."""
    return _call("download_dataset", {"repo_id": repo_id, "split": split, "revision": revision},
                 "Download the miDataworks version's split at its publish commit (the pinned download), wait for "
                 "status `ready`, then send the same request again.")


@jlens_next("run_jlens_overlap_check", slug="org--model")
def next_run_overlap_check(slug: str) -> NextCall:
    """052 FR-052.11: see which evaluation rows overlap the lens's fitting corpus before acknowledging them."""
    return _call("run_jlens_overlap_check", {"slug": slug},
                 "Check which evaluation rows appear in the lens's fitting corpus; to run anyway, send the request "
                 "again with acknowledge_overlap and a reason.", needs=["sets"])


@jlens_next("list_jlens_fit_parts", model_id="m1")
def next_list_fit_parts(model_id: str) -> NextCall:
    """2026-12-17: a lens id that several models share; one entry per model id."""
    return _call("list_jlens_fit_parts", {"model_id": model_id},
                 "This model's repository has that lens id; list its parts by its model id.")


@jlens_next("list_jlens_artifacts")
def next_list_artifacts() -> NextCall:
    """055 route A: a sweep names no usable J-lens; list the lenses (and their ids) that exist."""
    return _call("list_jlens_artifacts", {},
                 "List every J-lens with its lens_id, layers and gate; name one as artifact_id, or fit one first.")
