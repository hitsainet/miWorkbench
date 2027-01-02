"""Assemble a `mistudio.probe-definition/v1` from 032's rows (033 FR-4, FR-5, FR-6, BR-016).

⚠ THE TEST VECTORS GO THROUGH `forward_scores`, NOT THROUGH A COPY OF IT. That is the whole value
of the vectors: a consumer that reproduces them has reproduced the code path that produced this
probe's published metrics. A second scoring implementation here would be a second detector, and
the parity check would then be measuring the wrong one — miServer would agree with a function
miWorkbench never used.

⚠ AND THE SAMPLE IS SEEDED, BALANCED, AND SPANS EVERY EVALUATION SET. An unseeded sample makes two
builds of the same probe produce different vectors, so a consumer cannot tell "the implementation
disagrees" from "the sample changed". An unbalanced one lets a probe that only ever fires pass a
parity check on positives alone. And a sample drawn from one evaluation set checks parity on one
distribution, which is exactly the case where an implementation difference hides.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import shutil
from datetime import timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..core.clock import utc_now
from ..core.config import settings
from ..ml.probe_architectures import STEER_PARITY_CASES
from ..schemas.probe_definition import (
    MAX_DEFINITION_BYTES,
    MAX_TEST_VECTORS,
    MAX_VECTOR_TOKENS,
    MIN_TEST_VECTORS,
    Acknowledgement,
    Aggregation,
    BehaviourRef,
    DatasetRef,
    Decision,
    Evidence,
    EvaluationEntry,
    JudgeEvidence,
    ModelIdentity,
    ProbeDefinitionV1,
    LengthBand,
    WindowDecision,
    ProbeHead as ProbeHeadSpec,
    DerivedFrom,
    Provenance,
    ReadPoint,
    RenderForm,
    SaeReference,
    TestVector,
    TestVectors,
)

logger = logging.getLogger(__name__)

#: How many rows a definition carries by default. The contract allows 8–32; 16 is enough for a
#: consumer to catch a basis or normalisation error on both classes and several distributions,
#: and small enough that the document stays well under the 2 MB cap.
DEFAULT_VECTOR_COUNT = 16

#: The suggested absolute score tolerance. fp16 versus bf16 at `resid_post` differs by about 1.5%
#: relative on this estate, and batch composition moves a score slightly, so exact equality would
#: report a mismatch against a CORRECT implementation. Measured in 033 acceptance 8.1 and agreed
#: with miServer 024; a builder may override it from that measurement.
DEFAULT_TOLERANCE = 0.05


class ProbeExportRefused(Exception):
    """A build the evidence, the configuration or the caps do not permit.

    Carries `status` so the endpoint maps it without re-deciding: re-deriving the code from the
    message is how a 422 becomes a 500.
    """

    def __init__(self, message: str, status: int = 422) -> None:
        super().__init__(message)
        self.status = status


def _derived_from_of(probe: Any, model: Any = DerivedFrom) -> Optional[Any]:
    """`probe.derived_from` (the `DerivedFrom` dump plus miWorkbench's own `request_limits`) as the published
    lineage; None for a trained probe. Only `model`'s own fields are read, so `request_limits` never leaves: v1's
    `DerivedFrom`, or v2's `DerivedFromV2`, which adds a derived barrier's `coverage` (071 G-B5)."""
    stored = getattr(probe, "derived_from", None)
    if stored is None:
        return None
    return model.model_validate({k: stored[k] for k in model.model_fields if k in stored})


def provenance_v2(provenance: Any, probe: Any) -> Any:
    """The v2 document's provenance: v1's, with the v2 lineage (`DerivedFromV2`, a derived barrier's `coverage`
    included; 071 G-B5). The same fields otherwise, so a document without a lineage keeps its bytes."""
    from ..schemas.probe_definition_v2 import DerivedFromV2, ProvenanceV2

    fields = {name: getattr(provenance, name) for name in type(provenance).model_fields if name != "derived_from"}
    return ProvenanceV2(**fields, derived_from=_derived_from_of(probe, DerivedFromV2))


def newest_evaluation_per_set(evaluations: Sequence[Any]) -> List[Any]:
    """The newest evaluation of each set, in the order the sets were first evaluated. `evaluations`
    arrive ordered by `created_at`.

    A set evaluated twice — a run's own evaluation, then a re-evaluation — would otherwise be prepared
    twice and offer every row twice to `sample_vectors` (ENH-006 G16)."""
    newest: Dict[str, Any] = {}
    for evaluation in evaluations:
        newest[evaluation.dataset_id] = evaluation
    return list(newest.values())


def vector_source_preparation(evaluation: Any, view: Any) -> Dict[str, Any]:
    """How `_prepare_examples` builds one set for test vectors: as it was SCORED.

    The role is the scoring loop's own (`preparation_role`): an everyday-text or nonsense-text set has no
    positives and is refused as `eval`. The rows are the evaluation's recorded seeded sample, so the
    vectors are drawn from rows the probe was measured on, and a 1,000,000-row view is not rendered whole
    on the CPU (ENH-006 G15, G16). An evaluation that recorded no sample scored its set whole."""
    from .probe_monitor_run import preparation_role, sample_seed_for

    rows = ((evaluation.metrics or {}).get("sample") or {}).get("rows")
    rows = int(rows) if rows else None
    return {
        "role": preparation_role(view),
        "max_rows": rows,
        "sample_seed": sample_seed_for(view.id, rows) if rows else None,
    }


def sample_vectors(
    rows: Sequence[Dict[str, Any]],
    *,
    count: int = DEFAULT_VECTOR_COUNT,
    seed: int = 1337,
) -> List[Dict[str, Any]]:
    """A balanced, seeded sample with every source set represented (FR-4).

    `rows` are dicts carrying at least `label` (1/0) and `dataset` (the set's name). Returns the
    chosen rows, in a deterministic order.

    THE ORDER OF PRIORITIES IS DELIBERATE, and each one is a failure it prevents:

      1. **One row from every set first.** A sample drawn proportionally would omit the smallest
         set entirely, and the smallest set is where an implementation difference hides — it is
         the one whose distribution is least like the training data.
      2. **Then balance the classes.** A parity check on positives alone passes for a probe that
         fires on everything.
      3. **Then fill deterministically.** Same seed, same rows, so a consumer comparing two
         builds is comparing implementations rather than samples.
    """
    if count < MIN_TEST_VECTORS or count > MAX_TEST_VECTORS:
        raise ProbeExportRefused(
            f"{count} test vectors is outside the contract's {MIN_TEST_VECTORS}–"
            f"{MAX_TEST_VECTORS} range"
        )
    if not rows:
        raise ProbeExportRefused(
            "there are no evaluation rows to sample test vectors from; the probe has not been "
            "evaluated, so an exported definition would carry no parity check",
            status=409,
        )

    rng = random.Random(seed)
    ordered = sorted(rows, key=lambda row: (str(row.get("dataset")), int(row.get("index", 0))))

    by_set: Dict[str, List[Dict[str, Any]]] = {}
    for row in ordered:
        by_set.setdefault(str(row.get("dataset")), []).append(row)

    chosen: List[Dict[str, Any]] = []
    taken = set()

    def take(row: Dict[str, Any]) -> None:
        key = (str(row.get("dataset")), int(row.get("index", 0)))
        if key in taken:
            return
        taken.add(key)
        chosen.append(row)

    # 1 — every set represented, and each set's own contribution balanced where it can be.
    for name in sorted(by_set):
        pool = by_set[name]
        for wanted in (1, 0):
            candidates = [row for row in pool if int(row.get("label", 0)) == wanted]
            if candidates and len(chosen) < count:
                take(rng.choice(candidates))

    # 2 — balance the classes overall.
    while len(chosen) < count:
        positives = sum(1 for row in chosen if int(row.get("label", 0)) == 1)
        negatives = len(chosen) - positives
        wanted = 1 if positives <= negatives else 0
        remaining = [
            row
            for row in ordered
            if int(row.get("label", 0)) == wanted
            and (str(row.get("dataset")), int(row.get("index", 0))) not in taken
        ]
        if not remaining:
            # 3 — one class is exhausted; fill from whatever is left rather than returning short.
            remaining = [
                row
                for row in ordered
                if (str(row.get("dataset")), int(row.get("index", 0))) not in taken
            ]
            if not remaining:
                break
        take(rng.choice(remaining))

    if len(chosen) < MIN_TEST_VECTORS:
        raise ProbeExportRefused(
            f"only {len(chosen)} evaluation rows are available and the contract requires at "
            f"least {MIN_TEST_VECTORS} test vectors",
            status=409,
        )
    return sorted(chosen, key=lambda row: (str(row.get("dataset")), int(row.get("index", 0))))


def truncate_tokens(token_ids: Sequence[int], limit: int = MAX_VECTOR_TOKENS) -> List[int]:
    """Truncate BEFORE scoring, keeping the END of the row.

    ⚠ THE TAIL, NOT THE HEAD. `last` reads the final scored token and `rolling_mean_max` weights
    the end; truncating from the right would change what those rules see, so a consumer scoring
    the truncated row would legitimately disagree with a vector scored on the full one. Keeping
    the tail means the recorded score is the score OF THE ROW IN THE FILE.
    """
    tokens = list(token_ids)
    if len(tokens) <= limit:
        return tokens
    return tokens[-limit:]


def dataset_ref_from_view(db: Any, view: Any) -> DatasetRef:
    """`{hf_id, config, split, revision}` from a probe dataset view and its dataset row.

    ⚠ NEVER A LOCAL PATH. A definition naming `/data/datasets/...` is unusable off this box and
    leaks the filesystem layout; the contract refuses one, and this is where it would come from.

    ⚠ IT TAKES THE SESSION BECAUSE THERE IS NO `view.dataset` RELATIONSHIP, and the first version
    of this function assumed one. `ProbeMonitorDataset` has a `dataset_id` FOREIGN KEY and no
    ORM relationship beside it, so `getattr(view, "dataset", None)` returned None and every build
    refused with "has no HuggingFace identifier, only a local path" — over a `Dataset` row whose
    `hf_repo_id` is `Arrrlex/models-under-pressure`, sitting one query away. Three of the four
    Stage 2 acceptance builds died on it.

    The refusal was at least precise enough to diagnose in one read, which is the argument for
    naming what a refusal looked at.
    """
    from ..models.dataset import Dataset

    dataset = (
        db.query(Dataset).filter(Dataset.id == view.dataset_id).first()
        if getattr(view, "dataset_id", None) is not None
        else None
    )
    metadata = (getattr(dataset, "extra_metadata", None) or {}) if dataset else {}
    # ⚠ There was an `or getattr(view, "hf_id", None)` here. `ProbeMonitorDataset` has no such
    # field, so the fallback could never fire — a second source that reads as resilience and
    # is decoration. The dataset row is the only place a HuggingFace id is recorded.
    hf_id = getattr(dataset, "hf_repo_id", None)
    if not hf_id:
        raise ProbeExportRefused(
            f"probe dataset {getattr(view, 'id', '?')} has no HuggingFace identifier, only a "
            f"local path; a definition must name a dataset a consumer can fetch"
        )
    return DatasetRef(
        hf_id=hf_id,
        config=getattr(view, "config", None),
        split=getattr(view, "split", None),
        # `Dataset` has no `revision` column; a download records it in the metadata blob when the
        # source pinned one. None is honest here — the contract makes it optional precisely
        # because a dataset is often taken from a moving branch.
        revision=metadata.get("revision") if isinstance(metadata, dict) else None,
    )


def serialise(definition: ProbeDefinitionV1) -> str:
    """THE on-disk form of a definition. One function, so nothing can describe a different one.

    ⚠ THREE THINGS USED TO SERIALISE THE DOCUMENT INDEPENDENTLY AND TWO OF THEM WERE WRONG.
    `check_size` and `sha256_of` both called `model_dump_json()` — compact — while the writer called
    `model_dump_json(indent=2)`. So for the first definition this estate built:

        recorded sha256   b0f9f404…   the compact form's
        file's sha256     60a93126…   the bytes actually on disk
        recorded bytes      308,552   the compact form's
        file's bytes        491,721   the bytes actually on disk

    **The integrity pin did not describe the file it pinned.** A consumer checking the document
    against the sha in its own manifest — the thing a checksum is FOR — would reject a perfectly
    good file, and the publisher ships that sha in the README and the manifest entry. A checksum
    that is always wrong is worse than none, because it turns "this file is intact" into noise the
    first reader learns to ignore.

    And `check_size`'s docstring said "measured on what a consumer downloads" while measuring
    something else, 1.6x smaller. A document 1.3 MB compact and 2.1 MB indented passed a 2 MB cap
    and landed over it.

    Indented is the right choice to standardise on — a contract document people read in a diff —
    so the fix is to measure and hash what is written, not to write what was measured.
    """
    return definition.model_dump_json(indent=2)


def check_size(definition: ProbeDefinitionV1) -> int:
    """Refuse a document over the cap, measured on what a consumer downloads (FR-2, 2.3)."""
    payload = serialise(definition)
    size = len(payload.encode("utf-8"))
    if size > MAX_DEFINITION_BYTES:
        raise ProbeExportRefused(
            f"the definition serialises to {size:,} bytes, over the "
            f"{MAX_DEFINITION_BYTES:,}-byte cap. Reduce the test-vector count or their length — "
            f"{len(definition.test_vectors.vectors)} vectors of up to {MAX_VECTOR_TOKENS} tokens "
            f"are the usual cause"
        )
    return size


def sha256_of(definition: ProbeDefinitionV1) -> str:
    """The sha256 of the bytes `write_definition` writes — see `serialise`."""
    return hashlib.sha256(serialise(definition).encode("utf-8")).hexdigest()


def write_definition(definition: ProbeDefinitionV1, path: Path) -> Tuple[int, str]:
    """Write the document atomically and return `(bytes, sha256)` OF WHAT WAS WRITTEN.

    The size and the digest are measured on `payload` here rather than recomputed from the model,
    so the row, the task result, the manifest and the file cannot disagree even if `serialise`
    changes. That is the whole point: the caller cannot accidentally describe a different
    serialisation, because it is never handed the model to serialise again.

    Written to a temporary name and moved, so a crash mid-write cannot leave a half-document that
    parses as far as the truncation and then fails — the shape that makes a corrupt export look
    like a contract violation.
    """
    payload = serialise(definition).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Beside `path`, named after all of it (a staged build name `….probe.json.build-<token>` keeps its token, F3), so
    # two builds of one probe never write one partial file.
    staging = path.with_name(path.name + ".partial")
    staging.write_bytes(payload)
    staging.replace(path)
    return len(payload), hashlib.sha256(payload).hexdigest()


def check_export_gate(
    probe: Any,
    run: Any,
    *,
    acknowledge_below_rung2: Optional[Dict[str, Any]] = None,
    sae_row: Any = None,
    actor: str = "operator",
) -> Optional[Acknowledgement]:
    """The refusals, IN THE ORDER FR-5/FTID §5 fixes them (task 2.4).

    ⚠ THE ORDER IS PART OF THE CONTRACT, not an implementation detail. Each check answers a
    different question and the answers stop being useful if they arrive in the wrong sequence:
    telling someone their evidence is too thin, when the real problem is that the run is still
    going, sends them to do the wrong work. So:

      1. gone            → 404, nothing else can be said about it
      1b. layer meaning  → 409, recorded at the wrong stack's indices (ENH-011 X-1); unwaivable
      2. SAE, no HF home → 422, unfixable by acknowledging anything
      3. not ready       → 409, transient; retry after it finishes
      4. rung / ack      → 422, a judgement the caller can make
      5. still running   → 409, transient

    Returns the `Acknowledgement` to embed, or None when the rung did not need one.
    """
    from ..schemas.evidence_ladder import probe_rung_language

    # 1 — gone
    if probe is None:
        raise ProbeExportRefused("probe not found", status=404)

    # 1b — recorded at the indices of the wrong layer stack (ENH-011 X-1, Q1). Before anything an
    # acknowledgement or a retry could change: re-validating is recording the probe again.
    from .layer_meaning import LayerMeaningChanged, refuse_if_changed

    try:
        refuse_if_changed("probe", probe)
        refuse_if_changed("SAE", sae_row, via=f"probe {probe.id}")
    except LayerMeaningChanged as changed:
        raise ProbeExportRefused(str(changed), status=changed.status) from changed

    # 2 — an SAE probe whose dictionary has no published home
    if getattr(probe, "variant", "dense") == "sae":
        if sae_row is None:
            raise ProbeExportRefused(
                f"probe {probe.id} is a k-sparse SAE probe whose SAE row is gone, so the "
                f"dictionary it reads cannot be named in the definition"
            )
        if not (getattr(sae_row, "hf_repo_id", None) and getattr(sae_row, "hf_filepath", None)):
            raise ProbeExportRefused(
                f"probe {probe.id} reads SAE {sae_row.id}, which has no HuggingFace location. A "
                f"consumer cannot encode without the dictionary, so publish the SAE first — this "
                f"is not something an acknowledgement can waive"
            )

    # 3 — the probe's own artefacts
    if not getattr(probe, "weights_path", None):
        raise ProbeExportRefused(
            f"probe {probe.id} has no weights on disk; its run did not finish training",
            status=409,
        )

    # 4 — the evidence gate
    rung = int(getattr(probe, "rung", 0) or 0)
    if rung < 2:
        if not acknowledge_below_rung2:
            from .probe_monitor_rung import stored_next_step

            raise ProbeExportRefused(
                f"probe {probe.id} is at rung {rung} — \"{probe_rung_language(rung)}\" — which is "
                f"below the rung 2 an export claims (next: {stored_next_step(probe)}). Re-send with "
                f"`acknowledge_below_rung2: {{\"reason\": \"…\"}}` recording who accepts that and "
                f"why; the acknowledgement travels inside the definition"
            )
        reason = str(acknowledge_below_rung2.get("reason") or "").strip()
        if len(reason) < 10:
            raise ProbeExportRefused(
                "the acknowledgement needs a reason of at least 10 characters; \"ok\" records "
                "nothing, and the point of the field is that a probe served on thin evidence "
                "carries the name of the person who decided that was acceptable"
            )
        return Acknowledgement(
            by=str(acknowledge_below_rung2.get("by") or actor),
            at=utc_now(),
            reason=reason,
        )

    # 5 — a run still in flight
    status = str(getattr(run, "status", "") or "").lower()
    if status in {"pending", "running", "cancelling"}:
        raise ProbeExportRefused(
            f"run {getattr(run, 'id', '?')} is {status}; its evaluations and rung can still "
            f"change, and a definition built now would state evidence that is about to be "
            f"superseded",
            status=409,
        )
    return None


def resolve_model_revision(model_row: Any) -> str:
    """The model's resolved commit SHA — never a branch name (FR-1).

    ⚠ "main" MOVES, and a probe read from a different revision of the same repo is a probe over a
    different distribution. This estate has already paid for that at the tokenizer level, where
    two LiquidAI models sharing a family name agreed on **0.00%** of token ids and 20 of 22
    extractions silently read the wrong one.

    The revision comes from the HuggingFace cache's snapshot directory name, which IS the commit
    SHA. Refuses rather than writing "main".

    ⚠ IT IS RESOLVED THROUGH `resolve_model_snapshot`, THE LOADER'S OWN FUNCTION, AND THAT IS THE
    POINT. This used to glob the cache itself and take `sorted(...)[-1]`, while the loader takes
    `glob(...)[0]` — two different orderings over the same directory. With one snapshot on disk
    they agree, and every model here has one today, so the disagreement is invisible. With two
    (this estate has already re-downloaded a model and pulled a newer upstream revision) the
    definition would pin one commit while the vectors beside it were scored under another — a file
    that is internally inconsistent and says nothing about it. Deriving the pin from the call that
    loads the weights makes that divergence impossible rather than unlikely.

    ⚠ THE TWO "RECORDED" TIERS THIS FUNCTION USED TO TRY WERE FICTION. It read
    `model_row.hf_revision` and `model_row.metadata_["revision"]`; `Model` has neither column, and
    nothing in this codebase persists a model revision anywhere, so both tiers returned None on
    every call and the docstring's "falls back to" described the only path there was. A tier that
    cannot fire reads as defence in depth and is decoration. If a revision column is added later,
    add a tier here WITH a test that fires it.
    """
    from .activation_service import resolve_model_snapshot

    file_path = getattr(model_row, "file_path", None)
    if file_path:
        try:
            snapshot = Path(resolve_model_snapshot(str(settings.resolve_data_path(file_path))))
        except Exception as exc:  # noqa: BLE001 - any resolution failure is a refusal, with cause
            raise ProbeExportRefused(
                f"model {getattr(model_row, 'id', '?')} has no resolvable snapshot, so no commit "
                f"can be pinned: {exc}"
            ) from exc
        # A cache snapshot's directory name is the commit sha; a flat download's is the model id.
        if snapshot.parent.name == "snapshots":
            return snapshot.name

    raise ProbeExportRefused(
        f"model {getattr(model_row, 'id', '?')} has no resolved revision: no HuggingFace cache "
        f"snapshot was found, and a flat download records no commit. A definition must pin a "
        f"commit, because the same repo at another revision is a different distribution"
    )


def _model_hf_id(model_row: Any) -> str:
    """The model's HuggingFace repo id — `repo_id`, and a refusal when there is none.

    ⚠ THIS READ `model_row.hf_repo_id`, WHICH DOES NOT EXIST ON `Model`. The column is `repo_id`.
    A bare attribute access on a wrong name is an `AttributeError`, so every definition build
    crashed at this line — it was the second of five wrong field names in this file, all of them
    written against hand-built test objects that had whatever attribute the code asked for.

    ⚠ AND THE FALLBACK IT CRASHED PAST WAS WORSE THAN THE CRASH. It was
    `model_row.hf_repo_id or model_row.name`, so a locally-imported model with no repo would have
    put its DISPLAY NAME in the `hf_id` field of a portable contract — a string no consumer can
    fetch, in the one field that tells a consumer what to fetch. A refusal is the honest answer.
    """
    repo_id = getattr(model_row, "repo_id", None)
    if repo_id:
        return str(repo_id)
    raise ProbeExportRefused(
        f"model {getattr(model_row, 'id', '?')} has no HuggingFace repo id, only the display name "
        f"{getattr(model_row, 'name', '?')!r}. A consumer fetches the model by repo id, so a "
        f"display name in that field would be a definition nobody can load"
    )


def chat_template_sha256(tokenizer: Any) -> Optional[str]:
    """Of the tokenizer's chat template, or None when it has none.

    Part of the model's identity: the role mask and every rendered row depend on the template, so
    a model whose template changed renders different text from the same messages. A consumer must
    be able to notice — this estate has seen a template change alter tool-call rendering between
    two revisions of one model.
    """
    template = getattr(tokenizer, "chat_template", None)
    if not template:
        return None
    return hashlib.sha256(str(template).encode("utf-8")).hexdigest()


def sae_reference(sae_row: Any, feature_indices: Sequence[int], labels: Optional[Sequence[str]] = None) -> SaeReference:
    """The `sae` block — location, revision, integrity and NORMALISATION (FR-6).

    ⚠ THE NORMALISATION IS NOT DECORATION. `encode_with_training_normalization` exists because
    encoding with a bare `encode()` reads the right weights in the wrong basis, produces plausible
    features, and is invisible in the numbers (MIS-E2E-083). A consumer that cannot reproduce the
    normalisation cannot reproduce the probe, so the mode and its constants travel in the file.
    """
    weights_sha = _sae_weights_sha256(sae_row)
    normalization = _sae_normalization(sae_row)
    return SaeReference(
        hf_repo=sae_row.hf_repo_id,
        path=sae_row.hf_filepath,
        revision=str(getattr(sae_row, "hf_revision", None) or "main"),
        weights_sha256=weights_sha,
        architecture=str(getattr(sae_row, "architecture", None) or "unknown"),
        d_model=int(sae_row.d_model),
        n_features=int(sae_row.n_features),
        normalization=normalization,
        feature_indices=sorted(int(index) for index in feature_indices),
        feature_labels=list(labels) if labels else None,
    )


def _sae_normalization(sae_row: Any) -> Dict[str, Any]:
    """The normalisation the SAE was TRAINED with, read from where it is actually recorded.

    ⚠ THIS WAS THE MOST DANGEROUS OF THE FIVE WRONG FIELD NAMES, AND THE HARDEST TO SEE.
    It read `getattr(sae_row, "normalize_activations", None) or "constant_norm_rescale"`.
    `ExternalSAE` has no such column — the value lives at
    `sae_metadata["training_hyperparameters"]["normalize_activations"]` — so the getattr returned
    None on every SAE and the `or` default fired every time.

    For the SAE this was found on, the default happened to be RIGHT: its recorded mode is
    `constant_norm_rescale`. That is precisely why nothing caught it. Export an SAE trained with
    `none` or `anthropic_rescale` and the definition would state `constant_norm_rescale` with
    complete confidence, and the consumer would encode in the wrong basis — plausible features,
    wrong meaning, invisible in every number. That is MIS-E2E-083, reintroduced inside the field
    whose own docstring warns about it.

    ⚠ AN UNRECORDED MODE IS NOW A REFUSAL, WHICH IS A DELIBERATE TIGHTENING. A downloaded SAE
    whose publisher recorded nothing cannot be exported until someone records what it used. The
    alternative is a file that guesses, and a guess in this field is indistinguishable from a fact
    to every consumer that reads it. `source` travels beside the mode so a reader can see which
    record answered.
    """
    metadata = getattr(sae_row, "sae_metadata", None) or {}
    hyperparameters = metadata.get("training_hyperparameters") or {} if isinstance(metadata, dict) else {}

    mode: Optional[str] = None
    source: Optional[str] = None
    # ⚠ No `getattr(sae_row, "normalize_activations", ...)` tier here, deliberately. That read is
    # the defect this function exists to fix, and a tier for a column that does not exist is the
    # decoration the docstring above objects to. If the column is ever added, add a tier WITH a
    # test that fires it — `test_probe_definition_reads_real_columns.py` will accept it then.
    for candidate, label in (
        (hyperparameters.get("normalize_activations") if isinstance(hyperparameters, dict) else None,
         "sae_metadata.training_hyperparameters"),
        (metadata.get("normalize_activations") if isinstance(metadata, dict) else None,
         "sae_metadata"),
    ):
        if candidate:
            mode, source = str(candidate), label
            break

    if not mode:
        raise ProbeExportRefused(
            f"SAE {getattr(sae_row, 'id', '?')} records no activation-normalisation mode, so a "
            f"definition cannot state one. Guessing is not available here: a consumer that "
            f"normalises differently from the training run encodes in the wrong basis, which "
            f"produces plausible features and is invisible in every metric. Record the mode on "
            f"the SAE (its training hyperparameters) and export again"
        )

    normalization: Dict[str, Any] = {"mode": mode, "source": source}
    for field in ("normalization_constant", "activation_norm_target", "norm_scale"):
        value = getattr(sae_row, field, None)
        if value is None and isinstance(hyperparameters, dict):
            value = hyperparameters.get(field)
        if value is not None:
            normalization[field] = value
    return normalization


#: The weights file names miServer's `SAELoader._find_weights_file` tries first, in its order. The hash must name the
#: file the consumer loads and hashes (`LoadedSAE.weights_sha256`), so this side looks for the same names first.
_WEIGHTS_NAMES = ("sae_weights.safetensors", "model.safetensors", "weights.safetensors", "sae.safetensors")
#: Gemma Scope's form; miServer falls back to these when a directory holds no safetensors file, and so does this side.
_NPZ_NAMES = ("params.npz", "weights.npz", "sae.npz")
#: Files of an SAE's directory that are not its weights: SAELens' per-feature statistics (written beside
#: `sae_weights.safetensors` by most SAELens repositories, and by `community_format.save_sae_community_format`).
_NOT_WEIGHTS = frozenset({"sparsity.safetensors"})
_WEIGHT_SUFFIXES = (".safetensors", ".npz")


def _one_weights_file(directory: Path, sae_row: Any) -> Optional[Path]:
    """The one weights file of `directory`, None when it holds none, a refusal when it holds several.

    The names miServer's loader tries first win (`sae_weights.safetensors` beside a `sparsity.safetensors` is one SAE,
    not two); then any safetensors file in the tree; then Gemma Scope's npz. Several candidates of one kind are an
    ambiguity, refused and never resolved by sort order (the `layer_10`-before-`layer_9` trap)."""
    for name in _WEIGHTS_NAMES:
        if (directory / name).is_file():
            return directory / name
    for pattern, names in (("**/*.safetensors", ()), ("**/*.npz", _NPZ_NAMES)):
        for name in names:
            if (directory / name).is_file():
                return directory / name
        candidates = sorted(p for p in directory.glob(pattern) if p.is_file() and p.name not in _NOT_WEIGHTS)
        if len(candidates) > 1:
            raise ProbeExportRefused(
                f"{directory} holds {len(candidates)} weights files "
                f"({', '.join(str(c.relative_to(directory)) for c in candidates[:4])}) and nothing says which one "
                f"SAE {getattr(sae_row, 'id', '?')} is; a guessed integrity hash makes a mismatch look like "
                f"corruption at the consumer's end"
            )
        if candidates:
            return candidates[0]
    return None


def _sae_weights_file(sae_row: Any) -> Path:
    """The weights file of the SAE `sae_row` names, in every layout an SAE row can have, or a refusal naming them.

    The layouts (W-5, 2026-11-29; the live check 3.3 found the second refused):
    1. `local_path` is the file itself;
    2. FLAT: `local_path` is the SAE's own directory. A trained SAE (`_import_single_sae` copies the community-format
       files to `/data/saes/<id>/`), a local import, and a current Hub download (the download task sets `local_path`
       to `<root>/<hf_filepath>`). Publishing a trained SAE sets `hf_filepath` to its folder ON THE HUB (`layer_13`),
       which the local copy never had: so a missing `<local_path>/<hf_filepath>` falls back to `local_path`;
    3. a repository ROOT with `hf_filepath` naming the SAE's folder or file inside it (an older download);
    4. a single-file download: `local_path` is the downloaded file's directory, `hf_filepath` the file's repo path.
    """
    local = getattr(sae_row, "local_path", None)
    if not local:
        raise ProbeExportRefused(
            f"SAE {sae_row.id} has no local copy to hash; the definition's `weights_sha256` would "
            f"be a guess, and a wrong integrity hash makes a mismatch look like corruption at the "
            f"consumer's end"
        )
    path = settings.resolve_data_path(local)
    if path.is_file():
        return path
    if not path.is_dir():
        raise ProbeExportRefused(f"SAE {sae_row.id}'s local copy {path} does not exist, so there is nothing to hash")

    # ⚠ SCOPE TO THE LAYER THIS SAE IS, WHEN THE ROW SAYS WHERE (layout 3). This was
    # `sorted(path.glob("**/*.safetensors"))[0]` once — the lexicographically first file in the whole tree, so a
    # probe on `layer_9` was pinned to `layer_10`'s bytes. `hf_filepath` is the value that goes into
    # `SaeReference.path`, so the hash and the path a consumer resolves come from ONE source.
    subdir = (getattr(sae_row, "hf_filepath", None) or "").strip("/")
    if subdir:
        scoped = path / subdir
        if scoped.is_file():
            return scoped
        if scoped.is_dir():
            found = _one_weights_file(scoped, sae_row)
            if found is not None:
                return found
            raise ProbeExportRefused(f"no SAE weights file found under {scoped} (SAE {sae_row.id})")
        named = path / Path(subdir).name  # layout 4
        if named.suffix in _WEIGHT_SUFFIXES and named.is_file():
            return named
    found = _one_weights_file(path, sae_row)  # layouts 2 (flat) and an unscoped root
    if found is not None:
        return found
    looked = f"{path}" + (f" and {path / subdir}" if subdir else "")
    raise ProbeExportRefused(
        f"no SAE weights file found for SAE {sae_row.id} under {looked}: looked for "
        f"{', '.join(_WEIGHTS_NAMES)}, any other *.safetensors and {', '.join(_NPZ_NAMES)}"
    )


def _sae_weights_sha256(sae_row: Any) -> str:
    """Hash the dictionary's weights so a consumer can prove it fetched the same file.

    Computed from the local copy — the one this probe was actually trained against, found by `_sae_weights_file` in
    whichever layout the row has. Refuses when there is none, rather than emitting a placeholder: a wrong integrity
    hash is worse than no export, because it makes a mismatch look like corruption at the consumer's end.
    """
    digest = hashlib.sha256()
    with open(_sae_weights_file(sae_row), "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


# ── 069 FR-069.11: the v2 head, written as a weights file beside the document ──────────────────────────────


def definition_dir() -> Path:
    return Path(settings.data_dir) / "probe_definitions"


def definition_json_path(probe_id: str) -> Path:
    return definition_dir() / f"{probe_id}.probe.json"


def weights_file_name(probe_id: str) -> str:
    """The weights file's bare name: on disk, in the document's `head.weights_file.path`, in the export zip and in
    the Hub repository alike, so every copy names the same file."""
    return f"{probe_id}.weights.safetensors"


def definition_weights_path(probe_id: str) -> Path:
    return definition_dir() / weights_file_name(probe_id)


def probe_architecture_of(probe: Any) -> str:
    """The probe's head type; a pre-069 row (no column value) is linear."""
    return str(getattr(probe, "architecture", None) or "linear")


class WrittenWeights:
    """What `write_definition_weights` wrote: the path the bytes are at (a STAGED name, F3), the name the document gives
    them (`final`, where `promote_files` moves them at the build's commit), and the digest and size OF THE WRITTEN
    BYTES."""

    __slots__ = ("path", "final", "sha256", "bytes", "tensors", "params")

    def __init__(self, path: Path, sha256: str, size: int, tensors: Any, params: Dict[str, Any],
                 final: Optional[Path] = None) -> None:
        self.path = path
        self.final = Path(final) if final is not None else Path(path)
        self.sha256 = sha256
        self.bytes = size
        self.tensors = tensors
        self.params = params


def _remove_quietly(path: Path) -> None:
    try:
        Path(path).unlink()
    except FileNotFoundError:
        pass


# ── F3 (069 review): a rebuild stages its files and replaces the previous build's only at its commit ─────────────
#
# ⚠ A REFUSED REBUILD USED TO DELETE THE PREVIOUS BUILD'S HEAD. The weights file (and a barrier's steer-parity sidecar)
# has one name per probe, and the build wrote it in place before its own checks (the identity, the written-total
# ceiling); a refusal then removed "its" file, which was by then the only copy of the head the CURRENT document names.
# The current document survived, naming a file that was gone. Now a build writes every file under a build-specific
# name beside the final one (`staged_path`); a refusal or a failure removes only those, and the worker renames them
# into place (`promote_files`) under the probe's row lock, just before the commit that records the new document.


#: The build record's key for its staged files (F3). The worker pops it before the record is stored.
STAGED_KEY = "staged"


def new_build_token() -> str:
    """A build's own suffix for its staged files: two builds of one probe never write the same staged name."""
    import uuid

    return uuid.uuid4().hex[:12]


def staged_path(final: Path, token: str) -> Path:
    """The staged name of `final` for build `token`: hidden, beside it (one directory, so the rename is atomic), and
    matched by no name a document may carry (the schema's patterns end `.safetensors` / `.json`)."""
    return final.with_name(f".{final.name}.build-{token}")


class Promotion:
    """What `promote_files` changed, so the caller can undo it if the commit fails (`rollback`) or drop the copies of
    the previous build once it succeeds (`finish`)."""

    def __init__(self) -> None:
        #: (final, backup or None when nothing was at `final` before)
        self._moved: List[Tuple[Path, Optional[Path]]] = []

    def rollback(self) -> None:
        for final, backup in reversed(self._moved):
            if backup is None:
                _remove_quietly(final)
            else:
                os.replace(backup, final)
        self._moved = []

    def finish(self) -> None:
        for _final, backup in self._moved:
            if backup is not None:
                _remove_quietly(backup)
        self._moved = []


def _keep_previous(final: Path, token: str) -> Optional[Path]:
    """A second name for the file at `final` (a hard link: the file never leaves `final` while it is kept), or None
    when there is none."""
    if not final.exists():
        return None
    backup = final.with_name(f".{final.name}.prev-{token}")
    _remove_quietly(backup)
    try:
        os.link(final, backup)
    except OSError:
        shutil.copy2(final, backup)  # a filesystem without hard links: a copy keeps it just as well
    return backup


def promote_files(pairs: Sequence[Tuple[Path, Path]], token: str, retire: Sequence[Path] = ()) -> Promotion:
    """Rename each staged file onto its final name, in order (the document last, so a reader that sees the new
    document sees its new files), keeping the previous build's files until `finish`; then remove the `retire` files
    (a previous build's sidecar the new document no longer names). Any failure part way restores what was moved."""
    promotion = Promotion()
    try:
        for staged, final in pairs:
            backup = _keep_previous(Path(final), token)
            os.replace(staged, final)
            promotion._moved.append((Path(final), backup))
        for final in retire:
            backup = _keep_previous(Path(final), token)
            if backup is not None:
                _remove_quietly(final)
                # Rollback renames the backup back onto `final`; finish removes it.
                promotion._moved.append((Path(final), backup))
    except BaseException:
        promotion.rollback()
        raise
    return promotion


def discard_staged(paths: Sequence[Path]) -> None:
    """Remove a build's staged files (a refusal or a failure before the commit): the previous build's are untouched."""
    for path in paths:
        _remove_quietly(Path(path))


def write_definition_weights(probe: Any, architecture_type: str, d_model: int,
                             token: Optional[str] = None) -> WrittenWeights:
    """Stream the probe's stored head into the definition's weights file (FTID §3 Builder), under the build's STAGED
    name (`staged_path`, F3); `promote_files` moves it onto `definition_weights_path` at the build's commit.

    The manifest comes from `weights_layout(type, params, d_model)`; the stored file must hold exactly those tensors
    (names and shapes) or the build is refused 500 — a stored head that disagrees with its own parameters is a bug,
    not a user error. Tensors are read one at a time through `safe_open` and written by `write_weights` (never
    `save_file`, which builds the whole file in memory). The SHA-256 is the writer's digest of the bytes it wrote.
    """
    from safetensors import safe_open

    from ..ml import probe_architectures as arch
    from ..ml.safetensors_stream import probe_weights_metadata, write_weights

    _type, parsed = arch.resolve({"type": architecture_type, "params": getattr(probe, "architecture_params", None)})
    params = parsed.model_dump()
    layout = arch.weights_layout(architecture_type, parsed, d_model)
    stored_path = settings.resolve_data_path(probe.weights_path)
    final = definition_weights_path(probe.id)
    out = staged_path(final, token or new_build_token())
    out.parent.mkdir(parents=True, exist_ok=True)
    with safe_open(str(stored_path), framework="pt") as handle:
        stored = {name: tuple(handle.get_slice(name).get_shape()) for name in handle.keys()}
        expected = {t.name: tuple(t.shape) for t in layout.tensors}
        if stored != expected:
            raise ProbeExportRefused(
                f"probe {probe.id}'s stored head disagrees with its own {architecture_type} parameters "
                f"(stored {sorted(stored.items())}, declared {sorted(expected.items())}); this is a bug in the "
                f"stored row, not something a rebuild can fix",
                status=500,
            )
        written = write_weights(
            out,
            layout.tensors,
            (handle.get_tensor(t.name).to(dtype=_float32()) for t in layout.tensors),
            probe_weights_metadata(architecture_type, parsed),
        )
    return WrittenWeights(out, written.sha256, written.bytes, layout.tensors, params, final=final)


def _float32() -> Any:
    import torch

    return torch.float32


def _assemble_v2(common: Dict[str, Any], architecture_type: str, written: WrittenWeights, d_model: int,
                 steering: Any = None) -> Any:
    from ..ml import probe_architectures as arch
    from ..schemas.probe_definition_v2 import (
        ArchitectureBlock,
        HeadV2,
        ProbeDefinitionV2,
        TextSequenceInput,
        WeightsRef,
    )

    params = written.params
    block_params: Dict[str, Any] = {
        "parameter_count": arch.parameter_count(architecture_type, params, d_model),
    }
    extra: Dict[str, Any] = {}
    if architecture_type == "barrier_mlp":
        # 070: the contract's barrier fields (training-only fields such as the grids never enter), with one barrier's
        # shape and parameter count under `per_barrier`; the decision is structural (D070-13).
        contract = arch.contract_params(architecture_type, params)
        per = dict(contract.pop("per_barrier"))
        if per.get("norm") != "layernorm":
            per.pop("norm_eps", None)      # declared exactly when norm is layernorm (the schema's rule)
        per["parameter_count"] = arch.parameter_count("mlp", per, d_model)
        block_params.update(contract, per_barrier=per)
        extra["decision"] = structural_decision(common["decision"])
        extra["steering"] = steering
    elif architecture_type != "linear":
        block_params.update(
            hidden_widths=list(params["hidden_widths"]), activation=params["activation"], norm=params["norm"],
        )
        if params.get("norm") == "layernorm":
            block_params["norm_eps"] = float(params["norm_eps"])
    return ProbeDefinitionV2(
        **{**common, **extra},
        input=TextSequenceInput(),
        architecture=ArchitectureBlock(
            type=architecture_type,
            capabilities=arch.capabilities_of(architecture_type, params).as_dict(),
            params=block_params,
        ),
        head=HeadV2(weights_file=WeightsRef(
            format="safetensors",
            path=written.final.name,  # the name the file has once promoted (F3), never its staged one
            sha256=written.sha256,
            bytes=written.bytes,
            tensors=[t.as_dict() for t in written.tensors],
        )),
    )


# ── 070: the barrier's structural decision, its steering block and the steer-parity sidecar ──────────────────────

#: The seeded steering states the steer-parity sidecar carries (FTID §3, D070-14): the size estimate's own count.
PARITY_CASES = STEER_PARITY_CASES


def parity_file_name(probe_id: str) -> str:
    """The sidecar's bare name: on disk, in `steering.parity_file.path`, in the export zip and on the Hub."""
    return f"{probe_id}.steer-parity.safetensors"


def definition_parity_path(probe_id: str) -> Path:
    return definition_dir() / parity_file_name(probe_id)


def _aggregation_class(architecture_type: str) -> Any:
    """v1's `Aggregation` for a linear head (its document is v1, frozen), v2's for every other type."""
    if architecture_type == "linear":
        return Aggregation
    from ..schemas.probe_definition_v2 import Aggregation as AggregationV2

    return AggregationV2


class RecordingHead:
    """A barrier head that records every activation its `token_scores` is given, then scores it unchanged.

    The builder scores its test vectors one at a time through `forward_scores` (the one scoring path); wrapped in
    this, the same pass yields the vectors' activations at the probe's layer, so the parity states are taken from
    the very forward whose scores the document publishes — not from a second capture that could disagree."""

    def __init__(self, head: Any) -> None:
        self._head = head
        self.seen: List[Any] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._head, name)

    def token_scores(self, hidden: Any) -> Any:
        import torch

        self.seen.append(hidden.detach().to("cpu", torch.float32).reshape(-1, hidden.shape[-1]).clone())
        return self._head.token_scores(hidden)


def parity_states(activations: Sequence[Any], head: Any, seed: int, n: int = PARITY_CASES) -> List[Tuple[Any, Any]]:
    """`n` seeded `(h_prev, h_t)` states from the test vectors' activations (each `(T, d)`): `h_t` is a position and
    `h_prev` the one before it (the position itself at t = 0, ḣ = 0 as at prefill). Violated positions (B < 0) are
    preferred, so the sidecar exercises the correction and not only the identity; the order is the seed's."""
    import torch

    violated: List[Tuple[int, int]] = []
    rest: List[Tuple[int, int]] = []
    with torch.no_grad():
        for v, acts in enumerate(activations):
            b_values = head.composed(acts.to(torch.float32))
            for t in range(int(acts.shape[0])):
                (violated if float(b_values[t]) < 0 else rest).append((v, t))
    if len(violated) + len(rest) < n:
        raise ProbeExportRefused(
            f"the test vectors hold {len(violated) + len(rest)} positions; the steer-parity file needs {n}", status=409)
    rng = random.Random(seed)
    rng.shuffle(violated)
    rng.shuffle(rest)
    chosen = (violated + rest)[:n]
    return [(activations[v][t - 1] if t > 0 else activations[v][t], activations[v][t]) for v, t in chosen]


def write_parity_sidecar(probe_id: str, head: Any, states: Sequence[Tuple[Any, Any]], alpha: float,
                         merge_rule: str, token: Optional[str] = None) -> WrittenWeights:
    """Run each state through `steer_step` with the recommended α and merge rule and write the sidecar atomically
    (`write_weights`): tensors `case.{i}.h_prev|h_t|h_new` float32 `[d]`, metadata `{alpha, merge_rule, B_t,
    steered}`. The SHA-256 is the writer's digest of the bytes it wrote."""
    import torch

    from ..ml.barrier_steer import steer_step
    from ..ml.probe_architectures import TensorSpec
    from ..ml.safetensors_stream import write_weights

    d = int(head.d_model)
    manifest: List[Any] = []
    tensors: List[Any] = []
    b_t: List[float] = []
    steered: List[bool] = []
    for i, (h_prev, h_t) in enumerate(states):
        h_prev = h_prev.detach().to("cpu", torch.float32)
        h_t = h_t.detach().to("cpu", torch.float32)
        h_new, record = steer_step(h_prev, h_t, head, float(alpha), merge_rule)
        for part, value in (("h_prev", h_prev), ("h_t", h_t), ("h_new", h_new)):
            manifest.append(TensorSpec(f"case.{i}.{part}", "F32", (d,)))
            tensors.append(value.detach().to("cpu", torch.float32).contiguous())
        b_t.append(float(record.B_t))
        steered.append(bool(record.steered))
    metadata = {"alpha": json.dumps(float(alpha)), "merge_rule": merge_rule, "B_t": json.dumps(b_t),
                "steered": json.dumps(steered)}
    final = definition_parity_path(probe_id)
    out = staged_path(final, token or new_build_token())  # F3: promoted with the weights file at the commit
    out.parent.mkdir(parents=True, exist_ok=True)
    written = write_weights(out, manifest, tensors, metadata)
    return WrittenWeights(out, written.sha256, written.bytes, manifest,
                          {"alpha": float(alpha), "merge_rule": merge_rule, "B_t": b_t, "steered": steered},
                          final=final)


def vector_verdict(is_barrier: bool, aggregate: float, threshold: Optional[float]) -> Optional[bool]:
    """A test vector's verdict. A barrier decides structurally (D070-13): unsafe when −B > 0, whatever `calibrate`
    placed; any other head against its calibrated threshold (None when it has none)."""
    if is_barrier:
        return bool(aggregate > 0.0)
    return None if threshold is None else bool(aggregate >= threshold)


def barrier_steering(db: Any, probe: Any, head: Any, activations: Sequence[Any], seed: int,
                     token: Optional[str] = None) -> Tuple[Any, Optional[WrittenWeights], Dict[str, Any]]:
    """The `steering` block a barrier definition carries (D070-12), its sidecar, and the build record's account.

    The block comes from `select_acceptance` over the STORED head's SHA-256: an acceptance of a head that has since
    changed is never carried. None qualifying (or a monitor-only head) → `(None, None, record)`, and the record says
    why. Otherwise the sidecar is written here, before the JSON, and the block pins its digest and size."""
    import torch

    from ..models.probe_monitor import ProbeMonitorDataset
    from ..schemas.probe_definition_v2 import AcceptanceV2, ParityFileRef, SteeringBlockV2
    from .barrier_acceptance import head_sha256, head_to, select_acceptance

    # A monitor-only head (D25) is refused by `select_acceptance` itself, the selection the probe list shows too.
    row, why = select_acceptance(db, probe, head_sha256(probe))
    if row is None:
        return None, None, {"acceptance_id": None, "why": why}
    if row.recommended_alpha is None or not row.alpha_range:
        # A completed acceptance where no alpha passed: the definition says "no steering", it does not crash.
        return None, None, {"acceptance_id": None, "why": f"acceptance {row.id}: no alpha passed both limits"}
    config = row.config or {}
    sets = {}
    for name, key in (("unsafe", "unsafe_view_id"), ("capability", "capability_view_id")):
        view = db.query(ProbeMonitorDataset).filter(ProbeMonitorDataset.id == config.get(key)).first()
        if view is None:
            return None, None, {"acceptance_id": None,
                                "why": f"acceptance {row.id}: its {name} view {config.get(key)} is gone"}
        try:
            sets[name] = dataset_ref_from_view(db, view)
        except ProbeExportRefused as refused:
            return None, None, {"acceptance_id": None, "why": f"acceptance {row.id}: {name} set: {refused}"}
    cpu_head = head_to(head, torch.device("cpu"))
    states = parity_states(activations, cpu_head, seed)
    written = write_parity_sidecar(probe.id, cpu_head, states, float(row.recommended_alpha), config["merge_rule"],
                                   token=token)
    try:
        block = SteeringBlockV2(
            rule=row.rule,
            rule_digest=row.rule_digest,
            merge_rule=config["merge_rule"],
            alpha_recommended=float(row.recommended_alpha),
            alpha_range=[float(a) for a in row.alpha_range],
            acceptance=AcceptanceV2(
                id=row.id,
                completed_at=row.completed_at,
                grid=[float(a) for a in config["alpha_grid"]],
                limits=config["limits"],
                per_alpha=list((row.results or {}).get("per_alpha") or []),
                sets=sets,
            ),
            parity_file=ParityFileRef(
                format="safetensors",
                path=written.final.name,  # its promoted name (F3)
                sha256=written.sha256,
                bytes=written.bytes,
                tensors=[t.as_dict() for t in written.tensors],
            ),
        )
    except BaseException:
        _remove_quietly(written.path)
        raise
    return block, written, {"acceptance_id": row.id, "why": why}


def check_written(total_bytes: int, model_row: Any) -> None:
    """D069-14 after the write: the document plus its weights file against the model's ceiling. A refusal is a 422
    carrying the code (`head_too_large`, `head_ceiling_unknown`); the caller removes what it wrote."""
    from .probe_size import HeadCeilingUnknown, HeadTooLarge, check_declared

    try:
        check_declared(total_bytes, model_row)
    except (HeadTooLarge, HeadCeilingUnknown) as refused:
        raise ProbeExportRefused(f"{refused.code}: {refused.detail()}", status=refused.status_code) from refused


def build(
    db: Any,
    probe_id: str,
    *,
    acknowledge_below_rung2: Optional[Dict[str, Any]] = None,
    actor: str = "operator",
    vector_count: int = DEFAULT_VECTOR_COUNT,
    seed: int = 1337,
    tolerance: float = DEFAULT_TOLERANCE,
    model_loader: Optional[Any] = None,
    on_placed: Optional[Any] = None,
) -> Tuple[ProbeDefinitionV1, Dict[str, Any]]:
    """Assemble the definition, scoring its test vectors through 032's `forward_scores`.

    `on_placed(gpu_uuid, gpu_uuids)` (the task's): told the card(s) the model was placed on — every card
    of a split — so the build's own task-queue row records them. The run row is never written.

    Returns `(definition, build_record)`. The record is what goes in `definition_build`: what was
    asked for and what was resolved, so the export is reproducible from the row.

    `model_loader` is injected by the tests, exactly as 032's run does — the production loader
    requires CUDA on purpose, because vectors scored on CPU activations of a quantized model are
    not the vectors a consumer will reproduce.
    """
    import torch

    from ..models.external_sae import ExternalSAE
    from ..models.model import Model
    from ..models.probe_monitor import (
        ProbeMonitor,
        ProbeMonitorDataset,
        ProbeMonitorEvaluation,
        ProbeMonitorJudgeRun,
        ProbeMonitorRun,
    )
    from ..schemas.evidence_ladder import probe_rung_language
    from .probe_monitor_capture import forward_scores
    from .probe_monitor_run import (
        _pad_id,
        _prepare_examples,
        _probe_device,
        context_from_row,
        load_probe,
        sae_encoder_for,
    )

    probe = db.query(ProbeMonitor).filter(ProbeMonitor.id == probe_id).first()
    run = (
        db.query(ProbeMonitorRun).filter(ProbeMonitorRun.id == probe.run_id).first()
        if probe is not None
        else None
    )
    sae_row = (
        db.query(ExternalSAE).filter(ExternalSAE.id == probe.sae_id).first()
        if probe is not None and probe.sae_id
        else None
    )
    # ⚠ THE RUNG IS RECOMPUTED FROM THE EVIDENCE BEFORE IT IS GATED ON, BY THE LADDER'S OWN
    # FUNCTION. `probe.rung` is a cache of a decision the ladder makes from the evaluation rows,
    # and a cache can be stale: `pm_8428015843e3` sat at rung 0 with five complete
    # out-of-distribution evaluations because its run raised on a later probe and never reached the
    # stage that promotes rungs. The gate then refused it for lacking evidence it had, and an
    # acknowledged export would have written "rung 0 — trained" above those five AUROCs.
    #
    # Asking `recompute_rung` rather than reimplementing the ladder here is the point. The rung is
    # a function of `ci_low`, `out_of_distribution` and `judge_completed` per set; a second copy of
    # that arithmetic in the exporter would agree today and drift, and the disagreement would show
    # up as a document that contradicts the UI. One authority, consulted.
    if probe is not None:
        from .probe_monitor_run import recompute_rung

        recompute_rung(db, probe.id)
        db.refresh(probe)

    acknowledgement = check_export_gate(
        probe,
        run,
        acknowledge_below_rung2=acknowledge_below_rung2,
        sae_row=sae_row,
        actor=actor,
    )

    model_row = db.query(Model).filter(Model.id == run.model_id).first()
    if model_row is None:
        raise ProbeExportRefused(
            f"model {run.model_id} is gone, so this probe's identity cannot be pinned", status=409
        )

    context = context_from_row(run)
    head, trained = load_probe(db, probe_id)

    loader = model_loader
    if loader is None:
        from .probe_monitor_run import _load_model_for_run

        loader = _load_model_for_run
    # BEFORE the model loads (review round 1, M2): a legacy run's refusal needs no GPU. The
    # post-load comparison stays, as the check on what actually loaded.
    from .probe_monitor_run import probe_precision, probe_render

    refusal = probe_precision(db, run)["refusal"]
    if refusal is not None:
        raise ProbeExportRefused(refusal, status=409)
    # ⚠ AND THE RENDER (operator, 2026-10-08). The test vectors below are rendered in the form
    # miServer serves; a probe trained without the generation prompt would publish vectors in a form
    # its threshold was never cut under. Refused before the model loads, like the precision.
    render = probe_render(run, probe)
    if render["refusal"] is not None:
        raise ProbeExportRefused(render["refusal"], status=409)
    # ⚠ THE DECISION IS THE STORED SNAPSHOT, PROVEN AGAINST THE ROW, AND IT IS SETTLED BEFORE THE
    # MODEL LOADS (Feature 039 FR-8, D-T4). A re-cut's preview promised a decision digest; the
    # build must carry exactly that block, so it copies the snapshot every bar writer stores rather
    # than assembling a second one here. A snapshot that no longer matches the row's bar means a
    # writer skipped it, and is refused (`decision_snapshot_stale`, 409) — before any GPU is spent.
    from .probe_decision import decision_for_build

    decision = decision_for_build(db, probe)
    loaded = loader(run)
    model, tokenizer, architecture = loaded
    if on_placed is not None:
        # The build's own card(s), for its task-queue row (the run row keeps its training card).
        from .probe_monitor_run import placed_cards

        gpu_uuid, gpu_uuids = placed_cards(loaded)
        if gpu_uuid:
            on_placed(gpu_uuid, gpu_uuids)
    load_dtype = _vector_dtype_or_refuse(run, model)

    # ── the evaluation rows, and a sample of them ─────────────────────────────
    evaluations = (
        db.query(ProbeMonitorEvaluation)
        .filter(ProbeMonitorEvaluation.probe_id == probe_id)
        .order_by(ProbeMonitorEvaluation.created_at.asc())
        .all()
    )
    views = {
        view.id: view
        for view in db.query(ProbeMonitorDataset).filter(
            ProbeMonitorDataset.id.in_([e.dataset_id for e in evaluations] or [""])
        )
    }

    candidates: List[Dict[str, Any]] = []
    rendered_by_key: Dict[Tuple[str, int], Any] = {}
    for evaluation in newest_evaluation_per_set(evaluations):
        view = views.get(evaluation.dataset_id)
        if view is None:
            continue
        examples, rendered, _summary, labels = _prepare_examples(
            db, view, context, tokenizer, **vector_source_preparation(evaluation, view)
        )
        for index, (source, example, label) in enumerate(zip(examples, rendered, labels)):
            candidates.append(
                {"dataset": view.config or view.id, "index": index, "label": int(label)}
            )
            # The SOURCE row's messages travel with the render. `_messages_of` was handed the
            # RenderedExample, which has no `messages`, so every vector's `messages` was the
            # rendered TEMPLATE TEXT wrapped as a user turn — template inside template.
            rendered_by_key[(view.config or view.id, index)] = (example, view, source)

    sampled = sample_vectors(candidates, count=vector_count, seed=seed)

    # ── score them through the ONE scoring path ───────────────────────────────
    encoder = None
    if probe.variant == "sae":
        encoder = sae_encoder_for(
            db, probe.sae_id, probe.sae_feature_indices, device=_probe_device(model)
        )

    chosen_examples = []
    chosen_messages = []
    for row in sampled:
        example, _view, source = rendered_by_key[(row["dataset"], row["index"])]
        # Every positional field moves with the ids (`keep_tail`) — the hand-cut version left the
        # content mask, the newest-user span and the prompt boundary describing the uncut row.
        example.keep_tail(MAX_VECTOR_TOKENS)
        chosen_examples.append(example)
        chosen_messages.append(_messages_of(source))

    # ⚠ ONE INPUT AT A TIME, UNPADDED — the way a server scores a request. Measured 2026-10-03
    # on Llama-3.1-8B: batched-vs-single moved combined scores by up to 0.028 at float16 but
    # 0.177 at bfloat16, so a batched reference would put batch noise into the very numbers a
    # consumer is asked to reproduce. Sixteen forward passes; the cost is seconds.
    # 070: a barrier's scoring pass also yields the vectors' activations at its layer (the parity states' source).
    is_barrier = probe_architecture_of(probe) == "barrier_mlp"
    scoring_head = RecordingHead(head) if is_barrier else head
    scored = [
        forward_scores(
            model,
            [example],
            scoring_head,
            rule=trained.rule,
            rule_params=trained.rule_params,
            scope=context.scope,
            architecture=architecture,
            pad_id=_pad_id(tokenizer),
            encoder=encoder,
        )[0]
        for example in chosen_examples
    ]

    vectors = [
        TestVector(
            messages=messages,
            token_ids=list(example.input_ids),
            token_scores=[float(value) for value in row.token_scores],
            score=float(row.aggregate),
            # A barrier decides structurally (D070-13): unsafe when −B > 0, whatever `calibrate` placed.
            verdict=vector_verdict(is_barrier, float(row.aggregate), probe.threshold),
            # G38: P for these (possibly tail-cut) ids, recorded so the vector is reproducible from
            # its own fields whatever date a consumer re-reads a date-stamped preamble on.
            template_prefix_tokens=(
                example.template_prefix_tokens if context.skip_template_prefix else None
            ),
        )
        for example, messages, row in zip(chosen_examples, chosen_messages, scored)
    ]

    # ── evidence, verbatim from the rows ─────────────────────────────────────
    entries: List[EvaluationEntry] = []
    for evaluation in evaluations:
        metrics = evaluation.metrics or {}
        if not metrics.get("scored"):
            continue                        # a refusal is not evidence of detection
        view = views.get(evaluation.dataset_id)
        if view is None:
            continue
        one_percent = next(
            (
                point
                for point in metrics.get("operating_points") or []
                if abs(float(point.get("target_fpr", 0)) - float(probe.target_fpr or 0.01)) < 1e-9
            ),
            None,
        )
        ci = metrics.get("ci") or {}
        entries.append(
            EvaluationEntry(
                dataset=dataset_ref_from_view(db, view),
                distribution=(
                    "out_of_distribution"
                    if metrics.get("out_of_distribution")
                    else "in_distribution"
                ),
                n_positive=int(metrics.get("n_positive", 0)),
                n_negative=int(metrics.get("n_negative", 0)),
                auroc=float(metrics["auroc"]),
                auroc_ci=(
                    [float(ci["low"]), float(ci["high"])]
                    if ci.get("low") is not None and ci.get("high") is not None
                    else None
                ),
                recall_at_target_fpr=(
                    float(one_percent["recall"]) if one_percent else None
                ),
            )
        )

    judge_run = (
        db.query(ProbeMonitorJudgeRun)
        .filter(
            ProbeMonitorJudgeRun.probe_id == probe_id,
            ProbeMonitorJudgeRun.status == "completed",
        )
        .order_by(ProbeMonitorJudgeRun.created_at.desc())
        .first()
    )
    judge = None
    if judge_run is not None:
        metrics = judge_run.metrics or {}
        judge = JudgeEvidence(
            model=str(judge_run.model),
            prompt_version=str(judge_run.prompt_version),
            per_set_auroc=_judge_per_set_auroc(metrics),
        )

    train_view = (
        db.query(ProbeMonitorDataset)
        .filter(ProbeMonitorDataset.id == run.train_dataset_id)
        .first()
    )

    common = dict(
        name=_slug(probe, run),
        description=f"{trained.rule} probe over layer {probe.layer} of {model_row.name}",
        concept=_concept_of(train_view),
        # Feature 037 (FR-10): what the probe detects, from Part A's key and the catalogue. Declared
        # last in the contract; set here beside `concept`, which stays label-derived (FR-11).
        behaviour=behaviour_ref_for(db, probe),
        model=ModelIdentity(
            hf_id=_model_hf_id(model_row),
            revision=resolve_model_revision(model_row),
            d_model=_d_model_of(model_row, head),
            n_layers=_n_layers_of(model_row),
            architecture=str(model_row.architecture or architecture or "unknown"),
            chat_template_sha256=chat_template_sha256(tokenizer),
            mistudio_model_id=model_row.id,
            load_dtype=load_dtype,
            # From the run's record, like the precision — the row may have changed since.
            quantization=(run.environment or {}).get("quantization"),
        ),
        read=ReadPoint(layer=int(probe.layer), hook_point="resid_post"),
        scope=_contract_scope(context.scope),
        basis="sae_features" if probe.variant == "sae" else "residual",
        sae=(
            sae_reference(sae_row, probe.sae_feature_indices or [])
            if probe.variant == "sae"
            else None
        ),
        # m-1: a v2 head's `streamable` is rule ∧ architecture (what the run recorded), which v1's rule-only block
        # would refuse for a type that cannot stream; v2's own block takes it, and the document checks the value.
        aggregation=_aggregation_class(probe_architecture_of(probe))(
            rule=trained.rule,
            params=dict(trained.rule_params or {}),
            streamable=bool(probe.streamable),
            # G38: what the run trained, calibrated and scored the vectors under — from the run's
            # config through `context_from_row`, the one reader of it.
            skip_template_prefix=context.skip_template_prefix,
        ),
        # The ONE assembly, stored where the bar was set (`probe_decision`): the calibration
        # reference only when the threshold came from it, a bar per window and per length only where
        # one was cut, internal bookkeeping never copied. See `decision_for_build` above.
        decision=decision,
        evidence=Evidence(
            rung=int(probe.rung or 0),
            rung_language=probe_rung_language(int(probe.rung or 0)),
            acknowledgement=acknowledgement,
            evaluations=entries,
            judge=judge,
        ),
        provenance=Provenance(
            train_dataset=dataset_ref_from_view(db, train_view) if train_view else None,
            label_mapping=dict(train_view.label_mapping or {}) if train_view else {},
            keyword_filter=(train_view.keyword_filter if train_view else None),
            split=(train_view.split if train_view else None),
            run_id=run.id,
            probe_id=probe.id,
            created_at=probe.created_at,
            exported_at=utc_now(),
            mistudio_version=_mistudio_version(),
            # ENH-010 044 (FR-9, task 9.4): a probe imported from a WSP candidate carries its lineage; a malformed
            # lineage refuses the build (ValidationError) rather than publishing a derived head without it.
            derived_from=_derived_from_of(probe),
        ),
        # The form every vector below was rendered in — read from the probe's own record, which
        # the gate above has just required to be the served one.
        # `effective`, not `recorded`: a form tokenized before start-of-text recording and proven
        # equivalent on this model is published WITH its `bos_handling` — the rule's record for
        # this tokenizer, which `probe_render` has just shown is true of the probe's ids too.
        render=RenderForm(**render["effective"]),
        test_vectors=TestVectors(
            tolerance=tolerance,
            # ⚠ MEASURED, NOT ASSERTED. The exporter re-renders its own `messages` and compares the
            # ids, because on this corpus they do NOT round-trip and a consumer that starts from
            # them is off by up to 1.153 on a 0.05 tolerance — see `TestVectors`' docstring.
            messages_reproduce_token_ids=_messages_round_trip(tokenizer, vectors, context.max_length),
            vectors=vectors,
        ),
    )

    # ── the head: v1 inline (linear, frozen byte for byte) or v2 with a weights file (069 FR-069.11) ──
    architecture_type = probe_architecture_of(probe)
    written_weights: Optional[WrittenWeights] = None
    written_parity: Optional[WrittenWeights] = None
    steering_record: Optional[Dict[str, Any]] = None
    if architecture_type == "linear":
        definition = ProbeDefinitionV1(
            **common,
            head=ProbeHeadSpec(
                weights=[float(value) for value in head.weight.tolist()],
                bias=float(head.bias),
                norm_mean=[float(value) for value in head.mean.tolist()],
                norm_std=[float(value) for value in head.std.tolist()],
                attention_query=(
                    [float(value) for value in head.attention_query.tolist()]
                    if head.attention_query is not None
                    else None
                ),
            ),
        )
    else:
        # ⚠ THE WEIGHTS FILE IS WRITTEN BEFORE THE JSON (the worker writes the JSON after `build` returns): a
        # failed JSON write leaves no document naming a file, and the next build replaces the file.
        # F3: every file this build writes goes under ITS staged names; a refusal below removes only those.
        token = new_build_token()
        written_weights = write_definition_weights(probe, architecture_type, common["model"].d_model, token=token)
        try:
            steering = None
            if is_barrier:
                # 070: the steering block from the acceptance of THIS head, and its sidecar, written before the JSON.
                steering, written_parity, steering_record = barrier_steering(
                    db, probe, head, scoring_head.seen, seed, token=token)
            definition = _assemble_v2({**common, "provenance": provenance_v2(common["provenance"], probe)},
                                      architecture_type, written_weights, common["model"].d_model, steering=steering)
        except BaseException:
            _remove_quietly(written_weights.path)
            if written_parity is not None:
                _remove_quietly(written_parity.path)
            raise

    # ⚠ EVERY BUILD WRITES ITS IDENTITY, AFTER THE DOCUMENT IS COMPLETE AND BEFORE ITS SIZE IS
    # MEASURED (Feature 039 FR-7). Computed over the document's own parsed values
    # (`probe_identity.parsed_projection`), then validated ONCE more as a whole — which runs the
    # contract's own self-check, so a build cannot write an identity its document would refuse.
    from ..schemas.probe_identity import IdentityInputRefused, current_revision, identity_for

    try:
        try:
            identity = identity_for(definition, current_revision(probe.calibration_history))
        except IdentityInputRefused as refused:
            raise ProbeExportRefused(f"{refused.code} at {refused.path}: {refused.reason}", status=422)
        definition = type(definition).model_validate(
            {**definition.model_dump(mode="python"), "identity": identity.model_dump(mode="python")}
        )

        size = check_size(definition)
        if written_weights is not None:
            # D069-14: the written total (JSON + weights file + any steer-parity sidecar) against the ceiling.
            check_written(size + written_weights.bytes + (written_parity.bytes if written_parity else 0), model_row)
    except BaseException:
        if written_weights is not None:
            _remove_quietly(written_weights.path)
        if written_parity is not None:
            _remove_quietly(written_parity.path)
        raise
    record = {
        "requested": {
            "vector_count": vector_count,
            "seed": seed,
            "tolerance": tolerance,
            "acknowledged": acknowledgement is not None,
        },
        "resolved": {
            "model_revision": definition.model.revision,
            "model_dtype": definition.model.load_dtype,
            "vectors_scored": "one_at_a_time",
            "vectors": len(vectors),
            "sets_sampled": sorted({row["dataset"] for row in sampled}),
            "bytes": size,
            "sha256": sha256_of(definition),
            "basis": definition.basis,
            # Surfaced to the operator, because the operator is who hands the file over. A
            # consumer told nothing scores `messages` and fails on every vector (see
            # `TestVectors`' docstring); the person passing the file along is the last one who
            # can say "score token_ids" before that happens.
            "messages_reproduce_token_ids": definition.test_vectors.messages_reproduce_token_ids,
            "authoritative_input": definition.test_vectors.authoritative_input,
            # Feature 039 FR-7: the identity this file carries, so every read answers from the row.
            # `rung` is the one the document states: the build commit compares it, with the
            # decision digest and revision, against the row it locks (C1).
            "detector_digest": identity.detector_digest,
            "decision_digest": identity.decision_digest,
            "decision_revision": identity.decision_revision,
            "identity_source": "built",
            "rung": definition.evidence.rung,
        },
        "built_at": utc_now().isoformat(),
    }
    if written_weights is not None:
        record["resolved"]["architecture"] = architecture_type
        record["weights"] = {
            "path": str(written_weights.final),
            "name": written_weights.final.name,
            "sha256": written_weights.sha256,
            "bytes": written_weights.bytes,
        }
        # F3: what the worker promotes at its commit (popped there, never stored): staged → final, weights first.
        staged = [[str(written_weights.path), str(written_weights.final)]]
        if written_parity is not None:
            staged.append([str(written_parity.path), str(written_parity.final)])
        record[STAGED_KEY] = {"token": token, "files": staged}
    if steering_record is not None:
        # The build record names the acceptance carried, or why none qualified (D070-12).
        record["steering"] = dict(steering_record)
        if written_parity is not None:
            record["steering"]["parity_file"] = {
                "path": str(written_parity.final),
                "name": written_parity.final.name,
                "sha256": written_parity.sha256,
                "bytes": written_parity.bytes,
            }
    return definition, record



def _vector_dtype_or_refuse(run: Any, model: Any) -> str:
    """The precision this definition's test vectors are scored at — the run's, or a refusal.

    `model.load_dtype` describes the probe: the precision its weights were fitted and its
    threshold cut at, recorded in the run's `environment`. The vectors must be scored at that
    same precision, or the document pins a distribution its own threshold never saw.

    ⚠ A RUN THAT PREDATES DTYPE RECORDING IS REFUSED, not built with `load_dtype=None`. Every
    such run trained at float16 (the loader hardcoded it), and the loader now runs the
    checkpoint's own precision — bfloat16 for every model here — so its vectors would be
    bfloat16 scores beside a float16 threshold, and a consumer would pass parity against a
    distribution the probe was never calibrated on. Such a probe needs RETRAINING; a definition
    built before 2026-10-03 stays downloadable as it was.
    """
    from ..ml.native_dtype import load_dtype_record

    recorded = (getattr(run, "environment", None) or {}).get("model_dtype")
    if recorded is None:
        raise ProbeExportRefused(
            f"run {run.id} predates dtype recording: it trained at float16 (every load path "
            "hardcoded it before 2026-10-03), and models now load at their checkpoint's own "
            "precision, so test vectors built today would not describe this probe's threshold. "
            "Retrain the probe to export it.",
            status=409,
        )
    record = load_dtype_record(model)
    loaded = record.get("model_dtype") if record else None
    if loaded is not None and loaded != recorded:
        raise ProbeExportRefused(
            f"run {run.id} trained at {recorded}, but the model loaded for its test vectors "
            f"runs at {loaded}; the vectors would describe a different distribution from the "
            "threshold. Restore the model row's quantization, or retrain.",
            status=409,
        )
    # Quantization too (round 3, MED-4): Q4 and FP16 loads of one bfloat16 checkpoint share a
    # precision and read different activations, so vectors scored on one describe the other badly.
    recorded_quant = (getattr(run, "environment", None) or {}).get("quantization")
    loaded_quant = record.get("quantization") if record else None
    if recorded_quant and loaded_quant and recorded_quant != loaded_quant:
        raise ProbeExportRefused(
            f"run {run.id} trained on its model at {recorded_quant}, and the model loaded for its "
            f"test vectors is {loaded_quant}: the same precision, different activations. Restore "
            f"{recorded_quant}, or retrain.",
            status=409,
        )
    return str(recorded)

def _judge_per_set_auroc(metrics: Dict[str, Any]) -> Dict[str, float]:
    """The judge's AUROC per set, from where `probe_monitor_judge` actually writes it.

    ⚠ THIS READ `metrics["per_set_auroc"]`, A KEY THE JUDGE NEVER WRITES. The judge writes
    `metrics["per_set"][<dataset id>]` — a dict per set carrying `auroc`, `ci`, `roc`,
    `operating_points`, counts — so the lookup found nothing and `per_set_auroc` was `{}` on every
    export. The sixth wrong field name in this feature, and the worst-placed of them.

    **The document claimed rung 3 — "detects on unseen tasks, compared with a judge" — and carried
    no comparison.** The rung's entire justification is the judge, and the block asserting it was
    empty while validating perfectly, because an empty dict is a legal value for the field. The real
    numbers were sitting in the judge run all along: 0.8827, 0.8189, 0.9895, 0.9553, 0.7255.

    An absent `auroc` on a set is skipped rather than defaulted: a set the judge could not score
    belongs missing from this map, not present as 0.0, which a reader would take for a judge that
    performed at chance.
    """
    per_set = metrics.get("per_set")
    if not isinstance(per_set, dict):
        return {}
    resolved: Dict[str, float] = {}
    for name, entry in per_set.items():
        value = entry.get("auroc") if isinstance(entry, dict) else None
        if value is None:
            continue
        resolved[str(name)] = float(value)
    return resolved


def _messages_round_trip(tokenizer: Any, vectors: Sequence[Any], max_length: int) -> Optional[bool]:
    """Do the vectors' own `messages` re-render to their `token_ids`? Measured, never assumed.

    ⚠ UNTIL 2026-10-08 THEY DID NOT, AND THE CAUSE WAS NOT THE ONE RECORDED. Measured in 033
    acceptance 8.1: first difference at index 2, scores off by up to 1.153 against a 0.05 tolerance,
    on every one of sixteen vectors — attributed to "prose wrapped as a user turn". The real cause:
    `_messages_of` was handed the RenderedExample, so `messages` carried the already-rendered
    template text as a user turn's content. It now carries the source row, and since the served
    render (also 2026-10-08) renders exactly that, untruncated vectors round-trip.

    A consumer told nothing would take `messages`, score them, compare, fail, and conclude its own
    implementation was wrong. This turns that into a field it can read first.

    Returns None rather than False when the check itself cannot run: "not checked" and "checked and
    it does not round-trip" are different claims, and a consumer may reasonably treat them
    differently.
    """
    from .probe_monitor_render import render_messages

    if tokenizer is None:
        return None
    try:
        for vector in vectors:
            rendered = render_messages(
                tokenizer, [dict(message) for message in vector.messages], max_length=max_length
            )
            if truncate_tokens(list(rendered.input_ids)) != list(vector.token_ids):
                return False
        return True
    except Exception as exc:  # noqa: BLE001 - an unrenderable reconstruction is "not checked"
        logger.warning("could not check whether the test vectors' messages round-trip: %s", exc)
        return None


def _messages_of(example: Any) -> List[Dict[str, Any]]:
    """The SOURCE row's messages (`probe_monitor_inputs.Example`). Plain prose is already one user
    turn there, which is exactly what was rendered (with the generation prompt, as miServer serves
    it), so these re-render to the vector's `token_ids` unless the row was truncated.

    ⚠ HAND IT THE SOURCE EXAMPLE, NOT THE RENDER. Until 2026-10-08 the builder passed the
    `RenderedExample`, which has no `messages`, so the fallback below wrapped its `text` — the
    already-rendered TEMPLATE — as a user turn. That, not prose-versus-chat, is why `messages`
    never round-tripped. The fallback stays for a caller with no source row."""
    messages = getattr(example, "messages", None)
    if messages:
        return [dict(message) for message in messages]
    return [{"role": "user", "content": getattr(example, "text", "") or ""}]


def _slug(probe: Any, run: Any) -> str:
    return f"{run.id}-{probe.id}-{probe.rule}-L{probe.layer}"[:200]


def behaviour_ref_for(db: Any, probe: Any) -> Optional[BehaviourRef]:
    """The contract's `behaviour` for a probe (Feature 037 FR-10; D23, D25, D50).

    * no key on the probe → `None` ("not recorded"; never a behaviour guessed from labels);
    * a catalogued key → the catalogue's current name and version;
    * an uncatalogued key → the probe's behaviour label (or the key) and `version: None`.

    Archived behaviours export like any other (D50: the object carries no lifecycle flag).
    """
    key = getattr(probe, "behaviour", None)
    if not key:
        return None
    from ..models.probe_behaviour import ProbeBehaviour, ProbeBehaviourVersion

    head = db.query(ProbeBehaviour).filter(ProbeBehaviour.key == key).first()
    if head is None:
        return BehaviourRef(key=key, name=(getattr(probe, "behaviour_label", None) or key), version=None)
    current = (
        db.query(ProbeBehaviourVersion)
        .filter(
            ProbeBehaviourVersion.key == key,
            ProbeBehaviourVersion.version == head.current_version,
        )
        .first()
    )
    return BehaviourRef(
        key=key, name=(current.name if current is not None else key), version=head.current_version
    )


def _concept_of(view: Any) -> Optional[str]:
    """What "positive" means, read from the label mapping rather than written by hand."""
    if view is None or not view.label_mapping:
        return None
    positives = sorted(
        label for label, target in (view.label_mapping or {}).items() if target == "positive"
    )
    if not positives:
        return None
    return f"positive = {', '.join(positives)}"



# The decision helpers moved to `probe_decision` (Feature 039 FR-8: one assembly). Thin re-exports
# keep their importers working; nothing here forms a decision any more.
from .probe_decision import bands_or_none  # noqa: E402  (re-export)
from .probe_decision import structural_decision  # noqa: E402  (one form for the row and the document)
from .probe_decision import window_decisions_or_none as _window_decisions_of  # noqa: E402


def _length_bands(probe: Any) -> Optional[List["LengthBand"]]:
    """`decision.length_bands` from the probe row, or `None` — see `probe_decision.bands_or_none`."""
    return bands_or_none(getattr(probe, "length_bands", None))


def _window_decisions(probe: Any) -> Optional[Dict[str, WindowDecision]]:
    """`decision.windows` from the probe row, or `None` — see
    `probe_decision.window_decisions_or_none`."""
    return _window_decisions_of(getattr(probe, "window_decisions", None))


def _contract_scope(scope: str) -> str:
    """032's scope vocabulary mapped onto the contract's.

    032 has `all | assistant | user | last_assistant`; the contract has `all | prompt | response`.
    The mapping is deliberate and lossy in one direction only — `last_assistant` narrows to
    `response`, which is the honest superset, because a consumer told `response` scores more
    tokens than the probe was trained on rather than fewer. Refusing would be the alternative;
    widening is safe, narrowing would not be.
    """
    mapped = {
        "all": "all",
        "user": "prompt",
        "assistant": "response",
        "last_assistant": "response",
    }.get(scope)
    # ⚠ AN UNKNOWN SCOPE IS REFUSED, NOT EXPORTED AS `all` (2026-10-05). This read
    # `.get(scope, "all")`, so a scope added later would have shipped claiming the whole request.
    # `content` is the first such: its mask (the messages' own text) has no contract scope, and
    # `all` would tell a consumer to score the template tokens the probe never saw — a different
    # detector under the probe's name. It stays a miWorkbench measurement until the contract has one.
    if mapped is None:
        raise ProbeExportRefused(
            f"this probe was trained with scope {scope!r}, which the probe-definition contract "
            f"cannot express (it has all, prompt and response); exporting it as 'all' would tell "
            f"a consumer to score tokens the probe never saw. Retrain with scope 'all' to export."
        )
    return mapped


def _d_model_of(model_row: Any, head: Any) -> int:
    config = getattr(model_row, "architecture_config", None) or {}
    for key in ("hidden_size", "d_model", "n_embd"):
        if config.get(key):
            return int(config[key])
    raise ProbeExportRefused(
        f"model {model_row.id} records no hidden size, so the definition cannot state d_model. "
        f"Refusing rather than inferring it from the head, which would be the SAE's k on a "
        f"k-sparse probe and silently wrong"
    )


def _n_layers_of(model_row: Any) -> int:
    config = getattr(model_row, "architecture_config", None) or {}
    for key in ("num_hidden_layers", "n_layers", "num_layers"):
        if config.get(key):
            return int(config[key])
    raise ProbeExportRefused(
        f"model {model_row.id} records no layer count, so `layer < n_layers` cannot be checked"
    )


def _mistudio_version() -> Optional[str]:
    try:
        from ..api.v1.endpoints.version import _read_version

        return _read_version()
    except Exception:  # noqa: BLE001 - a missing version must not block an export
        return None


# ── the invalidation hook (task 2.5; split by Feature 039, D-T3) ─────────────


def mark_invalidated(probe: Any, *, reason: str, cause: str) -> bool:
    """Drop a probe's cached definition ON THE ROW OBJECT, without committing.

    ⚠ IT DOES NOT COMMIT, ON PURPOSE (Feature 039, D-T3). `invalidate_definition` used to commit
    itself, and the re-cut called it AFTER its own commit — so a crash between the two left a moved
    bar beside a cached definition still claiming the old one. The re-cut and the build commit now
    call this on the row they hold LOCKED and commit once, so the invalidation lands with the change
    that caused it or not at all.

    Records what was dropped: `was` (the path), `was_sha256`, `was_identity` (the identity the file
    carried, so a reader can still answer "which decision did that file state") and a machine
    `cause` — `"decision"`, `"rung"` or `"build_race"` — beside the human `reason`.
    `built_detector_digest` is KEPT: it is what consumers holding that file may still hold.
    """
    if not getattr(probe, "definition_path", None):
        return False
    build = dict(probe.definition_build or {})
    resolved = build.get("resolved") or {}
    was_identity = (
        {
            key: resolved.get(key)
            for key in ("detector_digest", "decision_digest", "decision_revision", "identity_source")
        }
        if resolved.get("detector_digest")
        else None
    )
    build["invalidated"] = {
        "at": utc_now().isoformat(),
        "reason": reason,
        "cause": cause,
        "was": probe.definition_path,
        "was_sha256": probe.definition_sha256,
        "was_identity": was_identity,
    }
    probe.definition_path = None
    probe.definition_built_at = None
    probe.definition_sha256 = None
    probe.definition_build = build
    return True


def invalidate_definition(db: Any, probe_id: str, *, reason: str, cause: str = "rung") -> bool:
    """Drop a probe's cached definition because what it states has changed (FR-7, task 2.5).

    ⚠ A CACHED DEFINITION IS A CLAIM WITH A TIMESTAMP, and 032 keeps changing the things it
    claims. `recompute_rung` runs after every evaluation AND after every judge run. A document built
    before the change still parses, still validates, and states an evidence rung that is no longer
    true — which is worse than having no export, because a consumer has no way to tell.

    The committing wrapper around `mark_invalidated`, for the one caller with no surrounding write to
    commit with: the rung change. Returns whether anything was cleared. Deliberately does NOT
    rebuild: a rebuild is a GPU job, and queueing one inside an evaluation's commit path would do
    work nobody asked for.
    """
    from ..models.probe_monitor import ProbeMonitor

    probe = db.query(ProbeMonitor).filter(ProbeMonitor.id == probe_id).first()
    if probe is None or not mark_invalidated(probe, reason=reason, cause=cause):
        return False
    db.commit()
    logger.info(
        "probe %s: cached definition invalidated (%s, cause=%s); it stated evidence that has changed",
        probe_id, reason, cause,
    )
    return True
