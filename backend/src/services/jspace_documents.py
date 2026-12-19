"""Export and import for the J-space interchange kinds (027 task 4.1, BR-021/BR-022).

`schemas/jspace_contracts.py` declared four portable kinds on 2026-08-01 and nothing
produced or read one — a contract with no consumer, the estate's signature defect in its
document form. This module is the production consumer:

* **export** — `artifact_document` describes a committed lens directory (Track A: it
  DESCRIBES a mount and carries no weights); `watchlist_document` packages a validated
  watchlist WITH the recipe of the artifact its thresholds were measured under.
* **import** — `parse_document` reads any of the four kinds by its versioned `kind`
  identifier and REFUSES an unknown kind or version rather than reading `.../v2` as v1
  with missing fields (027 FTID pitfall 3). There is deliberately no ingestion API
  (pitfall 5): parsing validates and normalises; it stores nothing.

Every exporter refuses rather than fabricates. An artifact acquired from a repository
that shipped no recipe has no corpus or prompt count to state, and a document claiming
`corpus: "unspecified"` would be the fabricated-value-wearing-a-default failure this
estate keeps finding (memory: never-fabricate-model-dimensions).
"""

from __future__ import annotations

import json
from typing import Any, Dict, Optional, Type, Union

from pydantic import BaseModel

from ..schemas.jspace_contracts import (
    KIND_JLENS_ARTIFACT,
    KIND_JLENS_ARTIFACT_V2,
    KIND_READOUT_RECORD,
    KIND_WATCHLIST,
    KIND_WORKSPACE_ANNOTATION,
    JLensArtifactDocument,
    JLensArtifactDocumentV2,
    ReadoutRecordDocument,
    RecipeProvenance,
    RecipeProvenanceV2,
    WatchlistDocument,
    WorkspaceAnnotationDocument,
)

DOCUMENT_MODELS: Dict[str, Type[BaseModel]] = {
    KIND_JLENS_ARTIFACT: JLensArtifactDocument,
    KIND_WORKSPACE_ANNOTATION: WorkspaceAnnotationDocument,
    KIND_READOUT_RECORD: ReadoutRecordDocument,
    KIND_WATCHLIST: WatchlistDocument,
    # Review 2026-12-13: the v2 kind this build writes for an acquired lens is read back too (validate_jlens_document).
    KIND_JLENS_ARTIFACT_V2: JLensArtifactDocumentV2,
}

AnyDocument = Union[
    JLensArtifactDocument, JLensArtifactDocumentV2, WorkspaceAnnotationDocument, ReadoutRecordDocument,
    WatchlistDocument
]


class DocumentUnavailable(ValueError):
    """The source lacks a fact the document must state; refusing beats inventing it."""


class RecipeFieldMissing(DocumentUnavailable):
    """057 FR-057.25/.26: the lens config does not record `target_layer` or a position field. Refused with code
    `recipe_field_missing` (409) at publish, handoff and the document routes; never defaulted."""

    code = "recipe_field_missing"

    def __init__(self, field: str, detail: Optional[str] = None) -> None:
        self.field = field
        super().__init__(detail or (
            f"the lens config does not record {field}; a document stating one would be inventing it. "
            + ("Pass target_layer to publish or acquire to state it (recorded as stated_by_operator)."
               if field == "target_layer" else "Refit the lens so the fitter records it.")))

    def to_detail(self) -> Dict[str, Any]:
        return {"code": self.code, "field": self.field, "message": str(self)}

    def to_refusal(self) -> Any:
        """The handoff's form: a `JLensRefusal` (409) naming the field."""
        from .jlens_gate import JLensRefusal

        return JLensRefusal(409, self.code, str(self), {"field": self.field}, next=[])


#: 057 FR-057.25: the position fields a v1 recipe must state (the fitter writes all of them since ENH-016 B4).
POSITION_FIELDS = ("target_position_scope", "source_position_aggregation", "skip_first_positions",
                   "skip_last_position", "position_aggregation")
#: The combined convention the fitter's two fields imply (`core/math_names.py`'s name).
SUM_TPRIME_MEAN_T = "sum_tprime_mean_t"
TARGET_LAYER_SOURCE_KEY = "target_layer_source"
STATED_BY_OPERATOR = "stated_by_operator"


class UnknownDocumentKind(ValueError):
    """A `kind` this build does not implement — including a newer version of a known one."""


def read_config(config_path: Optional[Any]) -> Dict[str, str]:
    """The artifact's `config.yaml` as flat `key: value` strings (the format the fitter writes)."""
    if config_path is None:
        return {}
    try:
        text = config_path.read_text()
    except OSError:
        return {}
    return read_config_text(text)


def read_config_text(text: str) -> Dict[str, str]:
    """`read_config` over text already read."""
    out: Dict[str, str] = {}
    for raw in text.splitlines():
        if ":" not in raw or raw.startswith((" ", "\t", "#")):
            continue
        key, _, value = raw.partition(":")
        out[key.strip()] = value.strip()
    return out


def _bool(value: str) -> Optional[bool]:
    v = str(value).strip().lower()
    return True if v == "true" else False if v == "false" else None


def target_layer_of(config: Dict[str, str]) -> str:
    """The recorded target block, or `RecipeFieldMissing("target_layer")`: never a default (FR-057.26)."""
    value = config.get("target_layer")
    if not value:
        raise RecipeFieldMissing("target_layer")
    return value


def position_fields(config: Dict[str, str], *, required: bool = True) -> Dict[str, Any]:
    """The five position fields as the fitter recorded them (FR-057.25). `position_aggregation` is derived when the
    config predates its own line: `sum_tprime_mean_t` for scope `all_subsequent` with source aggregation
    `mean_over_valid_positions`. Missing → `RecipeFieldMissing(field)` when `required`, else None."""
    out: Dict[str, Any] = {}
    for name in ("target_position_scope", "source_position_aggregation"):
        out[name] = config.get(name) or None
    try:
        out["skip_first_positions"] = int(config["skip_first_positions"]) if config.get("skip_first_positions") \
            not in (None, "", "None") else None
    except ValueError:
        out["skip_first_positions"] = None
    out["skip_last_position"] = _bool(config["skip_last_position"]) if config.get("skip_last_position") else None
    agg = config.get("position_aggregation") or None
    if agg is None and out["target_position_scope"] == "all_subsequent" \
            and out["source_position_aggregation"] == "mean_over_valid_positions":
        agg = SUM_TPRIME_MEAN_T
    out["position_aggregation"] = agg
    if required:
        for name in POSITION_FIELDS:
            if out[name] is None:
                raise RecipeFieldMissing(name)
    return out


def state_target_layer(config_path: Any, target_layer: str) -> bool:
    """The operator path of FR-057.26: write `target_layer` and `target_layer_source: stated_by_operator` into a
    config that does not record a target. A config that already records the same target is left alone (False); one
    that records ANOTHER is refused: the operator cannot overwrite what the fitter or the tensors recorded."""
    if target_layer not in ("final", "penultimate"):
        raise DocumentUnavailable(f"target_layer must be 'final' or 'penultimate', got {target_layer!r}")
    config = read_config(config_path)
    recorded = config.get("target_layer")
    if recorded:
        if recorded != target_layer:
            raise DocumentUnavailable(f"the lens config records target_layer {recorded!r}; the stated "
                                      f"{target_layer!r} disagrees and is refused")
        return False
    text = config_path.read_text()
    if text and not text.endswith("\n"):
        text += "\n"
    config_path.write_text(text + f"# 057 FR-057.26: stated by the operator, not recorded by the fit\n"
                                  f"target_layer: {target_layer}\n{TARGET_LAYER_SOURCE_KEY}: {STATED_BY_OPERATOR}\n")
    return True


def recipe_from_config(config: Dict[str, str]) -> RecipeProvenance:
    """The recipe an artifact was BUILT with, as its own config records it. `target_layer` and the five position
    fields are required (FR-057.25/.26): a config without one refuses `RecipeFieldMissing`, never a default."""
    required = ("model", "corpus", "n_prompts", "seq_len")
    missing = [k for k in required if not config.get(k)]
    if missing or config.get("corpus") == "unspecified":
        raise DocumentUnavailable(
            "the artifact's recipe does not record "
            + ", ".join(missing or ["its corpus (recorded as 'unspecified')"])
            + "; a document stating them would be inventing provenance"
        )
    try:
        seq_len = max(1, int(round(float(config["seq_len"]))))
        n_prompts = int(config["n_prompts"])
    except ValueError as exc:
        raise DocumentUnavailable(f"unreadable recipe value: {exc}") from exc
    applied = config.get("attention_gradients_applied_to_layers")
    per_layer = []
    if applied and applied.startswith("["):
        try:
            per_layer = [{"layer": int(l), "attention_gradients": config.get(
                "attention_gradients_requested", "full")} for l in json.loads(applied)]
        except (ValueError, TypeError):
            per_layer = []
    library_versions: Dict[str, str] = {}
    raw_versions = config.get("library_versions")
    if raw_versions:
        try:
            parsed = json.loads(raw_versions)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            library_versions = {str(k): str(v) for k, v in parsed.items()}
    target_layer = target_layer_of(config)
    positions = position_fields(config)
    return RecipeProvenance(
        model_id=config["model"],
        target_layer=target_layer,
        target_layer_source=config.get(TARGET_LAYER_SOURCE_KEY) or None,
        **positions,
        attention_gradients=config.get("attention_gradients_requested", "full"),
        aggregation=config.get("aggregation", "mean"),
        corpus=config["corpus"],
        n_prompts=n_prompts,
        seq_len=seq_len,
        dtype=config.get("dtype", "fp16"),
        # Absent on artifacts fitted before 2026-10-17: {} = not recorded, never guessed.
        library_versions=library_versions,
        per_layer_applicability=per_layer,
    )


#: The recipe facts v1 requires that a source may not state (Part C gap 4).
UNRECORDABLE = ("corpus", "n_prompts", "seq_len")
#: Keys a publisher's own config may state each fact under (read verbatim from the acquisition record).
UPSTREAM_KEYS = {
    "corpus": ("corpus", "dataset", "corpus_name", "dataset_name"),
    "n_prompts": ("n_prompts", "num_prompts", "n_samples", "num_samples"),
    "seq_len": ("seq_len", "max_seq_len", "seq_length", "context_length", "max_length"),
}


def _upstream_fact(upstream: Any, name: str) -> Optional[str]:
    """What the publisher's config states for one fact, searched one level deep; None when it states nothing."""
    if not isinstance(upstream, dict):
        return None
    scopes = [upstream] + [v for v in upstream.values() if isinstance(v, dict)]
    for scope in scopes:
        for key in UPSTREAM_KEYS[name]:
            value = scope.get(key)
            if value not in (None, "", "unspecified"):
                return str(value)
    return None


def recipe_v2_from_config(config: Dict[str, str], upstream: Any = None) -> RecipeProvenanceV2:
    """The recipe as the artifact's config and (for an acquired lens) its publisher's config state it; every fact
    neither states is null and named in `unrecorded`. The model id is never unknown: it is refused as in v1."""
    if not config.get("model"):
        raise DocumentUnavailable("the artifact's recipe does not record its model; it is never defaulted")
    target_layer = config.get("target_layer") or None
    positions = position_fields(config, required=False)
    stated: Dict[str, Optional[str]] = {}
    for name in UNRECORDABLE:
        value = config.get(name)
        if value in (None, "", "unspecified"):
            value = _upstream_fact(upstream, name)
        stated[name] = value
    def _int(name: str, minimum: int) -> Optional[int]:
        try:
            value = int(round(float(stated[name]))) if stated[name] is not None else None
        except ValueError:
            return None
        return value if value is not None and value >= minimum else None
    n_prompts, seq_len = _int("n_prompts", 0), _int("seq_len", 1)
    values = {"corpus": stated["corpus"], "n_prompts": n_prompts, "seq_len": seq_len}
    v1 = None
    try:
        v1 = recipe_from_config({**config, **{k: str(v) for k, v in values.items() if v is not None}})
    except DocumentUnavailable:
        v1 = None
    base = v1.model_dump() if v1 is not None else {
        "model_id": config["model"], "target_layer": target_layer,
        "target_layer_source": config.get(TARGET_LAYER_SOURCE_KEY) or None,
        "attention_gradients": config.get("attention_gradients_requested", "full"),
        "aggregation": config.get("aggregation", "mean"), "dtype": config.get("dtype", "fp16")}
    base.update(values)
    base.update(positions)
    unrecorded = [k for k in UNRECORDABLE if values[k] is None] + [k for k in POSITION_FIELDS if positions[k] is None] \
        + (["target_layer"] if target_layer is None else [])
    return RecipeProvenanceV2(**base, unrecorded=unrecorded)


def artifact_document(service: Any, ref: Any,
                      allow_unrecorded: bool = False) -> Union[JLensArtifactDocument, JLensArtifactDocumentV2]:
    """Track A: describe a COMMITTED artifact directory. Carries no weights.

    v1 when the artifact's own config records every recipe fact. Otherwise, with `allow_unrecorded` (an ACQUIRED lens
    whose publisher recorded no corpus or sequence length), v2 (`docs/schemas/jlens-artifact-v2.json`): what the source states, each unknown fact null and named in
    `recipe.unrecorded`, and the acquisition's source (Part C gap 4: this was a 409). Dimensions are never unknown:
    a config without them is still refused."""
    from .jlens_acquire_service import read_acquisition_record

    config = read_config(ref.config_path)
    try:
        recipe: Any = recipe_from_config(config)
        acquired = None
    except DocumentUnavailable:
        if not allow_unrecorded:
            raise
        acquired = read_acquisition_record(ref.directory)
        recipe = recipe_v2_from_config(config, (acquired or {}).get("upstream_config"))
    try:
        d_model, n_layers, n_vocab = (int(config[k]) for k in ("d_model", "n_layers", "n_vocab"))
    except (KeyError, ValueError) as exc:
        raise DocumentUnavailable(
            f"the artifact's config does not record its dimensions ({exc}); "
            "they are never defaulted"
        ) from exc
    # The verdict recorded for THIS EXACT FILE (`stored_report` returns None when the
    # lens changed since). Only what RAN: absent means NOT RUN — the suite's own
    # fail-closed rule — so a class missing from the stored report is missing here
    # too, and a DEFERRED or NOT_RUN status is carried as itself, never as "pass".
    report = service.stored_report(ref) or {}
    validation: Dict[str, str] = {
        str(r["check"]): str(r["status"])
        for r in report.get("results") or []
        if isinstance(r, dict) and r.get("check") and r.get("status")
    }
    if isinstance(recipe, RecipeProvenanceV2):
        source = (acquired or {}).get("source")
        return JLensArtifactDocumentV2(
            slug=ref.slug, d_model=d_model, n_layers=n_layers, n_vocab=n_vocab,
            layers=service.fitted_layers(ref), size_bytes=ref.size_bytes, recipe=recipe, validation=validation,
            acquired_from={k: source.get(k) for k in ("repo", "path", "revision")} if isinstance(source, dict) else None,
        )
    return JLensArtifactDocument(
        slug=ref.slug,
        d_model=d_model,
        n_layers=n_layers,
        n_vocab=n_vocab,
        layers=service.fitted_layers(ref),
        size_bytes=ref.size_bytes,
        recipe=recipe,
        validation=validation,
    )


def watchlist_document(watchlist: Any, recipe: RecipeProvenance) -> WatchlistDocument:
    """A watchlist WITH the recipe its thresholds were measured under (BR-025)."""
    return WatchlistDocument(
        name=watchlist.name,
        recipe=recipe,
        scoring_definition=watchlist.scoring_definition,
        concepts=[
            {"token": c.token, "threshold": float(c.threshold)} for c in watchlist.concepts
        ],
    )


def parse_document(payload: Dict[str, Any]) -> AnyDocument:
    """Read one interchange document by its `kind`. Unknown kinds and versions RAISE."""
    if not isinstance(payload, dict):
        raise UnknownDocumentKind("a document is a JSON object")
    kind = payload.get("kind")
    model = DOCUMENT_MODELS.get(kind) if isinstance(kind, str) else None
    if model is None:
        raise UnknownDocumentKind(
            f"unknown kind {kind!r}. This build reads exactly: {sorted(DOCUMENT_MODELS)}. "
            "A newer version is refused, not read as an older one with fields missing."
        )
    return model.model_validate(payload)  # type: ignore[return-value]


def dump_document(document: BaseModel) -> Dict[str, Any]:
    """The wire form. `mode="json"`, no aliases exist to apply (027 FTID pitfall 2)."""
    return document.model_dump(mode="json")
