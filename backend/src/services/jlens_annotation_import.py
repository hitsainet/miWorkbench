"""Judge-labelled annotation, imported one way (054 FR-5; PD-054-10 to PD-054-12; R5).

* `import_labels` attaches miDataworks judge verdicts BESIDE each annotation in `jlens_annotation_verdicts`, matched on
  the annotation table's unique key (`sae_id`, `feature_index`, `surface`, `lens_type`; I54-D3). It NEVER writes a
  feature's label: a judge verdict never overwrites a human label and no unlabelled feature is silently labelled.
  Warnings (e.g. `judge_is_labeler`) are imported and shown, never refused (D34).
* `annotation_row_answer` is the exact per-row key set `GET /jlens/annotations` serves (R5); every key is present on
  every row (a value may be null with its reason), so a reader tells an older miWorkbench (key absent) from an
  unbound row (key present, null). miDataworks 026 reads `model_id`, `lens_ref`, `lexical_disagreement`,
  `existing_label`, `existing_labeler` and `gate`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .jlens_row_sources import SourceRefused

#: The exact key set of one served annotation row (R5). `test_jlens_annotation_persistence.py` asserts it.
ROW_KEYS = (
    "feature_index", "surface", "lens_type", "layer", "lens_kurtosis", "workspace_class", "top_tokens",
    "compared_label", "disagreement_score", "lexical_disagreement", "has_disagreement", "evidence_rung", "updated_at",
    "model_id", "model_id_reason", "miworkbench_model_id", "lens_ref", "lens_ref_reason", "existing_label",
    "existing_labeler", "gate", "verdicts",
)


def lens_ref_for(row: Any, publication: Optional[Dict[str, Any]]) -> tuple:
    """(lens_ref, reason). `shipped_lens_sha256` only from a publication whose LOCAL digest equals the row's."""
    if row.lens_type == "LOGIT_LENS":
        return None, "logit_lens"
    if not getattr(row, "lens_sha256", None) or not getattr(row, "lens_slug", None):
        return None, "not_recorded"
    shipped = None
    if publication and publication.get("local_lens_sha256") == row.lens_sha256:
        shipped = publication.get("shipped_lens_sha256")
    return {"slug": row.lens_slug, "lens_sha256": row.lens_sha256, "shipped_lens_sha256": shipped}, None


def existing_labeler(feature: Any) -> Any:
    if feature is None:
        return "not reported"
    source = getattr(feature, "label_source", None)
    model = getattr(feature, "label_model", None)
    if source is None and model is None:
        return "not reported"
    return {"label_source": getattr(source, "value", source), "label_model": model}


def verdict_answer(v: Any) -> Dict[str, Any]:
    return {
        "dataset_version": v.dataset_version, "run_id": v.run_id, "rubric": v.rubric, "judges": v.judges,
        "verdict": v.verdict, "reviewed_label": v.reviewed_label, "lexical_disagreement": v.lexical_disagreement,
        "warnings": v.warnings, "imported_at": v.imported_at.isoformat() if v.imported_at else None,
    }


def annotation_row_answer(row: Any, feature: Any, model: Any, sae: Any, publication: Optional[Dict[str, Any]],
                          gate: Dict[str, Any], verdicts: Sequence[Any] = ()) -> Dict[str, Any]:
    lens_ref, lens_reason = lens_ref_for(row, publication)
    if model is not None:
        model_id, model_reason, internal = getattr(model, "repo_id", None), None, model.id
        if not model_id:
            model_reason = "model_has_no_repo_id"
    else:
        model_id, internal = None, None
        model_reason = "sae_has_no_model"
    answer = {
        "feature_index": row.feature_index,
        "surface": row.surface,
        "lens_type": row.lens_type,
        "layer": row.layer,
        "lens_kurtosis": row.lens_kurtosis,
        "workspace_class": row.workspace_class,
        "top_tokens": row.top_tokens,
        "compared_label": row.compared_label,
        "disagreement_score": row.disagreement_score,
        # PD-054-12: the name MIDATAWORKS-JSPACE-001 BR-014 reads; equal to `disagreement_score`, which stays.
        "lexical_disagreement": row.disagreement_score,
        "has_disagreement": row.has_disagreement,
        "evidence_rung": row.evidence_rung,
        "updated_at": row.updated_at.isoformat() if row.updated_at else None,
        "model_id": model_id,
        "model_id_reason": model_reason,
        "miworkbench_model_id": internal,
        "lens_ref": lens_ref,
        "lens_ref_reason": lens_reason,
        "existing_label": getattr(feature, "name", None) if feature is not None else None,
        "existing_labeler": existing_labeler(feature),
        "gate": gate if lens_ref is not None else {"applies": False, "reason": "no_lens"},
        "verdicts": [verdict_answer(v) for v in verdicts],
    }
    return answer


@dataclass
class ImportReport:
    dataset_version: str
    attached: int = 0
    unmatched: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[Dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {"dataset_version": self.dataset_version, "attached": self.attached,
                "unmatched": self.unmatched[:50], "unmatched_count": len(self.unmatched),
                "warnings": self.warnings, "labels_written": 0}


def import_labels(session: Any, manifest: Dict[str, Any], rows: Sequence[Dict[str, Any]]) -> ImportReport:
    """Attach each row's verdict beside its annotation. Never touches `features.name`."""
    from ..core.clock import utc_now
    from ..models.jlens_feature_annotation import JLensFeatureAnnotation as A
    from ..models.jlens_records import JLensAnnotationVerdict as V

    version = manifest.get("dataset_version") or manifest.get("version_id")
    if not version:
        raise SourceRefused("jlens_pair_columns_missing", "the manifest names no dataset_version",
                            missing=["dataset_version"])
    set_warnings = list(manifest.get("warnings") or [])
    report = ImportReport(dataset_version=str(version), warnings=set_warnings)
    for r in rows:
        if "sae_id" not in r or "feature_index" not in r:
            raise SourceRefused("jlens_pair_columns_missing", "each label row needs sae_id and feature_index",
                                missing=["sae_id", "feature_index"])
        key = dict(sae_id=str(r["sae_id"]), feature_index=int(r["feature_index"]),
                   surface=str(r.get("surface") or "decoder"), lens_type=str(r.get("lens_type") or "LOGIT_LENS"))
        annotation = session.query(A).filter_by(**key).first()
        if annotation is None:
            report.unmatched.append(key)
            continue
        fields = dict(
            run_id=r.get("run_id") or manifest.get("run_id"),
            rubric=r.get("rubric") or manifest.get("rubric"),
            judges=list(r.get("judges") or manifest.get("judges") or []),
            verdict=r.get("verdict"),
            reviewed_label=(r.get("reviewed_label") or None) and str(r["reviewed_label"])[:500],
            lexical_disagreement=r.get("lexical_disagreement"),
            warnings=set_warnings + list(r.get("warnings") or []),
            imported_at=utc_now(),
        )
        existing = session.query(V).filter_by(dataset_version=report.dataset_version, **key).first()
        if existing is None:
            session.add(V(dataset_version=report.dataset_version, **key, **fields))
        else:
            for name, value in fields.items():
                setattr(existing, name, value)
        report.attached += 1
    return report
