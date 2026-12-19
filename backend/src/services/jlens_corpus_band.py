"""The fit-corpus character band of a target model (ENH-016 055 FR-1, D33; PD-055-4).

A J-lens fit samples documents by CHARACTER length (`FitRequest.min_chars` .. `max_chars`), and the band that suits one
tokenizer does not suit another: the same characters are more or fewer tokens. `measure_band` measures characters per
token for both tokenizers on the SAME texts (each first truncated to the reference band's upper bound, so the ratio is
read on texts of the size used) and scales the reference band by `ratio_target / ratio_reference`.

Revisions are REQUIRED: a band without both tokenizers' resolved commits cannot be reproduced, and is refused
(`jlens_corpus_band_revision_missing`) rather than stored.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .jlens_gate import JLensRefusal


@dataclass(frozen=True)
class BandMeasurement:
    reference_band: Tuple[int, int]
    target_band: Tuple[int, int]
    ratio_reference: float
    ratio_target: float
    n_texts: int


def chars_per_token(tokenizer: Any, texts: Sequence[str]) -> float:
    """Σ characters / Σ tokens over `texts`, special tokens excluded (they carry no characters)."""
    chars = sum(len(t) for t in texts)
    tokens = sum(len(tokenizer.encode(t, add_special_tokens=False)) for t in texts)
    if tokens <= 0:
        raise ValueError("the texts tokenise to nothing")
    return chars / tokens


def measure_band(ref_tok: Any, ref_band: Tuple[int, int], target_tok: Any, texts: Sequence[str]) -> BandMeasurement:
    low, high = int(ref_band[0]), int(ref_band[1])
    if not 0 < low <= high:
        raise ValueError(f"reference band {ref_band!r}: needs 0 < low <= high")
    clipped = [t[:high] for t in texts if t and t.strip()]
    if not clipped:
        raise ValueError("no non-empty texts to measure on")
    r_ref = chars_per_token(ref_tok, clipped)
    r_tgt = chars_per_token(target_tok, clipped)
    scale = r_tgt / r_ref
    return BandMeasurement((low, high), (int(round(low * scale)), int(round(high * scale))), r_ref, r_tgt,
                           len(clipped))


_SNAPSHOT = re.compile(r"snapshots/([0-9a-f]{40})")


def tokenizer_revision(model_record: Any, tokenizer: Any) -> Optional[str]:
    """The tokenizer's resolved Hugging Face commit: the loader's `_commit_hash`, else the snapshot directory's name.
    None when neither says (the row is then refused, never stored with a guessed revision)."""
    for holder in (tokenizer, getattr(tokenizer, "init_kwargs", None) or {}):
        value = holder.get("_commit_hash") if isinstance(holder, dict) else getattr(holder, "_commit_hash", None)
        if isinstance(value, str) and value.strip():
            return value
    path = str(getattr(tokenizer, "name_or_path", "") or "")
    match = _SNAPSHOT.search(path)
    if match:
        return match.group(1)
    try:
        from .analysis_service import resolve_snapshot_dir
        from .jlens_model_registry import locate_weights

        repo_id, resolved = locate_weights(model_record)
        snap = resolve_snapshot_dir(resolved, repo_id) if resolved is not None else None
        match = _SNAPSHOT.search(str(snap or ""))
        return match.group(1) if match else None
    except Exception:  # noqa: BLE001 - an unreadable cache means no revision, which refuses
        return None


def revision_missing(which: List[str]) -> JLensRefusal:
    return JLensRefusal(
        409, "jlens_corpus_band_revision_missing",
        f"The tokenizer revision of the {' and '.join(which)} model cannot be read, so the band could not be "
        "reproduced; nothing was stored. Re-download the model so its snapshot records its commit.",
        {"missing": which}, next=[])


def texts_digest(texts: Sequence[str]) -> str:
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def build_row(*, reference_model: str, reference_revision: Optional[str], target_model: str,
              target_revision: Optional[str], measurement: BandMeasurement, source: Dict[str, Any]) -> Dict[str, Any]:
    """The row's fields, or `jlens_corpus_band_revision_missing` when either revision is absent."""
    missing = [n for n, r in (("reference", reference_revision), ("target", target_revision))
               if not (isinstance(r, str) and r.strip())]
    if missing:
        raise revision_missing(missing)
    return {
        "reference_model": reference_model, "reference_revision": reference_revision,
        "reference_band": list(measurement.reference_band), "target_model": target_model,
        "target_revision": target_revision, "target_band": list(measurement.target_band), "source": source,
        "n_texts": measurement.n_texts, "ratio_reference": measurement.ratio_reference,
        "ratio_target": measurement.ratio_target,
    }
