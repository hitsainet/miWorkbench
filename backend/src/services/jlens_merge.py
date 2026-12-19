"""Layer-group fit parts and their merge into one artifact (ENH-016 053; operator decision 2026-12-10).

WHY. A single full-layer fit of Llama-3.1-8B peaks about 33 GB, more than a 24 GB card holds, so the full-layer lens is
fitted as several disjoint layer groups (`fit_jlens_artifact` with `layers` and `part_label`) and combined here, on
the CPU. Each layer's Jacobian depends only on the model, the recipe and the corpus, never on the other layers fitted
beside it, so concatenating the layer dictionaries of parts that agree on all of those is the full-layer lens.

WHAT IS REFUSED. Parts that disagree on anything that decides a layer's matrix: the weights identity, `d_model`, the
target layer, the frozen-Q/K and frozen-norm flags, the fitter's library versions (without the build key, which
changes on every deploy) and its source digest `fitter_code` when the parts carry one, the corpus, the convergence
threshold, the dtype, the storage dtype; or that overlap in layers. The refusal names the field and each part's value
(`MergeMismatch`), so the operator sees which group to refit.

WHERE IT GOES. The merged artifact is written to the model's STAGING directory, never to the served one. Publishing it
is the existing `revalidate_jlens_artifact` (the SEMANTIC check needs a loaded model; this module runs none), which
commits through the coverage and quality rules every fit meets. The merged lens has fresh bytes, so a fresh SHA-256,
and no gate: the parts' gates never carry over, and the merged lens's own gate must be recorded.
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from ..utils.path_containment import child_of
from .jlens_artifact_service import (
    PARTS_SUFFIX,
    ArtifactConflict,
    ArtifactRef,
    JLensArtifactService,
    slug_for,
    with_variant,
    write_artifact_files,
)
from .jlens_validation import CheckClass, CheckStatus, ValidationReport

#: A part's label: one lowercase path segment (it names a directory).
PART_LABEL_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")

#: The scratch directory a merge is built and validated in, inside the parts directory (never discovered: the parts
#: directory is skipped, and `list_parts` skips dot-names). Moved into staging only once the CPU checks pass, so a
#: failed merge never clobbers a staged fit.
_MERGE_SCRATCH = ".merge-scratch"

#: The `config.yaml` fields every part must agree on, in the order they are compared. (field, what it is.)
MERGE_FIELDS: Tuple[Tuple[str, str], ...] = (
    ("model", "the model the lens was fitted for"),
    ("weights_identity", "the weights the lens was fitted on"),
    ("d_model", "the residual width"),
    ("target_layer", "the block the Jacobian runs to"),
    # 057 FR-057.25 (M12a residue): the two position conventions. Parts that sum over different target positions or
    # average over different source positions computed different quantities.
    ("target_position_scope", "the target positions the effect is summed over"),
    ("source_position_aggregation", "how the source positions are averaged"),
    ("attention_gradients_requested", "freeze_qk (frozen_qk or full)"),
    ("norm_statistics", "freeze_norms (frozen or differentiated)"),
    ("library_versions", "the fitter's library versions"),
    ("corpus", "the fitting corpus"),
    ("convergence_delta", "the convergence threshold"),
    ("dtype", "the dtype the model loaded at"),
    # ENH-016 B4: the reference recipe's positions, token cap and stop rule change the arithmetic, so parts must
    # agree on them. A part fitted before B4 records none (all positions, no token cap, split-half stop) and so
    # differs from one fitted after: refused, by name, rather than averaged as one recipe.
    ("skip_first_positions", "the leading positions excluded from source and target"),
    ("max_seq_len", "the token cap each prompt was truncated to"),
    ("stop_rule", "the stop rule (running_mean or fixed_count)"),
    ("stop_window", "the running-mean window"),
    ("convergence_criterion", "which test `converged` refers to"),
)

#: Fields whose absence refuses the merge: without them nothing proves the parts are the same recipe.
_REQUIRED = ("model", "weights_identity", "d_model", "target_layer", "attention_gradients_requested",
             "norm_statistics", "library_versions", "corpus")

#: Nested per-layer blocks of `config.yaml` that are UNIONED across parts (one `  <layer>: <value>` line each).
_PER_LAYER_BLOCKS = ("layer_scales", "source_position_spread_mean", "source_position_spread_max")


class MergeRefused(ValueError):
    """The merge cannot run: too few parts, a part missing or unreadable, or a required field unrecorded."""

    code = "jlens_merge_refused"

    def __init__(self, message: str, *, field: Optional[str] = None) -> None:
        super().__init__(message)
        self.field = field


class MergeMismatch(MergeRefused):
    """Two parts disagree on `field` (or overlap in layers, `field == "layers"`); `values` is each part's value."""

    code = "jlens_merge_mismatch"

    def __init__(self, field: str, values: Dict[str, Any], why: str) -> None:
        super().__init__(
            f"the parts disagree on {field} ({why}): "
            + "; ".join(f"{label}={value!r}" for label, value in values.items())
            + ". Refit the disagreeing group with the same recipe, or leave it out.",
            field=field,
        )
        self.values = values


class MergeInvalid(MergeRefused):
    """The merged artifact failed a CPU validation class; `report` says which. Nothing was staged."""

    code = "jlens_merge_invalid"

    def __init__(self, report: ValidationReport) -> None:
        super().__init__(f"the merged artifact failed validation: {report.summary()}. Nothing was staged.")
        self.report = report


@dataclass
class PartSummary:
    """One part as the listing and a merge's provenance describe it."""

    label: str
    layers: List[int]
    lens_sha256: str
    corpus: Optional[str]
    n_prompts: Optional[int]
    converged: Optional[bool]
    lens_written_at: str
    #: ENH-016 B4 Part B: whether a saved fit state lets this part be fitted further, and its summary.
    resumable: bool = False
    prompts_total: Optional[int] = None
    last_delta: Optional[float] = None
    #: Which per-prompt statistic `last_delta` is (None: a state saved before 2026-12-16, max over layers), and the
    #: prompt count at which a continued legacy part switched to the corrected one.
    delta_statistic: Optional[str] = None
    delta_statistic_since_prompt: Optional[int] = None
    state_bytes: Optional[int] = None
    #: How its corpus was drawn (`records` / `chunks`); a continuation must draw the same way.
    corpus_construction: Optional[str] = None
    #: 2026-12-15: the fitter digests that produced the part's prompts, oldest first, when a continuation was admitted
    #: across a fitter change (`acknowledge_fitter_change`); `spans_fitter_versions` says so in one flag.
    fitter_code_chain: Optional[List[Dict[str, Any]]] = None
    spans_fitter_versions: bool = False
    #: 2026-12-15: the published lens whose fit kept this part's state (a `pub-` part), else None.
    published_lens_id: Optional[str] = None

    @property
    def last_delta_kind(self) -> Optional[str]:
        """2026-12-17: `corrected` when `last_delta` is the mean-over-source-layers statistic; `legacy_max_over_layers`
        when the part's state predates 2026-12-16 and was never continued (no corrected figure exists for it: never
        read it as one); None when the part has no delta."""
        if self.last_delta is None:
            return None
        return "corrected" if self.delta_statistic else "legacy_max_over_layers"

    def to_dict(self) -> Dict[str, Any]:
        return {"label": self.label, "layers": self.layers, "lens_sha256": self.lens_sha256, "corpus": self.corpus,
                "n_prompts": self.n_prompts, "converged": self.converged, "lens_written_at": self.lens_written_at,
                "resumable": self.resumable, "prompts_total": self.prompts_total, "last_delta": self.last_delta,
                "delta_statistic": self.delta_statistic,
                "delta_statistic_since_prompt": self.delta_statistic_since_prompt,
                "last_delta_kind": self.last_delta_kind,
                "state_bytes": self.state_bytes, "corpus_construction": self.corpus_construction,
                "fitter_code_chain": self.fitter_code_chain, "spans_fitter_versions": self.spans_fitter_versions,
                "published_lens_id": self.published_lens_id}


@dataclass
class MergeOutcome:
    ref: ArtifactRef
    report: ValidationReport
    layers: List[int]
    lens_sha256: str
    parts: List[PartSummary] = field(default_factory=list)


# ── config.yaml as blocks ──────────────────────────────────────────────────────────────────────────────────────────


def _blocks(text: str) -> List[Tuple[str, str, List[str]]]:
    """`config.yaml` as ordered (key, inline value, child lines). The fitter writes flat keys plus a few indented
    blocks (`layer_scales:`, `per_layer_applicability:`); a child line belongs to the key above it."""
    out: List[Tuple[str, str, List[str]]] = []
    for raw in text.splitlines():
        if not raw.strip():
            continue
        if raw.startswith((" ", "\t")) and out:
            out[-1][2].append(raw)
            continue
        if raw.startswith("#") or ":" not in raw:
            continue
        key, _, value = raw.partition(":")
        out.append((key.strip(), value.strip(), []))
    return out


def _flat(blocks: Sequence[Tuple[str, str, List[str]]]) -> Dict[str, str]:
    return {k: v for k, v, _ in blocks}


def _per_layer(children: Sequence[str]) -> Dict[int, str]:
    out: Dict[int, str] = {}
    for line in children:
        key, _, value = line.strip().partition(":")
        try:
            out[int(key)] = value.strip()
        except ValueError:
            continue
    return out


def _int_list(value: Optional[str]) -> List[int]:
    try:
        parsed = json.loads(value or "[]")
    except ValueError:
        return []
    return sorted(int(v) for v in parsed) if isinstance(parsed, list) else []


def _comparable(key: str, value: Optional[str]) -> Any:
    """A field's value in the form two parts are compared in: JSON fields parsed (key order must not matter)."""
    if value is None:
        return None
    if key in ("weights_identity", "library_versions"):
        try:
            parsed = json.loads(value)
        except ValueError:
            return value
        if key == "library_versions" and isinstance(parsed, dict):
            # Debt 2026-12-15: the BUILD key changes on every deploy, so comparing it refused every pair of parts
            # fitted across a push. The rule is resume's (`jlens_fit_state.check_provenance`): the build key is not
            # compared; the fitter's source digest (`fitter_code`) is, below.
            from .jlens_fit_state import BUILD_KEY

            parsed.pop(BUILD_KEY, None)
        return parsed
    return value


def _fitter_code(directory: Path, config: Dict[str, str]) -> Optional[str]:
    """A part's `fitter_code` digest: its `config.yaml` line, else its saved fit state's provenance; None for a part
    fitted before the digest existed."""
    if config.get("fitter_code"):
        return config["fitter_code"]
    from .jlens_fit_state import STATE_FILE, read_summary

    info = read_summary(Path(directory) / STATE_FILE) or {}
    return (info.get("provenance") or {}).get("fitter_code")


def _fitter_identity(config: Dict[str, str]) -> Optional[str]:
    """What two parts must share: the CHAIN of digests (with the prompts each covered) for a part continued across a
    fitter change, else the single digest. A chain is compared with a chain, never with its own last digest."""
    raw = config.get("fitter_code_chain")
    if raw:
        try:
            return json.dumps(json.loads(raw), sort_keys=True)
        except ValueError:
            return raw
    return config.get("fitter_code") or None


def _check_fitter_code(labelled) -> None:
    """Parts that BOTH carry a fitter digest must carry the same one, or the same chain of them (a part from before
    the digest is admitted on its libraries alone, as a continuation is)."""
    carried = {label: _fitter_identity(config) for label, config, _ in labelled if _fitter_identity(config)}
    if len(set(carried.values())) > 1:
        field = "fitter_code_chain" if any(config.get("fitter_code_chain") for _, config, _ in labelled) \
            else "fitter_code"
        raise MergeMismatch(field, carried, "the digest of the fitter's own source")


# ── parts on disk ──────────────────────────────────────────────────────────────────────────────────────────────────


#: The label prefix of the part a PUBLISHING fit keeps its state under (derived, never typed by the operator).
PUBLISHED_STATE_PREFIX = "pub-"


def published_state_label(lens_id: str) -> str:
    """`pub-<lens id>` as a part label: lowercased, `@` (the variant separator) as `.`, anything else outside
    [a-z0-9._-] as `-`, cut to the label's 64 characters. One per lens slot: a later publish into the slot replaces it."""
    body = re.sub(r"[^a-z0-9._-]", "-", lens_id.lower().replace("@", "."))
    return _check_label((PUBLISHED_STATE_PREFIX + body)[:64])


def parts_dir(service: JLensArtifactService, repo_id: str) -> Path:
    return child_of(service.root, f"{slug_for(repo_id)}{PARTS_SUFFIX}")


def _check_label(label: str) -> str:
    if not isinstance(label, str) or not PART_LABEL_RE.match(label):
        raise MergeRefused(f"{label!r} is not a part label: 1-64 of a-z, 0-9, '.', '_', '-', starting with a letter "
                           "or digit", field="label")
    return label


def part_ref(service: JLensArtifactService, repo_id: str, label: str) -> Optional[ArtifactRef]:
    directory = child_of(parts_dir(service, repo_id), _check_label(label))
    if not directory.is_dir():
        return None
    ref = service._ref_for(directory)  # noqa: SLF001 - same package concern
    if ref is not None:
        ref.slug = label
    return ref


def _summary(service: JLensArtifactService, ref: ArtifactRef) -> PartSummary:
    config = _flat(_blocks(ref.config_path.read_text())) if ref.config_path else {}
    n = config.get("n_prompts")
    converged = config.get("converged")
    written = datetime.fromtimestamp(ref.lens_path.stat().st_mtime, tz=timezone.utc)
    return PartSummary(
        label=ref.slug,
        layers=_int_list(config.get("fitted_layers")),
        lens_sha256=service._lens_digest(ref.lens_path),  # noqa: SLF001
        corpus=config.get("corpus"),
        n_prompts=int(n) if n and n.isdigit() else None,
        converged=None if converged is None else converged == "true",
        lens_written_at=written.isoformat().replace("+00:00", "Z"),
        **_state_fields(ref.directory),
    )


def _state_fields(directory: Path) -> Dict[str, Any]:
    """The part's saved fit state, read from its small sidecar (never the tensors)."""
    from .jlens_fit_state import STATE_FILE, read_summary

    info = read_summary(Path(directory) / STATE_FILE)
    if not info:
        return {}
    chain = (info.get("provenance") or {}).get("fitter_code_chain") or None
    return {"resumable": bool(info.get("resumable")), "prompts_total": info.get("prompts_total"),
            "last_delta": info.get("last_delta"), "state_bytes": info.get("state_bytes"),
            # WHICH statistic `last_delta` and the deltas are: None = a state saved before 2026-12-16 (max over layers)
            "delta_statistic": info.get("delta_statistic"),
            "delta_statistic_since_prompt": info.get("delta_statistic_since_prompt"),
            "corpus_construction": (info.get("provenance") or {}).get("corpus_construction") or "records",
            "fitter_code_chain": chain,
            "spans_fitter_versions": len({e.get("fitter_code") for e in chain or []}) > 1,
            "published_lens_id": (info.get("provenance") or {}).get("published_lens_id")}


def checkpoint_path(service: JLensArtifactService, repo_id: str, label: str) -> Path:
    """Where a running part fit checkpoints its state: dot-named, so neither discovery nor `list_parts` sees it."""
    return child_of(parts_dir(service, repo_id), f".checkpoint-{_check_label(label)}.pt")


def list_parts(service: JLensArtifactService, repo_id: str) -> List[PartSummary]:
    """Every part kept for this model, by label."""
    root = parts_dir(service, repo_id)
    if not root.is_dir():
        return []
    out = []
    for directory in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        ref = part_ref(service, repo_id, directory.name) if PART_LABEL_RE.match(directory.name) else None
        if ref is not None:
            out.append(_summary(service, ref))
    return out


#: A part fit's own scratch directory, inside the parts directory: `.fitting-<label>`. A part fit NEVER writes the
#: model's shared staging directory (review 2026-12-11): it would clear a staged merge or a gate-refused full fit, and
#: two group fits running side by side on two cards would clear each other's staging and could rename one group's
#: layers into the other's label. Dot-named, so neither discovery nor `list_parts` sees it.
_FITTING_PREFIX = ".fitting-"


def _fitting_dir(service: JLensArtifactService, repo_id: str, label: str) -> Path:
    return child_of(parts_dir(service, repo_id), f"{_FITTING_PREFIX}{_check_label(label)}")


def refuse_existing_part(service: JLensArtifactService, repo_id: str, label: str, *, replace: bool = False) -> None:
    """Refuse a part fit whose label is already kept, BEFORE any GPU work, unless `replace`."""
    if not replace and child_of(parts_dir(service, repo_id), _check_label(label)).exists():
        raise ArtifactConflict(f"part {label!r} already exists for {repo_id}; choose another label or replace it")


def write_part_fit(service: JLensArtifactService, repo_id: str, label: str, jacobians: Dict[int, torch.Tensor],
                   config_yaml: str, *, n_prompts: int) -> ArtifactRef:
    """Write a layer-group fit into its own `.fitting-<label>` directory (never the shared staging directory)."""
    scratch = _fitting_dir(service, repo_id, label)
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True)
    slug = slug_for(repo_id)
    lens_path = scratch / f"{slug}_jacobian_lens.pt"
    write_artifact_files(scratch, lens_path, jacobians, config_yaml, n_prompts)
    return ArtifactRef(slug=slug, directory=scratch, lens_path=lens_path, config_path=scratch / "config.yaml")


def keep_part_fit(service: JLensArtifactService, repo_id: str, label: str, *, replace: bool = False) -> ArtifactRef:
    """Move a written part fit from `.fitting-<label>` to `<slug>.parts/<label>/`. A part already under that label is
    refused unless `replace` (it is completed GPU work); the new fit then stays in `.fitting-<label>`, not lost."""
    scratch = _fitting_dir(service, repo_id, label)
    if not scratch.is_dir() or service._ref_for(scratch) is None:  # noqa: SLF001
        raise FileNotFoundError(f"no part fit written for {repo_id} at {scratch}")
    target = child_of(parts_dir(service, repo_id), label)
    if target.exists():
        if not replace:
            raise ArtifactConflict(f"part {label!r} already exists for {repo_id}; this fit is kept at {scratch}. "
                                   "Choose another label or replace it")
        shutil.rmtree(target)
    scratch.rename(target)
    ref = part_ref(service, repo_id, label)
    if ref is None:
        raise RuntimeError(f"part {target} is not conformant after the move")
    return ref


# ── the merge ──────────────────────────────────────────────────────────────────────────────────────────────────────


def _payload(service: JLensArtifactService, ref: ArtifactRef) -> Dict[int, torch.Tensor]:
    payload = service._load_payload(ref)  # noqa: SLF001
    if not payload:
        raise MergeRefused(f"part {ref.slug!r} did not deserialize with weights-only loading", field="lens")
    return {int(k): v for k, v in payload.items()}


def _chain_names(config: Dict[str, str]) -> List[str]:
    """A part's corpus chain as the sampling recipe of each segment, in order (its single corpus when unrecorded)."""
    raw = config.get("corpus_chain")
    if raw:
        try:
            return [str(seg.get("corpus_name")) for seg in json.loads(raw)]
        except (ValueError, AttributeError, TypeError):
            return [raw]
    return [config.get("corpus") or ""]


def _check_chains(labelled) -> None:
    """ENH-016 B4 Part B: parts extended by the same segments merge; a differing segment is refused BY INDEX."""
    if not any(config.get("corpus_chain") for _, config, _ in labelled):
        return  # no part recorded a chain: the `corpus` field comparison below decides
    chains = {label: _chain_names(config) for label, config, _ in labelled}
    longest = max(len(c) for c in chains.values())
    for i in range(longest):
        values = {label: (c[i] if i < len(c) else None) for label, c in chains.items()}
        if len(set(values.values())) > 1:
            raise MergeMismatch(f"corpus_chain[{i}]", values, f"segment {i} of the corpus chain")


def check_parts(labelled: Sequence[Tuple[str, Dict[str, str], Dict[int, torch.Tensor]]], *,
                single: bool = False) -> None:
    """Refuse parts that cannot be merged, naming the field. `labelled` is (label, flat config, payload) per part.

    `single` (ENH-016, staging one part): a "merge" of exactly one part stages that part as a lens. Allowed only into a
    VARIANT slot, so the default lens is never replaced by a part that may still be mid-fit (e.g. one full-layer part
    resumed 100 -> 200 -> 500 -> 1000 prompts and measured at each step against a reference lens)."""
    if not labelled:
        raise MergeRefused("a merge needs at least one part", field="parts")
    if len(labelled) < 2 and not single:
        raise MergeRefused("a merge needs at least two parts; one part is staged only as a new lens (as_variant=true), "
                           "never into the default lens slot", field="parts")
    for key in _REQUIRED:
        missing = [label for label, config, _ in labelled if not config.get(key)]
        if missing:
            raise MergeRefused(f"parts {missing} do not record {key}; without it nothing proves the parts share one "
                               "recipe, so they cannot be merged", field=key)
    unspecified = [label for label, config, _ in labelled if config.get("corpus") == "unspecified"]
    if unspecified:
        raise MergeRefused(f"parts {unspecified} record their corpus as 'unspecified'; the parts must name one corpus",
                           field="corpus")
    _check_chains(labelled)
    for key, why in MERGE_FIELDS:
        values = {label: _comparable(key, config.get(key)) for label, config, _ in labelled}
        if len({json.dumps(v, sort_keys=True) for v in values.values()}) > 1:
            raise MergeMismatch(key, values, why)
    _check_fitter_code(labelled)
    widths = {label: sorted({int(t.shape[0]) for t in payload.values()}) for label, _, payload in labelled}
    if len({json.dumps(w) for w in widths.values()}) > 1:
        raise MergeMismatch("d_model", widths, "the residual width of the stored matrices")
    dtypes = {label: sorted({str(t.dtype) for t in payload.values()}) for label, _, payload in labelled}
    if len({json.dumps(d) for d in dtypes.values()}) > 1:
        raise MergeMismatch("storage_dtype", dtypes, "the dtype the matrices are stored in")
    seen: Dict[int, str] = {}
    for label, _, payload in labelled:
        for layer in sorted(payload):
            if layer in seen:
                raise MergeMismatch("layers", {seen[layer]: layer, label: layer},
                                    f"layer {layer} is in more than one part; parts must cover disjoint layers")
            seen[layer] = label


def merged_config(parts: Sequence[Tuple[PartSummary, str]], layers: List[int], *, merged_at: str) -> str:
    """The merged `config.yaml`: the first part's recipe, with the per-layer facts unioned, the prompt count the
    smallest part's, `converged` true only when every part converged, and `merged_from` naming each part."""
    parsed = [_blocks(text) for _, text in parts]
    flats = [_flat(b) for b in parsed]
    n_prompts = min(int(f.get("n_prompts") or 0) for f in flats)
    seq = [float(f.get("seq_len") or 0.0) for f in flats]
    weights = [int(f.get("n_prompts") or 0) for f in flats]
    seq_len = sum(s * w for s, w in zip(seq, weights, strict=True)) / max(1, sum(weights))
    degenerate = sorted({layer for f in flats for layer in _int_list(f.get("degenerate_layers"))})
    unioned: Dict[str, Dict[int, str]] = {name: {} for name in _PER_LAYER_BLOCKS}
    for blocks in parsed:
        for key, _, children in blocks:
            if key in unioned:
                unioned[key].update(_per_layer(children))
    overrides = {
        "fitted_layers": str(layers),
        "degenerate_layers": str(degenerate),
        "n_prompts": str(n_prompts),
        "converged": "true" if all(f.get("converged") == "true" for f in flats) else "false",
        "seq_len": f"{seq_len:.1f}",
    }
    lines: List[str] = []
    for key, value, children in parsed[0]:
        if key in unioned:
            if unioned[key]:
                lines.append(f"{key}:")
                lines += [f"  {layer}: {unioned[key][layer]}" for layer in sorted(unioned[key])]
            unioned[key] = {}
            continue
        lines.append(f"{key}: {overrides.get(key, value)}")
        lines += children
    for key, rows in unioned.items():  # a block the first part lacked
        if rows:
            lines.append(f"{key}:")
            lines += [f"  {layer}: {rows[layer]}" for layer in sorted(rows)]
    lines.append(f"merged_from: {json.dumps([s.to_dict() for s, _ in parts], sort_keys=True)}")
    lines.append(f"merged_at: {merged_at}")
    return "\n".join(lines) + "\n"


def merge_parts(service: JLensArtifactService, repo_id: str, labels: Sequence[str], *,
                n_vocab: Optional[int] = None, replace_staged: bool = False,
                variant: Optional[str] = None) -> MergeOutcome:
    """Merge the named parts into the model's STAGING directory and run the CPU validation classes on the result.

    Refuses (`MergeRefused`, `MergeMismatch`) before writing anything; builds in a scratch directory and refuses
    `MergeInvalid` when NAMING, STRUCTURAL or ENVELOPE fails, so a failed merge never touches staging. A staged fit
    already in staging is refused (`ArtifactConflict`) unless `replace_staged`.

    ONE part is accepted only with a `variant`: it stages a COPY of the part (its lens and config, with `merged_from`
    naming it) in that variant's staging slot. The part's own directory, including its fit state, is only read, so the
    part stays resumable.
    """
    if len(set(labels)) != len(labels):
        raise MergeRefused(f"a part is named twice in {list(labels)}", field="parts")
    refs: List[ArtifactRef] = []
    for label in labels:
        ref = part_ref(service, repo_id, label)
        if ref is None:
            raise MergeRefused(f"no part {label!r} for {repo_id}", field="parts")
        if ref.config_path is None:
            raise MergeRefused(f"part {label!r} has no config.yaml, so its recipe is unknown", field="config")
        refs.append(ref)
    texts = [ref.config_path.read_text() for ref in refs]  # type: ignore[union-attr]
    payloads = [_payload(service, ref) for ref in refs]
    labelled = [(ref.slug, _flat(_blocks(t)), p) for ref, t, p in zip(refs, texts, payloads, strict=True)]
    for ref, (_, config, _) in zip(refs, labelled, strict=True):
        code = _fitter_code(ref.directory, config)
        if code:
            config["fitter_code"] = code
    check_parts(labelled, single=variant is not None)

    # Ordered by first layer, so the provenance reads bottom to top whatever order the caller named them in.
    order = sorted(range(len(refs)), key=lambda i: min(payloads[i]))
    jacobians: Dict[int, torch.Tensor] = {}
    for i in order:
        jacobians.update(payloads[i])
    layers = sorted(jacobians)
    summaries = [(_summary(service, refs[i]), texts[i]) for i in order]
    merged_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    config_yaml = merged_config(summaries, layers, merged_at=merged_at)
    n_prompts = int(_flat(_blocks(config_yaml)).get("n_prompts") or 0)

    slug = slug_for(repo_id)
    scratch = child_of(parts_dir(service, repo_id), _MERGE_SCRATCH)
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True)
    try:
        lens_path = scratch / f"{slug}_jacobian_lens.pt"
        write_artifact_files(scratch, lens_path, jacobians, config_yaml, n_prompts)
        # 052 FR-052.6: the merged lens was fitted on every part's rows; joined only when every part stored its own
        # (a part fitted before 052 has none, and the merged lens then reads `not_checked`, never a partial set).
        from . import jlens_overlap

        joined = jlens_overlap.union_hash_files(r.directory for r in refs)  # type: ignore[union-attr]
        if joined is not None:
            jlens_overlap.write_fit_hashes(scratch, [], previous=joined)
        ref = ArtifactRef(slug=slug, directory=scratch, lens_path=lens_path, config_path=scratch / "config.yaml")
        flat = labelled[0][1]
        vocab = n_vocab if n_vocab is not None else int(flat.get("n_vocab") or 0)
        report = service.validate(ref, d_model=int(flat["d_model"]), expected_layers=layers, n_vocab=vocab)
        local = (CheckClass.NAMING, CheckClass.STRUCTURAL, CheckClass.ENVELOPE)
        if any(r.check in local and r.status is not CheckStatus.PASS for r in report.results):
            raise MergeInvalid(report)
        # ENH-016 B5: the staging of the target LENS SLOT (`repo_id@variant` for a variant, else the default).
        lens_key = with_variant(repo_id, variant)
        service._refuse_occupied_staging(lens_key, replace_staged)  # noqa: SLF001
        staging = service.staging_dir(lens_key)
        if staging.exists():
            shutil.rmtree(staging)
        scratch.rename(staging)
    finally:
        if scratch.exists():
            shutil.rmtree(scratch)
    staged = service._ref_for(staging)  # noqa: SLF001
    if staged is None:
        raise RuntimeError(f"staged merge at {staging} is not conformant")
    return MergeOutcome(ref=staged, report=report, layers=layers, lens_sha256=service._lens_digest(staged.lens_path),
                        parts=[s for s, _ in summaries])
