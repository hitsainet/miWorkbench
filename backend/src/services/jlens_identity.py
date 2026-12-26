"""The weights identity of a J-lens and its check (050 FR-050.6, FR-050.20 to FR-050.23; ENH-016 D9(a), D16, D45, D50).

A lens is a function of the weights it was fitted on. This module records which weights those were, reads which
weights the model row names now, and compares the two with ONE rule that miServer and miForge run byte-identically
from the published cases file (`docs/schemas/model-weights-identity-cases.json`).

It also holds the content digest every gate binding uses (`file_digest`), with a small cache keyed on the file's
identity on disk (IC-4).
"""
from __future__ import annotations

import hashlib
import os
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

# ── content digest (IC-4) ───────────────────────────────────────────────────────────────────────────────────────

#: Bounded so a long-lived worker hashing many lenses does not grow without limit.
_DIGEST_CACHE_MAX = 64
_DIGEST_CACHE: "OrderedDict[Tuple[str, int, int, int], str]" = OrderedDict()


def file_digest(path: Path) -> str:
    """SHA-256 of the file's bytes, cached per `(path, size, mtime_ns, inode)`.

    The key is the file's identity on disk, not a promise about its contents: every writer of a lens or report
    here replaces the file (a new directory on commit, `os.replace` on write), which changes the inode, so a changed
    file misses the cache. The limit (050 FTID §16): a rewrite IN PLACE at the same size within the filesystem's
    mtime granularity would hit a stale entry. Nothing in miWorkbench writes a lens that way.
    """
    path = Path(path)
    st = os.stat(path)
    key = (str(path.resolve()), st.st_size, st.st_mtime_ns, st.st_ino)
    hit = _DIGEST_CACHE.get(key)
    if hit is not None:
        _DIGEST_CACHE.move_to_end(key)
        return hit
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    value = digest.hexdigest()
    _DIGEST_CACHE[key] = value
    while len(_DIGEST_CACHE) > _DIGEST_CACHE_MAX:
        _DIGEST_CACHE.popitem(last=False)
    return value


def clear_digest_cache() -> None:
    _DIGEST_CACHE.clear()


# ── the identity object (FTDD 4.3; the `$defs` of `model-weights-identity-cases.json`) ─────────────────────────────

from typing import List, Literal  # noqa: E402  (kept beside the models they type)

from pydantic import BaseModel, ConfigDict, Field  # noqa: E402

#: Where the published cases file lives in this repo (producer copy; miServer and miForge vendor it byte-identical).
CASES_PATH = Path(__file__).resolve().parents[3] / "docs" / "schemas" / "model-weights-identity-cases.json"

#: The reason a Hub load records no `weights_sha256` (PD-050-10): its revision is the content address. Not a hole:
#: an identity carrying it is checked, never `not_checked`.
HUB_IDENTIFIED_BY_REVISION = "hub_identified_by_revision"

#: miServer's weights made in process (miServer 046 FTDD §4.3): `origin: null` with this reason. Nothing identifies
#: such weights, so a check against them is `not_checked`, never `match` and never `stale` (R9, rule 2).
INSTANTIATED = "instantiated"

Origin = Literal["hub", "checkpoint", "adapter", "merge", "miserver_resident"]


class BaseIdentity(BaseModel):
    """The base an adapter or merge was made on."""

    model_config = ConfigDict(extra="forbid")

    repo_id: str = Field(..., description="The base model's repository id")
    revision: Optional[str] = Field(..., pattern=r"^[0-9a-f]{40}$",
                                    description="The base's resolved commit, or null when not recorded")
    manifest_sha256: Optional[str] = Field(..., pattern=r"^[0-9a-f]{64}$",
                                           description="SHA-256 of the base's manifest, or null (a Hub base)")


class WeightsIdentity(BaseModel):
    """Which weights a lens was fitted on, or which weights are loaded now (ENH-016 D9(a), D16).

    Every field is required and may be null; a null names its reason in `unrecorded`, and nothing is defaulted
    (050 FR-050.20). Field order is the comparison order of `changed`.
    """

    model_config = ConfigDict(extra="forbid")

    repo_id: str = Field(..., description="Repository id the weights were loaded by")
    revision: Optional[str] = Field(..., pattern=r"^[0-9a-f]{40}$",
                                    description="The commit the loader resolved, or null (reason in `unrecorded`)")
    quantization: Optional[Literal["FP16", "BF16", "FP32", "Q8", "Q4", "Q2"]] = Field(
        ..., description="The quantization the weights were loaded at")
    dtype: Optional[Literal["bfloat16", "float16", "float32"]] = Field(
        ..., description="The dtype the load used (the shared rule, not a literal)")
    origin: Optional[Origin] = Field(
        ..., description="Where the weights came from: a plain Hub load, a miForge checkpoint, adapter or merge, or a "
                         "run attached to miServer. Null with `unrecorded.origin` (for example `instantiated`)")
    weights_sha256: Optional[str] = Field(
        ..., pattern=r"^[0-9a-f]{64}$",
        description="SHA-256 of the weights, for a miForge artifact; null for a Hub load "
                    "(`unrecorded.weights_sha256 = hub_identified_by_revision`)")
    base: Optional[BaseIdentity] = Field(..., description="The base of an adapter or merge; null otherwise")
    commits_since_load: Optional[int] = Field(
        ..., ge=0, description="Weight commits applied since the load (a live-edited run); null reads as 0")
    unrecorded: Dict[str, str] = Field(
        ..., description="field -> why it is null, for each field that applies and could not be read (`base` is "
                    "null without a reason on a plain load: it does not apply)")


#: The tiers compared, in `changed` order (FTDD 4.3 rule 3).
COMPARED_FIELDS = ("repo_id", "revision", "quantization", "dtype", "origin", "weights_sha256", "base",
                   "commits_since_load")

#: A lens null in any of these cannot be checked (D50, FTDD 4.3 rule 1). The identifying tier depends on the origin:
#: a Hub load is identified by its resolved revision (its `weights_sha256` is null by design, PD-050-10), a miForge
#: artifact by its `weights_sha256` (its revision is null by design, miForge 024). `quantization` is not here: a
#: miForge artifact records none, and a null against a recorded value still compares as a difference.
LENS_TIERS = ("repo_id", "origin", "dtype")

#: The quantization rule (producer's decision, 2026-12-09, pinned by the miForge cases of the cases file).
#: `quantization` names how the loader quantized the weights, not their precision: `dtype` names the precision. So
#: the full-precision loads (FP16, BF16, FP32) and weights at rest (`quantization: null` with
#: `unrecorded.quantization == "unquantized"`, as miForge records stored checkpoints and adapters) compare as one
#: class, `unquantized`; Q8, Q4 and Q2 each compare as themselves; any other null (a load that recorded nothing, e.g.
#: `model_row_records_none`) is unknown and compares as null, so it is stale against every recorded value.
UNQUANTIZED = "unquantized"
FULL_PRECISION = frozenset({"FP16", "BF16", "FP32"})


def quantization_class(identity: "WeightsIdentity") -> Optional[str]:
    """The value `quantization` compares as (see `UNQUANTIZED`)."""
    q = identity.quantization
    if q in FULL_PRECISION:
        return UNQUANTIZED
    if q is None and identity.unrecorded.get("quantization") == UNQUANTIZED:
        return UNQUANTIZED
    return q
IDENTIFYING_TIER = {"hub": "revision"}  # every other origin: "weights_sha256"


class IdentityCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")

    result: Literal["match", "stale", "not_checked"]
    changed: List[str] = Field(default_factory=list)
    lens: Optional[Dict[str, Any]] = None
    current: Optional[Dict[str, Any]] = None


def _unidentified(lens: WeightsIdentity) -> bool:
    """Rule 1's test: a lens tier is null, or the tier that identifies its origin's weights is."""
    if any(getattr(lens, name) is None for name in LENS_TIERS):
        return True
    return getattr(lens, IDENTIFYING_TIER.get(lens.origin, "weights_sha256")) is None


def compare(lens: Optional[WeightsIdentity], current: WeightsIdentity) -> IdentityCheck:
    """The one comparison rule (FTDD 4.3, R9), applied in order:

    1. `not_checked` when the lens recorded no identity, or a lens tier is null: `repo_id`, `origin`, `dtype`, and
       the tier that identifies the origin's weights (`revision` for `hub`, `weights_sha256` otherwise) (D50);
    2. `not_checked` when the current weights are miServer's `instantiated` ones (nothing identifies them);
    3. `stale`, naming every differing field (a lens revision against a current `revision: null` is stale naming
       `revision`, PD-050-6; `commits_since_load` null reads as 0; `quantization` compares by `quantization_class`);
    4. else `match`.
    """
    def dump(i: Optional[WeightsIdentity]) -> Optional[Dict[str, Any]]:
        return None if i is None else i.model_dump(mode="json")

    if lens is None or _unidentified(lens):
        return IdentityCheck(result="not_checked", lens=dump(lens), current=dump(current))
    if current.unrecorded.get("origin") == INSTANTIATED:
        return IdentityCheck(result="not_checked", lens=dump(lens), current=dump(current))
    changed = []
    for name in COMPARED_FIELDS:
        a, b = getattr(lens, name), getattr(current, name)
        if name == "commits_since_load":
            a, b = a or 0, b or 0
        elif name == "quantization":
            a, b = quantization_class(lens), quantization_class(current)
        if a != b:
            changed.append(name)
    return IdentityCheck(result="stale" if changed else "match", changed=changed, lens=dump(lens),
                         current=dump(current))


# ── reading the identities ──────────────────────────────────────────────────────────────────────────────────────

FLAT_DOWNLOAD = "flat_download"
AMBIGUOUS_SNAPSHOTS = "ambiguous_snapshots"


def resolve_loaded_revision(repo_id: str, cache_dir: Path) -> Tuple[Optional[str], Optional[str]]:
    """`(revision, None)` for the commit the Hub library resolves for `main` in this cache, or `(None, reason)`.

    PD-050-13: the J-lens loader calls `from_pretrained(repo_id, cache_dir=…, local_files_only=True)`, which reads
    `refs/main` inside `models--<org>--<name>`. `resolve_model_revision` takes the first glob match instead, and with
    two snapshots the two can disagree, so the identity reads what the loader reads:

    * `refs/main` naming a snapshot that exists → that commit;
    * no `refs/main` and exactly one snapshot → that snapshot;
    * several snapshots and no usable `refs/main` → `ambiguous_snapshots`;
    * no `models--…` directory at all (weights saved flat) → `flat_download`.
    """
    repo_dir = Path(cache_dir) / f"models--{repo_id.replace('/', '--')}"
    snapshots = repo_dir / "snapshots"
    if not snapshots.is_dir():
        return None, FLAT_DOWNLOAD
    ref = repo_dir / "refs" / "main"
    if ref.is_file():
        commit = ref.read_text().strip()
        if commit and (snapshots / commit).is_dir():
            return commit, None
    present = sorted(p.name for p in snapshots.iterdir() if p.is_dir())
    if len(present) == 1:
        return present[0], None
    return None, AMBIGUOUS_SNAPSHOTS if present else FLAT_DOWNLOAD


def model_revision(model_row: Any) -> Tuple[Optional[str], Optional[str]]:
    """`(revision, None)`: the Hugging Face commit of `model_row`'s weights on disk, read as the loader reads it
    (`resolve_loaded_revision`); or `(None, reason)`: `no_repo_id`, `not_downloaded`, `flat_download`,
    `ambiguous_snapshots`. Never raises: `get_model` reports it beside the row (acceptance 2026-12-18)."""
    from .jlens_model_registry import ModelNotAvailable, locate_weights

    if not getattr(model_row, "repo_id", None):
        return None, "no_repo_id"
    try:
        repo_id, cache_dir = locate_weights(model_row)
    except ModelNotAvailable:
        return None, "not_downloaded"
    try:
        return resolve_loaded_revision(repo_id, Path(cache_dir))
    except OSError:
        return None, "not_downloaded"


def current_identity(model_row: Any) -> WeightsIdentity:
    """The identity of the weights `model_row` names NOW, read the way the J-lens loader would load them.

    `origin` is `hub`: every miWorkbench model row is a Hub load (050 PD-050-9: no miForge load path), a flat
    download included, which records `revision: null` with its reason. `dtype` is the shared rule
    (`ml/native_dtype.resolve_for_config`) over the config the loader would read, as the loader resolves it.
    Raises `ModelNotAvailable` when the weights are not on disk, as every loader here does.
    """
    from ..ml.native_dtype import read_config_json, resolve_for_config
    from .jlens_model_registry import locate_weights

    repo_id, cache_dir = locate_weights(model_row)
    unrecorded: Dict[str, str] = {"weights_sha256": HUB_IDENTIFIED_BY_REVISION}
    revision, why = resolve_loaded_revision(repo_id, Path(cache_dir))
    if revision is None:
        unrecorded["revision"] = why or FLAT_DOWNLOAD
        config = None
    else:
        config = read_config_json(Path(cache_dir) / f"models--{repo_id.replace('/', '--')}" / "snapshots" / revision)
    raw_quant = getattr(model_row, "quantization", None)
    quant = getattr(raw_quant, "value", raw_quant)
    try:
        dtype: Optional[str] = resolve_for_config(quant or "FP16", config).name
    except ValueError as exc:
        dtype = None
        unrecorded["dtype"] = f"unresolvable: {exc}"[:200]
    if quant is None:
        unrecorded["quantization"] = "model_row_records_none"
    return WeightsIdentity(
        repo_id=repo_id, revision=revision, quantization=quant, dtype=dtype, origin="hub", weights_sha256=None,
        base=None, commits_since_load=0, unrecorded=unrecorded,
    )


#: The `config.yaml` key a fit writes the identity under, as one flow-mapping line (FTDD 4.7).
CONFIG_KEY = "weights_identity"


def lens_identity(ref: Any) -> Optional[WeightsIdentity]:
    """The identity the lens's own `config.yaml` records, or None (every lens fitted before 050 records none).

    An unreadable or invalid line is None too: a lens whose identity cannot be read is not checked, never matched.
    """
    import json
    import logging

    from .jspace_documents import read_config

    raw = read_config(getattr(ref, "config_path", None)).get(CONFIG_KEY)
    if not raw:
        return None
    try:
        return WeightsIdentity.model_validate(json.loads(raw))
    except (ValueError, TypeError) as exc:
        logging.getLogger(__name__).warning("Lens %s records an unreadable weights identity: %s",
                                            getattr(ref, "slug", "?"), exc)
        return None


def check(model_row: Any, ref: Any) -> IdentityCheck:
    """The lens's recorded identity against the weights the row names now (050 FR-050.21)."""
    return compare(lens_identity(ref), current_identity(model_row))


def check_loaded(loaded: Any, ref: Any) -> IdentityCheck:
    """The lens's recorded identity against the weights `loaded` holds (`LoadedModel.identity`, read at load time).

    Every use of a loaded model's lens goes through here (the Jacobian transport, the band report). A loaded model
    whose identity could not be read compares as `not_checked`: nothing identifies its weights, so `match` would be
    a claim no check made.
    """
    lens = lens_identity(ref) if ref is not None else None
    current = getattr(loaded, "identity", None)
    if current is None:
        return IdentityCheck(result="not_checked", lens=None if lens is None else lens.model_dump(mode="json"))
    return compare(lens, current)


# ── an operator's record of an ACQUIRED lens's identity (gap G-M, 2026-12-19) ──────────────────────────────────────

#: The `config.yaml` key beside `weights_identity` that says the identity was RECORDED by the operator, not measured
#: at fit time: `{"basis": "operator_recorded", "by", "reason", "at", "approval_id", "revision_source"}`. A lens with
#: this line had no identity of its own (an acquired lens: miWorkbench never saw the weights it was fitted on).
ATTESTATION_KEY = "weights_identity_attestation"
OPERATOR_RECORDED = "operator_recorded"


class IdentityAlreadyRecorded(ValueError):
    """The lens records an identity already (a fit measured it, or it was recorded before)."""


def lens_attestation(ref: Any) -> Optional[Dict[str, Any]]:
    """The operator's record behind the lens's identity, or None when the identity (if any) was measured by a fit."""
    import json

    from .jspace_documents import read_config

    raw = read_config(getattr(ref, "config_path", None)).get(ATTESTATION_KEY)
    if not raw:
        return None
    try:
        value = json.loads(raw)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def identity_to_record(current: WeightsIdentity, revision: Optional[str]) -> WeightsIdentity:
    """The identity an operator records for an acquired lens: the weights the model row names now, at `revision` when
    given (the commit the lens's publisher states it was fitted on). A revision that differs from the loaded one is
    recorded as given, so the check then reads `stale` naming `revision`: the record never claims a match no one
    stated."""
    if revision is None:
        return current
    unrecorded = {k: v for k, v in current.unrecorded.items() if k != "revision"}
    return current.model_copy(update={"revision": revision, "unrecorded": unrecorded})


def record_identity(ref: Any, identity: WeightsIdentity, attestation: Dict[str, Any]) -> None:
    """Write `weights_identity` and its attestation into the lens's `config.yaml` (atomic replace). Refuses a lens
    that already records an identity: a fit's measured identity is never overwritten by a statement."""
    import json

    if lens_identity(ref) is not None:
        raise IdentityAlreadyRecorded(f"The lens {getattr(ref, 'slug', '?')!r} already records a weights identity")
    path = Path(ref.directory) / "config.yaml"
    text = path.read_text() if path.is_file() else ""
    kept = [line for line in text.splitlines()
            if line.partition(":")[0].strip() not in (CONFIG_KEY, ATTESTATION_KEY)]
    kept += [f"{CONFIG_KEY}: {identity.model_dump_json()}",
             f"{ATTESTATION_KEY}: {json.dumps(attestation, sort_keys=True)}"]
    tmp = path.with_suffix(".yaml.tmp")
    tmp.write_text("\n".join(kept) + "\n")
    os.replace(tmp, path)
