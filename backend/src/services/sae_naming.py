"""At-a-glance SAE names, built from the row's own fields (operator request 2026-12-14).

``default_sae_name`` is the ONE place a machine-made SAE name comes from: the Hub download (once its
files are read), ``import_file`` and ``import_training`` use it when the caller gives no name, the
SAE answer carries it as ``suggested_name``, and the backfill migration ``f1a2b3c4d5e6`` renames
machine-made names with it. It is pure: no database, no file reads.

Order, joined by " · ": model short name, layer and site, architecture as trained with its
sparsity, width, source. A field that is absent is OMITTED, never guessed. Nothing here is special
to a model: every part is read from the fields (operator rule: no model-specific tailoring). The
only table is ``_PUBLISHER_LABELS``, for Hub orgs whose id does not read as the publisher's name.

Width follows the published convention (Gemma Scope's ``width_16k`` / ``width_131k`` /
``width_1m``): thousands, rounded, so 131072 latents read "131k" and 16384 read "16k".
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Optional

SEPARATOR = " · "

#: Hub repo-id prefix -> publisher label, only where the org id is not readable as the publisher.
_PUBLISHER_LABELS = (
    ("google/gemma-scope", "Gemma Scope"),
)

#: Published / trained architecture class -> display label.
_ARCH_LABELS = {
    "batchtopksae": "BatchTopK", "batchtopk": "BatchTopK",
    "topksae": "TopK", "topk": "TopK", "autoencodertopk": "TopK",
    "jumpreluautoencoder": "JumpReLU", "jumprelusae": "JumpReLU", "jumprelu": "JumpReLU",
    "gated": "Gated", "gatedautoencoder": "Gated",
    "standard": "ReLU", "relu": "ReLU", "autoencoder": "ReLU",
}

_AVERAGE_L0 = re.compile(r"(?:^|/)average_l0_(\d+)(?:/|$)")


def _get(source: Any, key: str) -> Any:
    if isinstance(source, Mapping):
        return source.get(key)
    return getattr(source, key, None)


def _short_model(model_name: Optional[str], model_repo_id: Optional[str]) -> Optional[str]:
    for value in (model_name, model_repo_id):
        if isinstance(value, str) and value.strip():
            return value.strip().rstrip("/").split("/")[-1] or None
    return None


def _site(hook_type: Optional[str]) -> Optional[str]:
    if not isinstance(hook_type, str) or not hook_type:
        return None
    h = hook_type.lower()
    if "transcoder" in h:
        return "transcoder"
    if "resid" in h:
        return "resid"
    if "mlp" in h or "ffn" in h or "feedforward" in h:
        return "mlp"
    if "att" in h:
        return "attn"
    if "embed" in h:
        return "embed"
    return None


def _int(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and value == value:
        return int(round(value))
    return None


def _architecture(fields: Any, metadata: Mapping[str, Any]) -> Optional[str]:
    published = metadata.get("published_format") if isinstance(metadata.get("published_format"), Mapping) else {}
    trainer = published.get("trainer_config") if isinstance(published.get("trainer_config"), Mapping) else {}
    hyper = metadata.get("training_hyperparameters")
    hyper = hyper if isinstance(hyper, Mapping) else {}

    raw = published.get("source_architecture") or hyper.get("architecture_type") or _get(fields, "architecture")
    if not isinstance(raw, str) or not raw:
        return None
    label = _ARCH_LABELS.get(raw.lower().replace("_", "").replace("-", ""), raw)

    if label in ("BatchTopK", "TopK"):
        k = _int(trainer.get("k")) or _int(hyper.get("top_k"))
        return f"{label} k{k}" if k else label
    if label == "JumpReLU":
        l0 = None
        match = _AVERAGE_L0.search(_get(fields, "hf_filepath") or "")
        if match:
            l0 = int(match.group(1))
        elif _int(metadata.get("final_l0_mean")) is not None:
            l0 = _int(metadata.get("final_l0_mean"))
        return f"JumpReLU L0≈{l0}" if l0 is not None else label
    return label


def _width(n_features: Any) -> Optional[str]:
    n = _int(n_features)
    if not n or n <= 0:
        return None
    if n >= 1_000_000:
        m = n / 1_000_000
        return f"{round(m)}m" if m >= 1.5 or abs(m - round(m)) < 0.1 else f"{m:.1f}m"
    if n < 1000:
        return str(n)
    return f"{round(n / 1000)}k"


def _source(fields: Any) -> Optional[str]:
    source = _get(fields, "source")
    source = getattr(source, "value", source)
    if source == "trained":
        training_id = _get(fields, "training_id")
        return f"trained {training_id}" if training_id else "trained"
    repo = _get(fields, "hf_repo_id")
    if source == "huggingface" and isinstance(repo, str) and "/" in repo:
        for prefix, label in _PUBLISHER_LABELS:
            if repo.startswith(prefix):
                return label
        return repo.split("/", 1)[0]
    return None


def default_sae_name(fields: Any, model_repo_id: Optional[str] = None) -> str:
    """The at-a-glance name for an SAE row (an ORM row, a response model or a dict of its fields).

    ``model_repo_id`` is the linked model's Hub repo id, used when the row has no ``model_name``.
    Returns "" when no field is known (callers then keep whatever name they had).
    """
    metadata = _get(fields, "sae_metadata")
    metadata = metadata if isinstance(metadata, Mapping) else {}
    layer = _int(_get(fields, "layer"))
    site = _site(_get(fields, "hook_type"))
    where = " ".join(p for p in ((f"L{layer}" if layer is not None else None), site) if p) or None
    parts = (
        _short_model(_get(fields, "model_name"), model_repo_id),
        where,
        _architecture(fields, metadata),
        _width(_get(fields, "n_features")),
        _source(fields),
    )
    return SEPARATOR.join(p for p in parts if p)


# --- machine-made names (the backfill's filter) -------------------------------------------------

_OLD_TRAINED = re.compile(r"^SAE from train_[0-9a-f]+ \(L\d+-[\w.]+\)$")
_DUPLICATED_SUFFIX = re.compile(r"^(.* (\(L\d+-[\w.]+\))) \2$")


def is_machine_generated_name(name: Optional[str], hf_repo_id: Optional[str], hf_filepath: Optional[str]) -> bool:
    """True when ``name`` is one the old code made by itself, never one a person chose.

    The old patterns: the Hub filepath, or ``<repo-name>/<filepath>`` (the download default), and
    ``SAE from train_<hex> (L<n>-<hook>)`` (the training-import default). A name with the
    training-import suffix appended twice is NOT one: its prefix was typed by a person (review
    2026-12-14: "SAE 16k from ... (L12-residual) (L12-residual)"); ``repair_duplicated_suffix``
    removes only the extra suffix.
    """
    if not isinstance(name, str) or not name:
        return False
    if hf_filepath and (name == hf_filepath or (hf_repo_id and name == f"{hf_repo_id.split('/')[-1]}/{hf_filepath}")):
        return True
    return bool(_OLD_TRAINED.match(name))


def repair_duplicated_suffix(name: Optional[str]) -> Optional[str]:
    """``"<typed> (L12-residual) (L12-residual)"`` -> ``"<typed> (L12-residual)"``; None when not doubled."""
    if not isinstance(name, str):
        return None
    match = _DUPLICATED_SUFFIX.match(name)
    return match.group(1) if match else None
