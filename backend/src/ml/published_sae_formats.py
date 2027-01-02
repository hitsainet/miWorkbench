"""Published SAE formats miWorkbench imports by converting them, once, to its community layout.

Two formats, both read at import and rewritten as ``cfg.json`` + ``sae_weights.safetensors`` in the
JumpReLU community layout that every loaded-SAE path (extraction, steering, logit lens, circuits,
analysis, Neuronpedia export) already reads through ``load_sae_auto_detect``. Nothing downstream learns a
new format, so nothing downstream can mis-read one.

**dictionary_learning** (github.com/saprmarks/dictionary_learning): a trainer directory holding
``ae.pt`` (a torch state dict) and ``config.json`` (``{"trainer": {dict_class, activation_dim, dict_size,
k, layer, lm_name, submodule_name, ...}, "buffer": {...}}``). Reference read at commit
``0c9c1346dff2980acfcf9154eab08a391a078154``:

* ``BatchTopKSAE``: ``encoder`` (nn.Linear d_in -> d_sae, with bias), ``decoder`` (nn.Linear, no bias),
  ``b_dec``, scalar buffers ``k`` and ``threshold``. ``encode(x, use_threshold=True)`` -- the default and
  the inference path -- is ``post = relu(encoder(x - b_dec)); f = post * (post > threshold)``;
  ``decode(f) = decoder(f) + b_dec``. Batch top-k is the TRAINING rule only. For ``threshold >= 0`` that is
  exactly a JumpReLU with every feature's threshold equal to the scalar (``z * (z > t)``: when
  ``z > t >= 0`` relu is the identity, otherwise both are 0). A negative threshold (an untrained buffer,
  initialised to -1) is refused: relu then passes every positive pre-activation and the JumpReLU form
  would also pass negatives.
* ``JumpReluAutoEncoder``: ``W_enc`` [d_in, d_sae], ``b_enc``, ``W_dec`` [d_sae, d_in], ``b_dec``,
  ``threshold`` [d_sae]; ``encode = relu(pre * (pre > threshold))`` with ``pre = x @ W_enc + b_enc`` --
  b_dec is NOT subtracted (``apply_b_dec_to_input = False``). miWorkbench's JumpReLU subtracts b_dec, so
  ``b_enc`` is folded: ``b_enc' = b_enc + b_dec @ W_enc``. Any negative threshold is refused (as above).
* Everything else (``AutoEncoderTopK``, whose encode is per-token top-k; the plain ``AutoEncoder``, whose
  ``from_pretrained`` renormalises the decoder; Gated, Matryoshka, ...) is REFUSED naming the class:
  miWorkbench's loaded-SAE path has no exact form for it.

The decoder is NOT renormalised: feature activations keep the reference's own scale, so a value read in
miWorkbench equals the value the reference encode gives. BatchTopK keeps unit-norm decoder columns by
construction during training; the conversion records the largest deviation it found.

**goodfire** (huggingface.co/Goodfire): one ``<Model>-SAE-l<N>.pth`` state dict, ``encoder_linear`` and
``decoder_linear`` (nn.Linear, both with bias). ``encode = relu(encoder_linear(x))``,
``decode = decoder_linear(f)``: b_dec is not subtracted, so ``b_enc' = b_enc + W_enc @ b_dec`` and the
threshold is 0 (a ReLU). Hook point: the OUTPUT of decoder layer N (resid_post of 0-based layer N).
Evidence: Goodfire's own ``ObservableLanguageModel`` (their Colab, copied verbatim in
github.com/lu-christina/sae-feature-analysis notebooks/1_personal_goodfire.ipynb) caches
``model.layers.{N}`` ``output[0]``; SAELens' Goodfire loader records ``blocks.19.hook_resid_post`` /
``blocks.50.hook_resid_post``; Neuronpedia names them ``19-resid-post-gf`` / ``50-resid-post-gf``.
Goodfire's Colab itself sits behind a Google sign-in and was not read directly.

Every converted ``cfg.json`` says ``thresholds_exact: true``: its thresholds ARE the reference's encode,
and extraction's JumpReLU "calibration" (which rewrites thresholds when under 0.1% of pre-activations
pass -- always true of a 64-of-131072 SAE) must not touch them.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import torch

DICTIONARY_LEARNING = "dictionary_learning"
GOODFIRE = "goodfire"

#: The reference commit the formulas above were read from.
DICTIONARY_LEARNING_REFERENCE = "saprmarks/dictionary_learning@0c9c1346dff2980acfcf9154eab08a391a078154"

DL_SUPPORTED = ("BatchTopKSAE", "JumpReluAutoEncoder")
DL_WEIGHTS = "ae.pt"
DL_CONFIG = "config.json"

#: Marker in a converted cfg.json: its thresholds are the reference encode, never to be recalibrated.
THRESHOLDS_EXACT = "thresholds_exact"

#: dictionary_learning names each trainer's output directory ``trainer_<N>``.
DL_TRAINER_DIR = re.compile(r"^trainer_\d+$")
_DL_SUBMODULE = re.compile(r"^resid_post_layer_(\d+)$")
GOODFIRE_FILE = re.compile(r"^(?P<model>.+)-SAE-l(?P<layer>\d+)\.pth?$")

#: Published Goodfire releases (sizes from SAELens' Goodfire loader). Others are still imported: their
#: sizes come from the weights, and their model from the file name.
GOODFIRE_KNOWN: Dict[str, Dict[str, Any]] = {
    "Goodfire/Llama-3.1-8B-Instruct-SAE-l19": {"lm_name": "meta-llama/Llama-3.1-8B-Instruct", "d_in": 4096, "d_sae": 65536},
    "Goodfire/Llama-3.3-70B-Instruct-SAE-l50": {"lm_name": "meta-llama/Llama-3.3-70B-Instruct", "d_in": 8192, "d_sae": 65536},
}
GOODFIRE_HOOK_EVIDENCE = (
    "Goodfire's ObservableLanguageModel caches model.layers.{N} output[0] (decoder layer N's output); "
    "SAELens records blocks.N.hook_resid_post; Neuronpedia N-resid-post-gf"
)
GOODFIRE_LICENSE = "llama3.1"


class PublishedFormatRefused(ValueError):
    """A published SAE miWorkbench will not import; ``code`` is the error code a route answers with."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass
class PublishedSAEInfo:
    """What a published SAE's own files say, before its weights are read."""

    sae_format: str
    architecture: str  # the source's own class name
    layer: Optional[int]
    hook_point: Optional[str]
    lm_name: Optional[str]
    d_in: Optional[int] = None
    d_sae: Optional[int] = None
    k: Optional[int] = None
    #: Why an import would be refused, or None when it can be imported.
    blocker: Optional[str] = None
    trainer_config: Dict[str, Any] = field(default_factory=dict)

    def refuse_if_blocked(self) -> None:
        if self.blocker:
            raise PublishedFormatRefused("sae_format_unsupported", self.blocker)


def _int(value: Any) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def dictionary_learning_info(config: Mapping[str, Any]) -> Optional[PublishedSAEInfo]:
    """Read a dictionary_learning ``config.json``; None when it is not one (no ``trainer.dict_class``)."""
    trainer = config.get("trainer") if isinstance(config, Mapping) else None
    if not isinstance(trainer, Mapping) or not isinstance(trainer.get("dict_class"), str):
        return None
    dict_class = trainer["dict_class"]
    submodule = trainer.get("submodule_name")
    match = _DL_SUBMODULE.match(submodule) if isinstance(submodule, str) else None
    layer = int(match.group(1)) if match else None
    info = PublishedSAEInfo(
        sae_format=DICTIONARY_LEARNING,
        architecture=dict_class,
        layer=layer,
        hook_point=f"blocks.{layer}.hook_resid_post" if match else None,
        lm_name=trainer.get("lm_name") if isinstance(trainer.get("lm_name"), str) else None,
        d_in=_int(trainer.get("activation_dim")),
        d_sae=_int(trainer.get("dict_size")),
        k=_int(trainer.get("k")),
        trainer_config=dict(trainer),
    )
    if dict_class not in DL_SUPPORTED:
        info.blocker = (
            f"dictionary_learning dict_class {dict_class!r} is not supported (supported: "
            f"{', '.join(DL_SUPPORTED)}); miWorkbench has no exact form of its encode"
        )
    elif not match:
        info.blocker = (
            f"dictionary_learning submodule_name {submodule!r} is not a resid_post_layer_<N> submodule; "
            f"miWorkbench will not guess the hook point"
        )
    elif _int(trainer.get("layer")) is not None and trainer["layer"] != layer:
        info.blocker = f"config.json disagrees with itself: layer {trainer['layer']} vs submodule {submodule!r}"
    return info


def goodfire_info(repo_id: Optional[str], filename: str) -> Optional[PublishedSAEInfo]:
    """Recognise a Goodfire SAE by its file name (``<Model>-SAE-l<N>.pth``); None when it is not one."""
    match = GOODFIRE_FILE.match(Path(filename).name)
    if not match:
        return None
    layer = int(match.group("layer"))
    known = GOODFIRE_KNOWN.get(repo_id or "", {})
    return PublishedSAEInfo(
        sae_format=GOODFIRE,
        architecture="SparseAutoEncoder",
        layer=layer,
        hook_point=f"blocks.{layer}.hook_resid_post",
        lm_name=known.get("lm_name") or match.group("model"),
        d_in=known.get("d_in"),
        d_sae=known.get("d_sae"),
    )


def declared_model_matches(lm_name: Optional[str], model_repo_id: Optional[str]) -> bool:
    """Whether the model an SAE says it was trained on is the chosen model's Hub repo.

    A full ``org/name`` compares whole; a bare name (a Goodfire file name) compares with the repo's name.
    Case is ignored. Unknown on either side is not a mismatch: there is nothing to compare.
    """
    if not lm_name or not model_repo_id:
        return True
    a, b = lm_name.strip().lower(), model_repo_id.strip().lower()
    if "/" in a:
        return a == b
    return a == b.rsplit("/", 1)[-1]


def require_declared_model(lm_name: Optional[str], model_repo_id: Optional[str]) -> None:
    if not declared_model_matches(lm_name, model_repo_id):
        raise PublishedFormatRefused(
            "sae_model_mismatch",
            f"the SAE was trained on {lm_name!r}, but the chosen model is {model_repo_id!r}",
        )


# --------------------------------------------------------------------------------------------------
# Conversion
# --------------------------------------------------------------------------------------------------

def _f32(t: torch.Tensor) -> torch.Tensor:
    return t.detach().to(torch.float32).contiguous()


def dictionary_learning_to_community(state: Mapping[str, torch.Tensor], info: PublishedSAEInfo) -> Dict[str, torch.Tensor]:
    """The community JumpReLU weights (W_enc [d_in,d_sae], b_enc, W_dec [d_sae,d_in], b_dec, threshold)."""
    info.refuse_if_blocked()
    if info.architecture == "BatchTopKSAE":
        missing = [k for k in ("encoder.weight", "encoder.bias", "decoder.weight", "b_dec", "threshold") if k not in state]
        if missing:
            raise PublishedFormatRefused("sae_format_unsupported", f"BatchTopKSAE ae.pt lacks {missing}")
        threshold = float(state["threshold"].reshape(-1)[0])
        if threshold < 0:
            raise PublishedFormatRefused(
                "sae_format_unsupported",
                f"BatchTopKSAE threshold is {threshold} (< 0: never learned); its threshold encode is undefined",
            )
        W_enc = _f32(state["encoder.weight"]).t().contiguous()  # [d_sae,d_in] -> [d_in,d_sae]
        d_sae = W_enc.shape[1]
        return {
            "W_enc": W_enc,
            "b_enc": _f32(state["encoder.bias"]),
            "W_dec": _f32(state["decoder.weight"]).t().contiguous(),  # [d_in,d_sae] -> [d_sae,d_in]
            "b_dec": _f32(state["b_dec"]),
            "threshold": torch.full((d_sae,), threshold, dtype=torch.float32),
        }
    # JumpReluAutoEncoder
    W_enc, b_enc, b_dec = _f32(state["W_enc"]), _f32(state["b_enc"]), _f32(state["b_dec"])
    threshold = _f32(state["threshold"])
    if bool((threshold < 0).any()):
        raise PublishedFormatRefused("sae_format_unsupported", "JumpReluAutoEncoder has negative thresholds")
    return {
        "W_enc": W_enc,
        "b_enc": (b_enc + b_dec @ W_enc).contiguous(),  # its encode does not subtract b_dec; ours does
        "W_dec": _f32(state["W_dec"]),
        "b_dec": b_dec,
        "threshold": threshold,
    }


def goodfire_to_community(state: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    missing = [k for k in ("encoder_linear.weight", "encoder_linear.bias", "decoder_linear.weight", "decoder_linear.bias") if k not in state]
    if missing:
        raise PublishedFormatRefused("sae_format_unsupported", f"Goodfire state dict lacks {missing}")
    W_enc = _f32(state["encoder_linear.weight"]).t().contiguous()  # [d_sae,d_in] -> [d_in,d_sae]
    b_dec = _f32(state["decoder_linear.bias"])
    return {
        "W_enc": W_enc,
        "b_enc": (_f32(state["encoder_linear.bias"]) + b_dec @ W_enc).contiguous(),
        "W_dec": _f32(state["decoder_linear.weight"]).t().contiguous(),  # [d_in,d_sae] -> [d_sae,d_in]
        "b_dec": b_dec,
        "threshold": torch.zeros(W_enc.shape[1], dtype=torch.float32),
    }


def _load_state(path: Path) -> Dict[str, torch.Tensor]:
    # weights_only: a state dict needs no pickled code, and a Hub file is untrusted. mmap needs the
    # zip format; a legacy (non-zip) save is read whole. Anything unreadable is a refusal, not a retry.
    try:
        try:
            state = torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)
        except RuntimeError as e:
            if "mmap" not in str(e) and "zip" not in str(e).lower():
                raise
            state = torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception as e:
        raise PublishedFormatRefused("sae_format_unsupported", f"{path.name} is not a readable state dict: {e}") from e
    if not isinstance(state, Mapping):
        raise PublishedFormatRefused("sae_format_unsupported", f"{path.name} is not a state dict")
    return dict(state)


def detect_published(directory: Path) -> Optional[str]:
    """The published format at ``directory`` (not yet converted), or None."""
    directory = Path(directory)
    if not directory.is_dir():
        return None
    if (directory / DL_WEIGHTS).is_file() and (directory / DL_CONFIG).is_file():
        try:
            if dictionary_learning_info(json.loads((directory / DL_CONFIG).read_text())):
                return DICTIONARY_LEARNING
        except (OSError, ValueError):
            return None
    if any(GOODFIRE_FILE.match(p.name) for p in directory.iterdir() if p.is_file()):
        return GOODFIRE
    return None


def convert_published(
    directory: Path,
    sae_format: str,
    *,
    repo_id: Optional[str] = None,
    filepath: Optional[str] = None,
    revision: Optional[str] = None,
) -> Dict[str, Any]:
    """Convert the published SAE in ``directory`` in place; returns the provenance recorded."""
    from safetensors.torch import save_file

    from .community_format import CommunityStandardConfig

    directory = Path(directory)
    if sae_format == DICTIONARY_LEARNING:
        info = dictionary_learning_info(json.loads((directory / DL_CONFIG).read_text()))
        if info is None:
            raise PublishedFormatRefused("sae_format_unsupported", "config.json names no trainer.dict_class")
        info.refuse_if_blocked()
        weights = dictionary_learning_to_community(_load_state(directory / DL_WEIGHTS), info)
        source_file = DL_WEIGHTS
    elif sae_format == GOODFIRE:
        files = sorted(p for p in directory.iterdir() if p.is_file() and GOODFIRE_FILE.match(p.name))
        if len(files) != 1:
            raise PublishedFormatRefused("sae_format_unsupported", f"expected one Goodfire .pth, found {len(files)}")
        info = goodfire_info(repo_id, files[0].name)
        weights = goodfire_to_community(_load_state(files[0]))
        source_file = files[0].name
    else:
        raise PublishedFormatRefused("sae_format_unsupported", f"unknown published SAE format {sae_format!r}")

    d_in, d_sae = weights["W_enc"].shape
    for name, expected in (("d_in", info.d_in), ("d_sae", info.d_sae)):
        actual = d_in if name == "d_in" else d_sae
        if expected is not None and expected != actual:
            raise PublishedFormatRefused(
                "sae_format_unsupported", f"the config says {name}={expected}, the weights have {actual}"
            )
    norms = weights["W_dec"].norm(dim=1)
    provenance: Dict[str, Any] = {
        "source_format": sae_format,
        "source_architecture": info.architecture,
        "source_file": source_file,
        "repo_id": repo_id,
        "filepath": filepath,
        "revision": revision,
        "hook_point": info.hook_point,
        "decoder_norm_max_deviation": float((norms - 1).abs().max()) if norms.numel() else 0.0,
        "decoder_renormalised": False,
    }
    if sae_format == DICTIONARY_LEARNING:
        provenance["reference"] = DICTIONARY_LEARNING_REFERENCE
        provenance["trainer_config"] = info.trainer_config
        provenance["encode"] = "threshold (encode use_threshold=True)" if info.architecture == "BatchTopKSAE" else "jumprelu"
    else:
        provenance["hook_evidence"] = GOODFIRE_HOOK_EVIDENCE
        provenance["license"] = GOODFIRE_LICENSE
        provenance["note"] = "Goodfire removed some (toxic) features before release; those latents may be zero"

    config = CommunityStandardConfig(
        model_name=info.lm_name or "unknown",
        hook_point=info.hook_point,
        hook_point_layer=info.layer,
        d_in=int(d_in),
        d_sae=int(d_sae),
        architecture="jumprelu",
        activation_fn_str="jumprelu",
        normalize_activations="none",
        apply_b_dec_to_input=True,
        extra_metadata={THRESHOLDS_EXACT: True, "published_format": provenance},
    )
    if info.k is not None:
        config.extra_metadata["k"] = info.k
    save_file(weights, str(directory / "sae_weights.safetensors"))
    (directory / "cfg.json").write_text(json.dumps(config.to_dict(), indent=2))
    return {**provenance, "layer": info.layer, "d_in": int(d_in), "d_sae": int(d_sae), "lm_name": info.lm_name}


def published_info(directory: Path, sae_format: str, repo_id: Optional[str] = None) -> PublishedSAEInfo:
    """The info of the not-yet-converted published SAE in ``directory`` (read from its files' names/config)."""
    directory = Path(directory)
    if sae_format == DICTIONARY_LEARNING:
        info = dictionary_learning_info(json.loads((directory / DL_CONFIG).read_text()))
    else:
        names = [p.name for p in directory.iterdir() if p.is_file() and GOODFIRE_FILE.match(p.name)]
        info = goodfire_info(repo_id, names[0]) if names else None
    if info is None:
        raise PublishedFormatRefused("sae_format_unsupported", f"no {sae_format} SAE at {directory.name}")
    return info
