"""The J-Lens WSP export (056 FR-1, FR-5; tasks 1.2, 1.3; FTDD §3; FTID I56-D1): a lens's layers, or a watchlist
version, as a `miforge.wsp-bundle/v1` of kind `jlens_layers` / `jlens_watchlist` (miForge feature 025).

miForge OWNS the shape (`schemas/vendored/miforge-wsp-bundle-v1.json`, byte-equal to its `docs/schemas` copy) and its
import re-checks everything here (`wsp/bundles.py::_check_manifest`, `check_kind`, `check_files`): the kind table
(`KIND_SPECS`: tensor roles and which are editable), the lens identity fields, the raw practice files and the parity.

* **Tensors, as stored.** `lens_layer.<n>` is the artifact's matrix for layer `n` EXACTLY as the lens file holds it
  (dtype and bytes), so its `sha256` is the artifact's (PD-056-7, D17's per-layer hash list). The stored matrix is
  `J / alpha` with a recorded per-layer `alpha` (`jlens_artifact_service.layer_scales`); miForge's readout
  `softmax(W_U . rms(J h) * final_norm)` divides a positive scalar back out, so the bundle carries the stored matrix
  and names the scales in `function.description`. `unembedding` is `W_U` in the model's dtype; `final_norm` is the
  model's final RMS norm gain AS IT ACTS (`final_norm_as_rms`: any offset a family adds is measured, never assumed
  from a model name), float32, with its epsilon in `function.jlens.eps`.
* **Practice.** Each practice token's residual at every bundled layer, `tokens x len(layers) x d_model`, raw float32
  (`.f32`); for `jlens_layers` also each token's final-layer residual (`practice_final_residual`). The rows are the
  vendored evaluation sets' prompts (`jlens_eval_sets`); the manifest carries digests and counts, never text.
* **Held-out.** Named in `heldout_ref`, chosen per build (`resolve_heldout_sets`; default `HELDOUT_SETS`: the gate set `multihop`, `multilingual` and miWorkbench's own `poetry_heldout`, disjoint from practice); their
  residuals and the model's next-token top-k are captured by `capture_jlens_wsp_heldout` into `heldout/` beside the
  bundle, which is never in `files[]` and so never served (`wsp_bundle.file_path_of`).
* **No pickle (I56-D1).** Every written file has an allowed suffix AND passes a magic-byte check
  (`check_no_pickle`): a renamed pickle or zip passes a suffix check, not this one.
* **Parity** is computed here with miForge's own formula (`wsp/weight_ops/lens.py::score_lens_rows`): float64
  arithmetic over the bytes as written, each row score rounded to float32.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

KIND = "miforge.wsp-bundle/v1"
LAYERS = "jlens_layers"
WATCHLIST = "jlens_watchlist"
LENS_KINDS = (LAYERS, WATCHLIST)
#: `wsp.models.KIND_SPECS` restated (the kind table miForge's `check_kind` reads; pinned by the export tests).
ARTIFACT_KIND = {LAYERS: "jlens_lens", WATCHLIST: "jlens_watchlist"}
FUNCTION_KIND = {LAYERS: "jlens_layers/v1", WATCHLIST: "jlens_watchlist/v1"}
BASELINES = {LAYERS: ["refit", "logit_lens"], WATCHLIST: ["threshold_recut", "diff_of_means"]}
LENS_LAYER_PREFIX = "lens_layer."
EDITABLE_FIXED = {"unembedding": False, "final_norm": False,
                  "watchlist_directions": True, "watchlist_thresholds": True}
#: Practice and held-out sets (vendored, disjoint). `multihop` is the gate set: it stays held out.
PRACTICE_SETS: Tuple[str, ...] = ("association", "order_ops", "poetry", "typo")
#: `poetry_heldout` (2026-12-23) is the public-domain poetry set, so poetry has a held-out figure too (025 8.2).
HELDOUT_SETS: Tuple[str, ...] = ("multihop", "multilingual", "poetry_heldout")
PARITY_ROWS = 16
HELDOUT_TOP_K = 20
HEADS_FILE = "heads.safetensors"
#: I56-D1 (a): the suffixes a lens bundle may write. `.f32`/`.f16` are miForge's raw practice files (`RAW_PRACTICE`).
ALLOWED_SUFFIXES = (".safetensors", ".npy", ".json", ".f32", ".f16")
#: Magic bytes of pickle (protocol 2+ starts 0x80), zip (torch.save, .npz) and gzip: never in a lens bundle.
_REFUSED_MAGIC = (b"\x80", b"PK\x03\x04", b"PK\x05\x06", b"\x1f\x8b")
_NPY_MAGIC = b"\x93NUMPY"


class ExportRefused(Exception):
    """`{code, message}`; the bundle row reads `failed` with it."""

    def __init__(self, code: str, message: str, status: int = 409, **extra: Any):
        super().__init__(message)
        self.code, self.message, self.status, self.extra = code, message, status, extra

    def detail(self) -> Dict[str, Any]:
        return {"code": self.code, "message": self.message, **self.extra}


# ── tensors ────────────────────────────────────────────────────────────────────


def torch_tensor_sha256(t: Any) -> str:
    """016's `tensor_sha256` of a torch tensor in its STORED dtype (bfloat16 as its uint16 bits), little-endian."""
    import torch

    c = t.detach().cpu().contiguous()
    if c.dtype == torch.bfloat16:
        c = c.view(torch.int16)
    return hashlib.sha256(c.numpy().reshape(-1).view(np.uint8).tobytes()).hexdigest()


_DTYPE_NAMES = {"torch.float32": "float32", "torch.float64": "float64", "torch.float16": "float16",
                "torch.bfloat16": "bfloat16"}


def dtype_name(t: Any) -> str:
    name = _DTYPE_NAMES.get(str(t.dtype))
    if name is None:
        raise ExportRefused("bundle_tensor_dtype_unsupported", f"a tensor of dtype {t.dtype} cannot be bundled")
    return name


def values64(t: Any) -> np.ndarray:
    """A torch tensor's values as float64 (exact for every bundled dtype): what miForge's `Tensor.values64` reads."""
    import torch

    return t.detach().cpu().to(torch.float64).numpy()


def final_norm_as_rms(module: Any, d_model: int) -> Tuple[np.ndarray, float]:
    """The model's final norm as `rms(x) * gain` with its epsilon, MEASURED from the module (no model-name rule).

    `eps` is the module's own (`eps` / `variance_epsilon`); the gain is read by applying the module to a vector of
    ones (mean square 1, so `out = gain / sqrt(1 + eps)`). Then a random vector checks that `x / sqrt(mean(x^2) + eps)
    * gain` reproduces the module: a LayerNorm (re-centring) or anything else that is not an RMS norm is refused
    `final_norm_not_rms`, since miForge's readout restates exactly that formula."""
    import torch

    eps = None
    for name in ("eps", "variance_epsilon", "epsilon"):
        value = getattr(module, name, None)
        if isinstance(value, (int, float)) and value > 0:
            eps = float(value)
            break
    if eps is None:
        raise ExportRefused("final_norm_not_rms", "the model's final norm records no epsilon; it cannot be restated "
                                                  "as miForge's rms(x) * final_norm")
    params = list(module.parameters()) if hasattr(module, "parameters") else []
    device = params[0].device if params else torch.device("cpu")
    dtype = params[0].dtype if params else torch.float32
    with torch.no_grad():
        ones = torch.ones(1, d_model, device=device, dtype=torch.float32)
        gain = module(ones.to(dtype)).to(torch.float64).cpu()[0] * float(np.sqrt(1.0 + eps))
        x = torch.randn(4, d_model, generator=torch.Generator().manual_seed(0), dtype=torch.float32)
        got = module(x.to(device=device, dtype=dtype)).to(torch.float64).cpu()
    x64 = x.to(dtype=dtype).to(torch.float64)
    want = x64 / torch.sqrt((x64 * x64).mean(-1, keepdim=True) + eps) * gain
    tol = 1e-5 if dtype in (torch.float32, torch.float64) else 2e-2
    err = float(((got - want).abs() / (want.abs() + 1.0)).max())
    if err > tol:
        raise ExportRefused("final_norm_not_rms", f"the model's final norm is not rms(x) * gain (relative error "
                                                  f"{err:.3g}); miForge's lens readout cannot restate it")
    return gain.to(torch.float32).numpy(), eps


# ── practice ───────────────────────────────────────────────────────────────────


@dataclass
class LensPractice:
    """Practice rows: `activations` [tokens, len(layers), d_model] and `final` [tokens, d_model] (float32), `offsets`
    rows+1, `positions` one per row (the row's index in the concatenated sets)."""

    view_id: str
    activations: np.ndarray
    final: Optional[np.ndarray]
    offsets: np.ndarray
    positions: np.ndarray
    sets: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def rows(self) -> int:
        return int(self.offsets.size - 1)


def eval_set_view_id(names: Sequence[str]) -> str:
    """A set's view id: the names and the reference commit (≤ 128 characters). A view over one of miWorkbench's own sets
    names that set's SHA-256 instead, since the reference commit says nothing about its rows."""
    from .jlens_eval_sets import LOCAL_SETS_DIR, commit, is_local, manifest

    local = [n for n in names if is_local(n)]
    if local:
        if len(local) != len(names):
            raise ValueError("a view mixes vendored and local sets; give each its own view")
        pin = "+".join(manifest(str(LOCAL_SETS_DIR))["sets"][n]["sha256"][:12] for n in names)
        return f"jlens-eval:{'+'.join(names)}@{pin}"[:128]
    return f"jlens-eval:{'+'.join(names)}@{commit()[:12]}"[:128]


def heldout_choices() -> Tuple[str, ...]:
    """Every set a bundle may hold out: the vendored and local evaluation sets minus the practice sets (held-out rows
    must stay disjoint from practice). The default's sets lead, in its order; any other known set follows by name."""
    from .jlens_eval_sets import local_set_names, set_names

    known = set(set_names()) | set(local_set_names())
    rest = sorted(n for n in known if n not in PRACTICE_SETS and n not in HELDOUT_SETS)
    return tuple(n for n in HELDOUT_SETS if n in known) + tuple(rest)


def resolve_heldout_sets(names: Optional[Sequence[str]]) -> Tuple[str, ...]:
    """The held-out sets a build uses. `None` is today's default, `HELDOUT_SETS`, unchanged. A named choice is
    checked against the known sets (`heldout_choices`) and put in their canonical order, duplicates dropped, so one
    choice always writes one `heldout_ref`. Refused (422): an empty choice, a practice set, an unknown name."""
    if names is None:
        return HELDOUT_SETS
    names = [str(n).removeprefix("jlens-") for n in names]
    if not names:
        raise ExportRefused("heldout_sets_empty", "name one or more held-out sets, or omit heldout_sets for the "
                                                  f"default {list(HELDOUT_SETS)}", status=422)
    choices = heldout_choices()
    practice = sorted({n for n in names if n in PRACTICE_SETS})
    if practice:
        raise ExportRefused("heldout_set_is_practice", f"{practice} are practice sets; held-out rows must be "
                            f"disjoint from practice. Held-out choices: {list(choices)}", status=422,
                            practice=practice, known=list(choices))
    unknown = sorted({n for n in names if n not in choices})
    if unknown:
        raise ExportRefused("heldout_sets_unknown", f"unknown held-out set(s) {unknown}; choose from "
                            f"{list(choices)}", status=422, unknown=unknown, known=list(choices))
    return tuple(n for n in choices if n in set(names))


def heldout_set(name: str, rows: int) -> Dict[str, Any]:
    from .wsp_digests import row_ids_sha256

    view = eval_set_view_id([name])
    return {"name": f"jlens-{name}"[:64], "view_id": view, "role": "eval", "rows": int(rows),
            "row_ids_sha256": row_ids_sha256(view, range(rows))}


def eval_prompts(names: Sequence[str]) -> List[str]:
    from .jlens_eval_sets import load_items

    return [str(item["prompt"]) for name in names for item in load_items(name)]


ResidualFn = Callable[[str, Sequence[int]], Dict[int, Any]]


def capture_practice(residuals: ResidualFn, prompts: Sequence[str], layers: Sequence[int], final_layer: int,
                     view_id: str, *, with_final: bool, beat: Optional[Callable[[], None]] = None) -> LensPractice:
    """One forward per prompt: the residual (`resid_post`) at every bundled layer and at `final_layer`, per token.
    `residuals(prompt, layers) -> {layer: [positions, d_model]}` is the readout service's capture (a stub in tests)."""
    acts: List[np.ndarray] = []
    finals: List[np.ndarray] = []
    offsets = [0]
    want = sorted(set(list(layers) + ([final_layer] if with_final else [])))
    for prompt in prompts:
        got = residuals(prompt, want)
        stack = np.stack([np.asarray(got[l].float().cpu().numpy() if hasattr(got[l], "float") else got[l],
                                     dtype=np.float32) for l in layers], axis=1)
        acts.append(stack)
        if with_final:
            f = got[final_layer]
            finals.append(np.asarray(f.float().cpu().numpy() if hasattr(f, "float") else f, dtype=np.float32))
        offsets.append(offsets[-1] + int(stack.shape[0]))
        if beat is not None:
            beat()
    return LensPractice(view_id=view_id, activations=np.ascontiguousarray(np.concatenate(acts, axis=0)),
                        final=np.ascontiguousarray(np.concatenate(finals, axis=0)) if with_final else None,
                        offsets=np.asarray(offsets, dtype=np.int64),
                        positions=np.arange(len(prompts), dtype=np.int64))


# ── parity (miForge's formula, `wsp/weight_ops/lens.py`) ──────────────────────


def _rms(x: np.ndarray, scale: np.ndarray, eps: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * scale


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def readout_logprobs(h: np.ndarray, lens: Optional[np.ndarray], w_u: np.ndarray, scale: np.ndarray,
                     eps: float, chunk: int = 32768) -> np.ndarray:
    """`log softmax(W_U . rms(J h) * scale)` in float64; `W_U` is cast in vocabulary chunks so a large vocabulary
    never needs a float64 copy of the whole unembedding."""
    z = np.asarray(h, dtype=np.float64)
    if lens is not None:
        z = z @ np.asarray(lens, dtype=np.float64).T
    z = _rms(z, scale, eps)
    logits = np.concatenate([z @ np.asarray(w_u[i:i + chunk], dtype=np.float64).T
                             for i in range(0, w_u.shape[0], chunk)], axis=-1)
    return _log_softmax(logits)


def parity_scores(kind: str, tensors: Mapping[str, np.ndarray], layers: Sequence[int], activations: np.ndarray,
                  final: Optional[np.ndarray], offsets: np.ndarray, rows: Sequence[int], eps: float) -> List[float]:
    """Each row's parity score as float32: `jlens_layers` the mean over its tokens of KL(model || readout at
    layers[0]); `jlens_watchlist` the largest over its tokens of concept 0's score (max over layers of d[0,l] . h_l).
    `tensors` hold the float64 VALUES of the tensors as written."""
    out: List[float] = []
    for r in rows:
        lo, hi = int(offsets[r]), int(offsets[r + 1])
        if hi <= lo:
            raise ExportRefused("practice_row_empty", f"practice row {r} has no tokens")
        if kind == LAYERS:
            w_u, scale = tensors["unembedding"], tensors["final_norm"]
            model = readout_logprobs(final[lo:hi], None, w_u, scale, eps)
            read = readout_logprobs(activations[lo:hi, 0, :], tensors[f"{LENS_LAYER_PREFIX}{int(layers[0])}"],
                                    w_u, scale, eps)
            out.append(float(np.float32(np.mean(np.sum(np.exp(model) * (model - read), axis=-1)))))
        else:
            d = np.asarray(tensors["watchlist_directions"], dtype=np.float64)
            per = np.einsum("tld,cld->tcl", np.asarray(activations[lo:hi], np.float64), d).max(axis=-1)
            out.append(float(np.float32(np.max(per[:, 0]))))
    return out


# ── files ──────────────────────────────────────────────────────────────────────


def check_no_pickle(paths: Sequence[Path]) -> None:
    """I56-D1 (a): an allowed suffix AND an allowed first few bytes, for every file the bundle wrote."""
    for path in paths:
        if path.suffix.lower() not in ALLOWED_SUFFIXES:
            raise ExportRefused("bundle_format_refused", f"{path.name}: only {', '.join(ALLOWED_SUFFIXES)} files are "
                                                         "bundled (no pickle-capable format)", status=500)
        with open(path, "rb") as handle:
            head = handle.read(8)
        if path.suffix.lower() == ".npy" and not head.startswith(_NPY_MAGIC):
            raise ExportRefused("bundle_format_refused", f"{path.name}: not a plain .npy file", status=500)
        if path.suffix.lower() in (".f32", ".f16"):
            continue   # raw floats: any bytes are a value; their size is checked by the reader
        if any(head.startswith(m) for m in _REFUSED_MAGIC):
            raise ExportRefused("bundle_format_refused", f"{path.name}: pickle, zip or gzip bytes under an allowed "
                                                         "name", status=500)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(64 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_lens_files(directory: Path, kind: str, tensors: Dict[str, Any],
                     practice: LensPractice, *, seed: int) -> List[Dict[str, Any]]:
    """`heads.safetensors` (torch tensors in their stored dtypes), the raw practice files and the practice arrays."""
    from safetensors.torch import save_file

    directory.mkdir(parents=True, exist_ok=True)
    heads = directory / HEADS_FILE
    save_file({k: v.detach().cpu().contiguous() for k, v in tensors.items()}, str(heads))
    acts = directory / "practice_activations.f32"
    practice.activations.astype("<f4").tofile(acts)
    entries: List[Tuple[str, Path]] = [("heads", heads), ("practice_activations", acts)]
    if kind == LAYERS:
        final = directory / "practice_final_residual.f32"
        practice.final.astype("<f4").tofile(final)
        entries.append(("practice_final_residual", final))
    rows = practice.rows
    validation = np.zeros(rows, dtype=bool)
    validation[sorted(random.Random(seed).sample(range(rows), max(1, rows // 5)))] = True
    arrays = {"practice_offsets": practice.offsets.astype(np.int64),
              "practice_positions": practice.positions.astype(np.int64),
              "practice_labels": np.zeros(rows, dtype=np.int8),
              "practice_validation_mask": validation,
              "practice_truncated_mask": np.zeros(rows, dtype=bool)}
    for role, values in arrays.items():
        path = directory / f"{role}.npy"
        np.save(path, values, allow_pickle=False)
        entries.append((role, path))
    check_no_pickle([p for _, p in entries])
    return [{"name": p.name, "role": role, "sha256": _file_sha256(p), "bytes": p.stat().st_size}
            for role, p in entries]


# ── the manifest ───────────────────────────────────────────────────────────────


@dataclass
class LensSource:
    """What a lens bundle is cut from: the lens id, its file digest and recipe digest, the stored matrices per layer
    (torch, as stored), their recorded scales, and the model's unembedding and final norm."""

    slug: str
    lens_sha256: str
    lens_recipe_sha256: Optional[str]
    matrices: Dict[int, Any]
    scales: Dict[int, float]
    unembedding: Any
    final_norm: np.ndarray
    eps: float
    model_name: str
    weights_identity: Optional[Dict[str, Any]] = None


@dataclass
class WatchlistSource:
    """A 054 watchlist version as a bundle reads it: per concept (in the version's order) its token, its direction
    at every bundled layer (`[concepts, layers, d_model]`, the handoff's `jacobian_pullback` vectors) and its
    threshold."""

    version_id: str
    concepts: List[str]
    directions: Any
    thresholds: Any
    #: The version's own thresholds (its scoring definition's units) when `thresholds` were re-cut in miForge's
    #: units (`thresholds_in_dot_units`), and the calibration record they were re-cut on.
    definition_thresholds: Optional[List[float]] = None
    calibration_id: Optional[str] = None


def _tensor_entry(name: str, t: Any, editable: bool) -> Dict[str, Any]:
    return {"name": name, "shape": [int(d) for d in t.shape], "dtype": dtype_name(t),
            "sha256": torch_tensor_sha256(t), "editable": editable}


def bundle_tensors(kind: str, source: LensSource, layers: Sequence[int],
                   watchlist: Optional[WatchlistSource] = None) -> Dict[str, Any]:
    import torch

    missing = [l for l in layers if l not in source.matrices]
    if missing:
        raise ExportRefused("lens_layers_not_fitted", f"the lens has no matrix at layer(s) {missing}", status=422,
                            layers=missing)
    out: Dict[str, Any] = {f"{LENS_LAYER_PREFIX}{int(l)}": source.matrices[l] for l in sorted(layers)}
    out["unembedding"] = source.unembedding
    out["final_norm"] = torch.from_numpy(np.ascontiguousarray(source.final_norm, dtype=np.float32))
    if kind == WATCHLIST:
        if watchlist is None:
            raise ExportRefused("watchlist_required", "a jlens_watchlist bundle names a watchlist version", status=422)
        if watchlist.definition_thresholds is None:
            # THE UNITS (operator decision 2026-12-20): a version's thresholds are in its scoring definition's units,
            # which miForge does not read; only thresholds re-cut by `thresholds_in_dot_units` are bundled.
            raise ExportRefused("watchlist_thresholds_unconverted", "the watchlist's thresholds are in its scoring "
                                "definition's units; re-cut them in the bundle's units first", status=500)
        out["watchlist_directions"] = torch.as_tensor(watchlist.directions, dtype=torch.float32).contiguous()
        out["watchlist_thresholds"] = torch.as_tensor(watchlist.thresholds, dtype=torch.float32).contiguous()
    return out


def editable(kind: str, name: str) -> bool:
    if name.startswith(LENS_LAYER_PREFIX):
        return kind == LAYERS
    return EDITABLE_FIXED[name]


def parity_tolerances() -> Dict[str, float]:
    from .wsp_bundle import _parity_tolerances

    return _parity_tolerances()


def build_lens_bundle(directory: Path, *, kind: str, bundle_id: str, created_at: str, source: LensSource,
                      layers: Sequence[int], practice: LensPractice, heldout: Sequence[Dict[str, Any]],
                      watchlist: Optional[WatchlistSource] = None, seed: int = 0) -> Dict[str, Any]:
    """Write the bundle's files into `directory` and return its manifest, validated against the vendored schema.
    The parity is computed from the files AS WRITTEN (read back), as miForge's import will compute it."""
    from .wsp_bundle import bundle_sha256, schema_errors
    from .wsp_digests import row_ids_sha256

    if kind not in LENS_KINDS:
        raise ExportRefused("bundle_kind_unsupported", f"{kind!r} is not a J-Lens bundle kind", status=422)
    layers = sorted(int(l) for l in layers)
    if not layers or len(set(layers)) != len(layers):
        raise ExportRefused("bundle_request_invalid", "name one or more distinct layers", status=422)
    if practice.rows < 8:
        raise ExportRefused("practice_capture_mismatch", f"only {practice.rows} practice rows; parity needs 8")
    if practice.activations.shape[1] != len(layers):
        raise ExportRefused("practice_capture_mismatch", "the practice activations do not hold every bundled layer")
    tensors = bundle_tensors(kind, source, layers, watchlist)
    files = write_lens_files(directory, kind, tensors, practice, seed=seed)

    # Parity from the bytes as written: read the heads and the raw practice back, as miForge does.
    from safetensors.torch import load_file

    stored = {k: values64(v) for k, v in load_file(str(directory / HEADS_FILE)).items()}
    d_model = int(practice.activations.shape[-1])
    acts = np.fromfile(directory / "practice_activations.f32", dtype="<f4").reshape(-1, len(layers), d_model)
    final = (np.fromfile(directory / "practice_final_residual.f32", dtype="<f4").reshape(-1, d_model)
             if kind == LAYERS else None)
    rows = sorted(random.Random(seed).sample(range(practice.rows), min(PARITY_ROWS, practice.rows)))
    scores = parity_scores(kind, stored, layers, acts, final, practice.offsets, rows, source.eps)

    scales = {l: float(source.scales.get(l, 1.0) or 1.0) for l in layers}
    description = (
        f"miWorkbench J-Lens {source.slug}: lens_layer.<n> is the stored matrix J_n / alpha_n, exactly as the lens "
        f"file holds it (alpha per layer: {json.dumps({str(k): v for k, v in scales.items()})}); the readout "
        "softmax(unembedding . rms(J h) * final_norm) divides a positive scalar back out. final_norm is the model's "
        "final RMS norm gain as it acts (any family offset measured in), float32. Practice rows are the vendored "
        f"J-Lens evaluation sets {', '.join(s['name'] for s in practice.sets) or practice.view_id}; held-out rows "
        "stay in miWorkbench.")
    if kind == WATCHLIST and watchlist is not None:
        description += (f" Watchlist version {watchlist.version_id}: {len(watchlist.concepts)} concept(s); "
                        "watchlist_directions[c, l] is the concept's unit lens direction J_l^T u at bundled layer l "
                        "(the handoff's jacobian_pullback vector).")
        description += (" watchlist_thresholds are in this bundle's units (a token's score is the largest over "
                        "layers of watchlist_directions[c, l] . h_l; a row fires when any token reaches it): "
                        f"re-cut on calibration {watchlist.calibration_id}'s threshold_fit negatives at the "
                        "version's per-concept false-positive target. The version's own thresholds, in its "
                        "scoring definition's units: "
                        f"{json.dumps([round(float(t), 6) for t in watchlist.definition_thresholds or []])}.")
    identity = {"owner": "miworkbench", "artifact_kind": ARTIFACT_KIND[kind],
                "artifact_id": (watchlist.version_id if kind == WATCHLIST and watchlist else source.slug)[:128],
                "detector_digest": None, "model": source.model_name[:256], "layer": layers[0], "run_id": None,
                "layers": layers, "lens_sha256": source.lens_sha256, "lens_recipe_sha256": source.lens_recipe_sha256,
                "weights_identity": source.weights_identity}
    manifest: Dict[str, Any] = {
        "kind": KIND, "bundle_kind": kind, "bundle_id": bundle_id, "created_at": created_at,
        "identity": identity, "files": files,
        "tensors": [_tensor_entry(name, t, editable(kind, name)) for name, t in tensors.items()],
        "function": {"kind": FUNCTION_KIND[kind], "description": description[:4000], "linear_probe": None,
                     "sae_fn": None, "jlens": {"norm": "rms", "eps": float(source.eps)},
                     "parity": {"rows": rows, "scores": scores, **parity_tolerances()}},
        "practice": {"format": "token_activations", "dtype": "float32", "rows": practice.rows,
                     "tokens": int(practice.offsets[-1]), "d_model": d_model, "view_id": practice.view_id,
                     "row_ids_sha256": row_ids_sha256(practice.view_id, practice.positions),
                     "label_counts": {"positive": 0, "negative": practice.rows},
                     "validation_rows": max(1, practice.rows // 5), "truncated_rows": 0},
        "heldout_ref": {"owner": "miworkbench", "sets": list(heldout)},
        "baselines_available": list(BASELINES[kind]),
        "operating_point": None,
        "sensitivity": {"value": "not_sensitive",
                        "basis": [{"source": "lineage", "ref": practice.view_id, "value": "not_sensitive"}]},
        "sae": None,
    }
    manifest["bundle_sha256"] = bundle_sha256(manifest)
    errors = schema_errors(manifest)
    if errors:
        raise ExportRefused("bundle_schema_invalid", f"the manifest does not validate: {errors[:5]}", status=500)
    return manifest


def check_kind_rules(manifest: Mapping[str, Any]) -> List[str]:
    """miForge's `check_kind` restated (its KIND_SPECS role and editable rules, the lens identity fields, the layer
    list): every failure as text, empty when miForge's import would accept the manifest's shape."""
    kind = manifest["bundle_kind"]
    ident = manifest["identity"]
    problems: List[str] = []
    if ident["artifact_kind"] != ARTIFACT_KIND[kind] or manifest["function"]["kind"] != FUNCTION_KIND[kind]:
        problems.append("artifact or function kind")
    for f in ("layers", "lens_sha256", "lens_recipe_sha256", "weights_identity"):
        if f not in ident:
            problems.append(f"identity.{f} missing")
    roles = {"unembedding", "final_norm"} | ({"watchlist_directions", "watchlist_thresholds"} if kind == WATCHLIST
                                             else set())
    for t in manifest["tensors"]:
        name = t["name"]
        is_layer = name.startswith(LENS_LAYER_PREFIX) and name[len(LENS_LAYER_PREFIX):].isdigit()
        if not is_layer and name not in roles:
            problems.append(f"tensor {name} not a role of {kind}")
            continue
        if bool(t["editable"]) != editable(kind, name):
            problems.append(f"tensor {name} editable flag")
    carried = sorted(int(t["name"][len(LENS_LAYER_PREFIX):]) for t in manifest["tensors"]
                     if t["name"].startswith(LENS_LAYER_PREFIX))
    layers = [int(l) for l in ident.get("layers", [])]
    if layers != sorted(set(layers)) or carried != layers or ident["layer"] != (layers[0] if layers else None):
        problems.append("identity.layers")
    return problems


def heldout_dir(bundle_dir: Path) -> Path:
    """Where the held-out capture lives: inside the bundle directory, never listed in `files[]`."""
    return Path(bundle_dir) / "heldout"


def watchlist_directions(w_u: Any, concept_ids: Sequence[Sequence[int]], layers: Sequence[int],
                         transport: Any) -> Any:
    """`[concepts, layers, d_model]` float32: each concept's unit lens direction `J_l^T u / |J_l^T u|` at each
    bundled layer, computed by the intervention worker's own `token_direction` (the vector a handoff of the same
    token carries under `jacobian_pullback`, D44)."""
    import torch

    from .jlens_intervention import token_direction

    return torch.stack([torch.stack([token_direction(w_u, ids, "jacobian_pullback", int(l), transport)
                                     .to(torch.float32) for l in sorted(layers)]) for ids in concept_ids])


# ── watchlist thresholds in miForge's units (operator decision 2026-12-20: convert at export) ────────────────────
#
# A 054 version's thresholds are in its SCORING DEFINITION's units (`jlens_scoring_definitions`: the concept's lens
# logit minus the control mean, averaged over the watched layers, aggregated over a row's content positions). miForge
# reads a bundle's watchlist differently (`wsp/weight_ops/lens.py::watchlist_scores`): a token's score for concept c is
# the LARGEST over the bundled layers of `watchlist_directions[c, l] . h_l`, and the concept fires on a row when any
# token's score reaches `watchlist_thresholds[c]`. No formula maps one unit onto the other, so the export RE-CUTS each
# concept's threshold in miForge's units on the SAME calibration rows the version was cut on (its `threshold_fit`
# negatives), at the SAME per-concept false-positive target, with the same `calibrate` rule: the operating point is
# kept, the units change. The version's own thresholds are named in the manifest's description.

CALIBRATION_SET = "jlens-calibration"
WATCHLIST_CALIBRATION_SEAL = "jlens_watchlist_calibration"


def watchlist_dot_scores(activations: np.ndarray, offsets: np.ndarray, directions: Any) -> np.ndarray:
    """`[rows, concepts]` float64: per row and concept, the largest over the row's tokens of miForge's token score
    (the largest over layers of `directions[c, l] . h_l`). `activations` is `[tokens, layers, d_model]`."""
    d = np.asarray(directions.detach().cpu().numpy() if hasattr(directions, "detach") else directions, np.float64)
    h = np.asarray(activations, dtype=np.float64)
    per_token = np.einsum("tld,cld->tcl", h, d).max(axis=-1) if h.shape[0] else np.zeros((0, d.shape[0]))
    rows = int(offsets.size - 1)
    out = np.full((rows, d.shape[0]), -np.inf, dtype=np.float64)
    for r in range(rows):
        lo, hi = int(offsets[r]), int(offsets[r + 1])
        if hi > lo:
            out[r] = per_token[lo:hi].max(axis=0)
    return out


def thresholds_in_dot_units(row_scores: np.ndarray, split_roles: Sequence[str], labels: Sequence[int],
                            targets: Sequence[float]) -> List[float]:
    """Each concept's threshold in miForge's units: `calibrate` on the `threshold_fit` negatives' row scores at the
    concept's target (the rule 054 cut the version's thresholds with). `calibrate` answering None (fire on nothing) is
    stored as the next float32 above the largest such negative, which fires on none of them."""
    from .probe_monitor_trainer import calibrate

    neg = [i for i, (role, label) in enumerate(zip(split_roles, labels, strict=True))
           if role == "threshold_fit" and int(label) == 0]
    if not neg:
        raise ExportRefused("watchlist_calibration_rows_mismatch", "the calibration rows hold no threshold_fit "
                                                                   "negatives to re-cut the thresholds on", status=422)
    out: List[float] = []
    for c, target in enumerate(targets):
        values = [float(row_scores[i, c]) for i in neg]
        cut = calibrate(values, target_fpr=float(target), source="threshold_fit").threshold
        out.append(float(cut) if cut is not None
                   else float(np.nextafter(np.float32(max(values)), np.float32(np.inf))))
    return out
