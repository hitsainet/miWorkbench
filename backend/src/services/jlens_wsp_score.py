"""The J-Lens WSP scorer's arithmetic (056 FR-2, task 2.3; FTDD §4; PD-056-2, PD-056-3).

It reads a `jlens_layers` bundle's held-out capture (each bundled layer's residuals per held-out row, and the model's
own next-token top-k per position) and scores every head of a call on every edited layer. The readout runs in buckets
of positions across rows, on the GPU with the most free memory when one holds W_U, else on the CPU (`score_device`);
the probe scorer's deadline and disconnect check runs before every bucket and every SVD (2026-12-23).

* `parent` the lens as published, `candidate` parent + miForge's patch, `control*` parent + a size-matched random edit
  (miForge sends it), `baseline:refit` a fresh fit of the same layers on the same corpus budget, and
  `baseline:logit_lens` (J = I, the readout with no lens).
* Per head and layer: the CPU validation checks of the layer (`JLENS_SCORER_CHECKS`; task 0.3), the layer's band rows
  (the `LayerProfile` metrics with their null controls, `ml/jlens_metrics.py`), and DIAGNOSTICS: KL from the model's
  next-token distribution to the readout, top-1 agreement and top-k overlap. Agreement with the model is described,
  never the lens's quality (BR-004); the answer says which is which by where it puts each figure.
* Per row (D31): the row's mean KL and top-1 agreement, so miForge can resample by row or by declared group.

KL is over the model's captured top-k plus one tail bucket (the capture keeps top-k, not the whole vocabulary): for a
position with model top-k ids `S`, `p` is the model's probabilities on `S` and `1 - sum(p)` in the tail, `q` the
readout's on `S` and `1 - sum(q)` in the tail. The answer holds numbers only: no residual, readout vector or text.

`score_request` is the `/wsp/score` dispatch for both J-Lens kinds: a `jlens_layers` call reads the held-out capture
and the sealed refit baseline (`store_refit`, written by 053's fit task with the bundle directory as its target); a
`jlens_watchlist` call (`score_watchlist_request`) scores every head in the bundle's units on the held-out sets and on
the labelled calibration set the build captured.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence

import torch

from ..ml.jlens_metrics import (
    effective_dimensionality,
    shuffled_null_autocorrelation,
    top1_autocorrelation,
)
from ..schemas.wsp_scoring import JLENS_SCORER_CHECKS
from .jlens_validation import check_envelope, check_structural

logger = logging.getLogger(__name__)

#: The labels every `jlens_layers` answer holds (FR-2: a result missing the refit, the logit lens or a control is
#: refused by miForge's contract check, so the scorer never assembles one).
REQUIRED_COMPARISONS = ("parent", "candidate", "baseline:refit", "baseline:logit_lens")
_EPS = 1e-12


@dataclass
class LensHead:
    """One head's lens at one layer: `matrix` is J as stored (None for the logit lens, J = I) and `scale` the stored
    per-layer rescale the readout undoes (`jlens_readout_service`)."""

    matrix: Optional[torch.Tensor]
    scale: float = 1.0
    stored_bytes: Optional[int] = None


@dataclass
class CapturedRow:
    """One held-out row at one layer: residuals [positions, d_model] and the model's next-token top-k per position
    (ids [positions, k], probabilities [positions, k])."""

    residuals: torch.Tensor
    model_topk_ids: torch.Tensor
    model_topk_probs: torch.Tensor


def readout_logits(residuals: torch.Tensor, head: LensHead, w_u: torch.Tensor,
                   norm: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
    """`W_U norm(J h)` for every position, in float64 (one compute dtype for every head, so heads compare)."""
    h = residuals.to(torch.float64)
    if head.matrix is not None:
        j = head.matrix.to(torch.float64) * float(head.scale or 1.0)
        h = h @ j.T
    return norm(h) @ w_u.to(torch.float64).T


def kl_topk_tail(model_ids: torch.Tensor, model_probs: torch.Tensor, readout_logits_: torch.Tensor) -> torch.Tensor:
    """KL(model || readout) per position over the model's top-k plus one tail bucket."""
    q_all = torch.softmax(readout_logits_, dim=-1)
    q = torch.gather(q_all, -1, model_ids.long())
    p = model_probs.to(torch.float64)
    p_tail = (1.0 - p.sum(-1)).clamp_min(0.0)
    q_tail = (1.0 - q.sum(-1)).clamp_min(_EPS)
    kl = (p * (torch.log(p.clamp_min(_EPS)) - torch.log(q.clamp_min(_EPS)))).sum(-1)
    return kl + torch.where(p_tail > 0, p_tail * (torch.log(p_tail.clamp_min(_EPS)) - torch.log(q_tail)),
                            torch.zeros_like(p_tail))


def _checks(layer: int, head: LensHead, d_model: int, n_vocab: int) -> List[Dict[str, str]]:
    """The CPU checks of one layer (task 0.3: `structural` and `envelope` restrict to a layer; the rest do not)."""
    out: List[Dict[str, str]] = []
    if head.matrix is None:
        return [{"check": c, "status": "not_run", "detail": "the logit lens has no matrix (J = I)"}
                for c in JLENS_SCORER_CHECKS]
    structural = check_structural({layer: head.matrix}, d_model, [layer])
    out.append({"check": "structural", "status": structural.status.value, "detail": structural.detail})
    dtype_bytes = head.matrix.element_size()
    size = head.stored_bytes if head.stored_bytes is not None else head.matrix.numel() * dtype_bytes
    envelope = check_envelope(size, d_model, 1, n_vocab, dtype_bytes=dtype_bytes)
    out.append({"check": "envelope", "status": envelope.status.value, "detail": envelope.detail})
    return out


#: Positions per bucket of the readout: one bucket's float64 logits are `BUCKET_POSITIONS x n_vocab x 8` bytes (256 MB
#: at Llama's 128k vocabulary), and the deadline and the caller's disconnect are checked before every bucket.
BUCKET_POSITIONS = 256
#: The dtype of the one large product, `norm(J h) @ W_U^T` (2026-12-23). Every head of a call, on every device, uses it,
#: so heads always compare; J, the norm and everything after the product (softmax, KL, kurtosis, top-k) stay float64.
#: W_U arrives float32 already (the bundle's unembedding is read into float32), so float32 here rounds only the normed
#: residual: the figures move ~1e-7 relative (pinned by `test_the_float32_product_stays_within_tolerance_of_float64`).
READOUT_DTYPE = torch.float32


def score_device(n_vocab: int, d_model: int, *, bucket: int = BUCKET_POSITIONS) -> torch.device:
    """The device the readout runs on: the GPU with the most free memory that holds W_U (float32) and one bucket's
    working set with the per-card reserve to spare, matched by UUID (never by index); the CPU when no card fits, none is
    visible, or CUDA is absent. Any number of cards, including none."""
    from .gpu_placement import SHARD_RESERVE_MB, list_cards, torch_device

    need_mb = (n_vocab * d_model * 4 + 6 * bucket * n_vocab * 8 + 2 * d_model * d_model * 8) // (1024 * 1024)
    try:
        if not torch.cuda.is_available():
            return torch.device("cpu")
        for card in sorted(list_cards(), key=lambda c: (-c.free_mb, c.index)):
            if card.free_mb >= need_mb + SHARD_RESERVE_MB:
                return torch_device(card)
    except Exception:  # noqa: BLE001 - no usable card is the CPU, never a failed call
        pass
    return torch.device("cpu")


#: Relative tolerance of the band figures on a GPU against the CPU float64 result (2026-12-23). Both are float64; the
#: SVD and the reductions take a different order on a card, which moves the figures at the 1e-12 level, so 1e-9 holds
#: with room. The CPU path stays exactly `ml.jlens_metrics` (pinned at 1e-12). Measured on hardware 2026-12-26 (RTX 3090,
#: backend pod, BandCache at d_model 4096, full 4096x4096 J): the GPU path agrees with the CPU to 1.9e-14 (effective
#: dimensionality) and 1.9e-12 (excess FVE, 64x4096 head), but took 312.8 s against the CPU's 74.5 s, ~4x SLOWER:
#: consumer cards run float64 at a small fraction of their float32 rate. Hence `band_device` measures before choosing.
BAND_GPU_RTOL = 1e-9

#: Side of the square float64 SVD `band_device` times on each device (2026-12-26): large enough that a card's float64
#: rate, not launch overhead, decides it; small enough that both timings together take well under a second.
FP64_PROBE_SIZE = 384

#: Per process, per device: (card seconds, CPU seconds) of the float64 probe, measured once (`_fp64_timings`).
_FP64_TIMINGS: Dict[str, tuple] = {}


def _fp64_seconds(device: torch.device, n: int = FP64_PROBE_SIZE) -> float:
    """Seconds one float64 SVD of an n x n matrix takes on `device`: warmed up once, synchronized, best of two."""
    gen = torch.Generator().manual_seed(0)
    a = torch.randn(n, n, dtype=torch.float64, generator=gen).to(device)

    def sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    torch.linalg.svd(a, full_matrices=False)
    sync()
    best = float("inf")
    for _ in range(2):
        t0 = time.perf_counter()
        torch.linalg.svd(a, full_matrices=False)
        sync()
        best = min(best, time.perf_counter() - t0)
    return best


def _fp64_timings(device: torch.device) -> tuple:
    """(card seconds, CPU seconds) of the float64 probe for `device`, measured once per process and device."""
    key = str(device)
    if key not in _FP64_TIMINGS:
        _FP64_TIMINGS[key] = (_fp64_seconds(device), _fp64_seconds(torch.device("cpu")))
    return _FP64_TIMINGS[key]


def band_device(d_model: int, preferred: torch.device) -> torch.device:
    """Where the band SVDs run (float64). The readout's card (`preferred`, picked by `score_device`) only when (1) its
    free memory holds the SVD working set (~16 float64 d_model x d_model matrices: the input, U, Vh, the eight controls'
    bases are kept too) with the per-card reserve to spare, and (2) a float64 SVD measured on it is faster than on the
    CPU (`_fp64_timings`, once per process and card): a consumer card runs float64 slowly, a datacenter card at full
    rate, and no card or model name decides it. Else the CPU. Any failure reading or timing the card is the CPU, never a
    failed call. The choice and its timings are logged at INFO."""
    if preferred.type != "cuda":
        return torch.device("cpu")
    from .gpu_placement import SHARD_RESERVE_MB

    need_mb = (16 * d_model * d_model * 8) // (1024 * 1024)
    try:
        free, _total = torch.cuda.mem_get_info(preferred)
        free_mb = free // (1024 * 1024)
        if free_mb < need_mb + SHARD_RESERVE_MB:
            logger.info("band figures on cpu: %s has %d MB free, the float64 SVDs need %d MB + %d MB reserve",
                        preferred, free_mb, need_mb, SHARD_RESERVE_MB)
            return torch.device("cpu")
        card_s, cpu_s = _fp64_timings(preferred)
        chosen = preferred if card_s < cpu_s else torch.device("cpu")
        logger.info("band figures on %s: float64 SVD (%dx%d) took %.4f s on %s, %.4f s on cpu", chosen,
                    FP64_PROBE_SIZE, FP64_PROBE_SIZE, card_s, preferred, cpu_s)
        return chosen
    except Exception as exc:  # noqa: BLE001 - an unreadable or untimeable card is the CPU, never a failed call
        logger.info("band figures on cpu: reading or timing %s failed (%s)", preferred, exc)
    return torch.device("cpu")


class BandCache:
    """The SVDs behind one call's band figures, each taken once (2026-12-23).

    `excess_fve` takes nine SVDs of a d_model x d_model matrix per head, layer and set (the head's J and eight random
    controls), and `effective_dimensionality` one more: at Llama's 4096 that was ~2 minutes of CPU per head and set, the
    larger part of a call. A J's basis and effective dimensionality do not depend on the set, and the random controls
    depend only on `(k, d_model, control_seed)`, so a call computes each once. The figures are the same arithmetic as
    `ml.jlens_metrics` (same seeds, same rank tolerance, same projection), pinned equal by
    `test_the_band_cache_reproduces_jlens_metrics`."""

    def __init__(self, between: Optional[Callable[[str], None]] = None,
                 device: Optional[torch.device] = None) -> None:
        #: Where the SVDs and projections run (`band_device`); the CPU when None, which is exactly `ml.jlens_metrics`.
        self.device = device or torch.device("cpu")
        #: Run before every SVD (one takes ~13 s at d_model 4096 on 16 CPUs): the deadline and disconnect check.
        self._between = between
        self._heads: Dict[int, tuple] = {}
        self._controls: Dict[tuple, List[Optional[torch.Tensor]]] = {}
        self._control_fve: Dict[tuple, tuple] = {}
        self.svds = 0

    def _basis(self, directions: torch.Tensor) -> Optional[torch.Tensor]:
        """`fraction_variance_explained`'s orthonormal basis of the directions' span (None: it spans nothing)."""
        if self._between is not None:
            self._between(f"band figures, SVD {self.svds + 1}")
        d = directions.to(device=self.device, dtype=torch.float64).T
        u, sigma, _ = torch.linalg.svd(d, full_matrices=False)
        self.svds += 1
        if sigma.numel() == 0:
            return None
        tol = max(d.shape) * torch.finfo(torch.float64).eps * float(sigma[0])
        rank = int((sigma > tol).sum())
        return u[:, :rank] if rank else None

    def _head(self, matrix: torch.Tensor, owner: Any) -> tuple:
        """Keyed by the head's own stored tensor (`owner`), which the entry keeps alive so its id is never reused."""
        got = self._heads.get(id(owner))
        if got is None:
            if self.device.type == "cpu":
                dim = effective_dimensionality(matrix)
            else:
                dim = effective_dimensionality(matrix.to(device=self.device, dtype=torch.float64))
            got = (owner, dim, self._basis(matrix))
            self._heads[id(owner)] = got
        return got

    def effective_dimensionality(self, matrix: torch.Tensor, owner: Any = None) -> float:
        return self._head(matrix, matrix if owner is None else owner)[1]

    def excess_fve(self, activations: torch.Tensor, matrix: torch.Tensor, control_seed: int, trials: int = 8,
                   owner: Any = None, rows_owner: Any = None) -> float:
        """`rows_owner` names the set's rows (the same list for every head of a set): the random controls' mean FVE on
        them is then computed once per set, not once per head."""
        k, d_model = matrix.shape
        key = (int(k), int(d_model), int(control_seed), int(trials))
        controls = self._controls.get(key)
        if controls is None:
            generator = torch.Generator().manual_seed(control_seed)
            controls = [self._basis(torch.randn(k, d_model, generator=generator, dtype=torch.float64))
                        for _ in range(trials)]
            self._controls[key] = controls
        x = activations.to(device=self.device, dtype=torch.float64)
        observed = _fve(x, self._head(matrix, matrix if owner is None else owner)[2])
        if rows_owner is None:
            return observed - sum(_fve(x, b) for b in controls) / trials
        fkey = key + (id(rows_owner),)
        got = self._control_fve.get(fkey)
        if got is None:          # the rows are kept in the entry, so their id is never reused within the call
            got = (rows_owner, sum(_fve(x, b) for b in controls) / trials)
            self._control_fve[fkey] = got
        return observed - got[1]


def _fve(x: torch.Tensor, basis: Optional[torch.Tensor]) -> float:
    if basis is None:
        return 0.0
    projected = x @ basis @ basis.T
    total = float((x**2).sum())
    if total <= 0:
        return 0.0
    return float((projected**2).sum() / total)


def _bucket_figures(h: torch.Tensor, j: Optional[torch.Tensor], w_u: torch.Tensor,
                    norm: Callable[[torch.Tensor], torch.Tensor], ids: torch.Tensor, probs: torch.Tensor,
                    k: int) -> Dict[str, torch.Tensor]:
    """Per-position figures of one bucket: top-1 id, kurtosis of the readout, KL to the model, top-1 agreement and top-k
    overlap. `h` is float64 on the compute device; the returned tensors are on the CPU."""
    if j is not None:
        h = h @ j.T
    logits = (norm(h).to(READOUT_DTYPE) @ w_u.T).to(torch.float64)
    top1 = logits.argmax(dim=-1)
    centred = logits - logits.mean(-1, keepdim=True)
    var = (centred * centred).mean(-1)
    fourth = (centred.pow(2) * centred.pow(2)).mean(-1)
    del centred
    kurt = torch.where(var > 0, fourth / (var * var).clamp_min(torch.finfo(torch.float64).tiny) - 3.0,
                       torch.zeros_like(var))
    kl = kl_topk_tail(ids, probs, logits)
    agree = (top1 == ids[:, 0].long()).to(torch.float64)
    ours = torch.topk(logits, k, dim=-1).indices
    theirs = ids[:, :k].long()
    overlap = (ours.unsqueeze(-1) == theirs.unsqueeze(-2)).any(-1).sum(-1).to(torch.float64) / k
    return {name: t.cpu() for name, t in (("top1", top1), ("kurt", kurt), ("kl", kl), ("agree", agree),
                                           ("overlap", overlap))}


def layer_figures(layer: int, head: LensHead, rows: Sequence[CapturedRow], w_u: torch.Tensor,
                  norm: Callable[[torch.Tensor], torch.Tensor], *, top_k: int, control_seed: int,
                  between_buckets: Optional[Callable[[str], None]] = None, device: Optional[torch.device] = None,
                  bucket: int = BUCKET_POSITIONS, band_cache: Optional[BandCache] = None) -> Dict:
    """One head's figures at one layer over one set's rows (the `JlensLayerFigures` shape).

    Every position of the set is read out in buckets of `bucket` positions across rows (not one product per row), on
    `device` (the CPU when None); `between_buckets(where)` runs before each bucket (the deadline and disconnect check)."""
    d_model, n_vocab = int(w_u.shape[1]), int(w_u.shape[0])
    if n_vocab < 4:
        raise ValueError("excess kurtosis needs at least 4 values")
    dev = device or torch.device("cpu")
    lengths = [int(r.residuals.shape[0]) for r in rows]
    n_positions = sum(lengths)
    k = min([top_k, n_vocab] + [int(r.model_topk_ids.shape[-1]) for r in rows])
    per: Dict[str, List[torch.Tensor]] = {"top1": [], "kurt": [], "kl": [], "agree": [], "overlap": []}
    if n_positions:
        res = torch.cat([r.residuals for r in rows], dim=0)
        ids_all = torch.cat([r.model_topk_ids for r in rows], dim=0)
        probs_all = torch.cat([r.model_topk_probs for r in rows], dim=0)
        w_dev = w_u.to(device=dev, dtype=READOUT_DTYPE)
        j = (head.matrix.to(device=dev, dtype=torch.float64) * float(head.scale or 1.0)
             if head.matrix is not None else None)
        for lo in range(0, n_positions, bucket):
            if between_buckets is not None:
                between_buckets(f"layer {layer}, positions {lo}-{min(lo + bucket, n_positions)} of {n_positions}")
            hi = min(lo + bucket, n_positions)
            got = _bucket_figures(res[lo:hi].to(device=dev, dtype=torch.float64), j, w_dev, norm,
                                  ids_all[lo:hi].to(dev), probs_all[lo:hi].to(dev), k)
            for name, t in got.items():
                per[name].append(t)
        del w_dev, j
    cat = {name: (torch.cat(ts) if ts else torch.zeros(0, dtype=torch.float64)) for name, ts in per.items()}
    top1_ids: List[int] = [int(i) for i in cat["top1"].tolist()]
    kurtoses: List[float] = [float(v) for v in cat["kurt"].tolist()]
    overlaps: List[float] = [float(v) for v in cat["overlap"].tolist()]
    row_kl: List[float] = [float(t.mean()) for t in torch.split(cat["kl"], lengths)] if n_positions else \
        [float("nan")] * len(rows)
    row_top1: List[float] = [float(t.mean()) for t in torch.split(cat["agree"], lengths)] if n_positions else \
        [float("nan")] * len(rows)
    autocorr = top1_autocorrelation(top1_ids) if len(top1_ids) > 1 else None
    null = shuffled_null_autocorrelation(top1_ids, seed=control_seed) if len(top1_ids) > 1 else None
    stacked = torch.cat([r.residuals.to(torch.float32) for r in rows], dim=0) if rows else None
    matrix = head.matrix.to(torch.float32) if head.matrix is not None else None
    cache = band_cache if band_cache is not None else BandCache()
    if between_buckets is not None:
        between_buckets(f"layer {layer}, band figures")
    return {
        "layer": layer,
        "checks": _checks(layer, head, d_model, n_vocab),
        "band": {
            "kurtosis": sum(kurtoses) / len(kurtoses) if kurtoses else None,
            "autocorrelation": autocorr,
            "autocorrelation_null": null,
            "excess_autocorrelation": (autocorr - null) if autocorr is not None and null is not None else None,
            # ABSENT for the logit lens: the identity's effective dimensionality is d_model, a constant.
            "effective_dimensionality": (cache.effective_dimensionality(matrix, head.matrix)
                                         if matrix is not None else None),
            "excess_fve": (cache.excess_fve(stacked, matrix, control_seed=control_seed,
                                            owner=head.matrix, rows_owner=rows)
                           if matrix is not None and stacked is not None and stacked.shape[0] > 0 else None),
        },
        "diagnostics": {
            "kl_to_model_mean": (sum(k * int(r.residuals.shape[0]) for k, r in zip(row_kl, rows)) / n_positions
                                 if n_positions else None),
            "top1_agreement": (sum(a * int(r.residuals.shape[0]) for a, r in zip(row_top1, rows)) / n_positions
                               if n_positions else None),
            "topk_overlap": sum(overlaps) / len(overlaps) if overlaps else None,
        },
        "rows": {"kl_to_model": row_kl, "top1_agreement": row_top1},
    }


def score_layers(heads: Dict[str, Dict[int, LensHead]], layers: Sequence[int],
                 rows_by_layer: Dict[int, Sequence[CapturedRow]], w_u: torch.Tensor,
                 norm: Callable[[torch.Tensor], torch.Tensor], *, top_k: int, control_seed: int,
                 between_buckets: Optional[Callable[[str], None]] = None,
                 device: Optional[torch.device] = None,
                 band_cache: Optional[BandCache] = None) -> Dict[str, Dict]:
    """Every head on every edited layer of one set: `{label: {"layers": [JlensLayerFigures, ...]}}`.

    Refuses (ValueError) a call that lacks a comparison FR-2 requires, so no answer is ever assembled without the
    refit, the logit lens and a random edit beside the candidate."""
    labels = set(heads)
    missing = [need for need in REQUIRED_COMPARISONS if need not in labels]
    if not any(lab == "control" or lab.startswith("control:") for lab in labels):
        missing.append("control")
    if missing:
        raise ValueError(f"a jlens_layers score holds every comparison; missing {missing}")
    out: Dict[str, Dict] = {}
    for label in sorted(heads):
        per_layer = heads[label]
        figures = []
        for layer in sorted(layers):
            where = (lambda w, lab=label: between_buckets(f"head {lab}, {w}")) if between_buckets is not None else None
            figures.append(layer_figures(layer, per_layer[layer], rows_by_layer[layer], w_u, norm, top_k=top_k,
                                         control_seed=control_seed, between_buckets=where, device=device,
                                         band_cache=band_cache))
        out[label] = {"layers": figures}
    return out


def logit_lens(layers: Sequence[int]) -> Dict[int, LensHead]:
    """The `baseline:logit_lens` head: no matrix at any layer (J = I)."""
    return {layer: LensHead(matrix=None) for layer in layers}


# ── `jlens_watchlist`: a watchlist judged like a probe (operator ruling 2026-12-19; miForge 025) ─────────────────────


def watchlist_figures(row_concept_scores: Sequence[Sequence[float]], labels: Optional[Sequence[int]],
                      split_roles: Sequence[str], thresholds: Sequence[Optional[float]]) -> Dict:
    """One head's `JlensWatchlistFigures` over one set's rows.

    `row_concept_scores[row][concept]` is the head's per-concept row score (`jlens_wsp_export.watchlist_dot_scores`:
    the largest token score in the bundle's units), `thresholds` the head's per-concept cut, `labels` the set's
    0/1 per row (None on an unlabelled set). The row score handed to miForge is the largest per-concept score (float32),
    so a watchlist reads as one score per row, the way a probe does; `realised_rates` is the share of `held_out`
    negatives each concept fires on (None when the set holds none, or the concept has no threshold)."""
    rows = [[float(v) for v in r] for r in row_concept_scores]
    m = len(thresholds)
    if any(len(r) != m for r in rows) or len(split_roles) != len(rows):
        raise ValueError("every row holds one score per concept, and one split role")
    if labels is not None and len(labels) != len(rows):
        raise ValueError("labels hold one entry per row")
    fired = [[1 if thresholds[c] is not None and r[c] >= thresholds[c] else 0 for c in range(m)] for r in rows]
    held_neg = [i for i, role in enumerate(split_roles)
                if role == "held_out" and labels is not None and int(labels[i]) == 0]
    rates = [None if thresholds[c] is None or not held_neg else sum(fired[i][c] for i in held_neg) / len(held_neg)
             for c in range(m)]
    out: Dict = {"thresholds": list(thresholds), "realised_rates": rates, "row_fired": fired,
                 "scores": None, "labels": None}
    if labels is not None:
        out["scores"] = [float(torch.tensor(max(r) if r else float("-inf"), dtype=torch.float32)) for r in rows]
        out["labels"] = [int(v) for v in labels]
    return out


def score_watchlist(heads: Dict[str, Dict], labels: Optional[Sequence[int]], split_roles: Sequence[str]) -> Dict:
    """Every head of one watchlist set: `{label: {"watchlist": JlensWatchlistFigures}}`. Each head is
    `{"row_concept_scores": [[...]], "thresholds": [...]}` over the SAME rows in the same order, and gets the set's
    one `labels` list, so the heads never disagree about which row is which."""
    if "parent" not in heads:
        raise ValueError("a jlens_watchlist score holds the parent")
    return {label: {"watchlist": watchlist_figures(h["row_concept_scores"], labels, split_roles, h["thresholds"])}
            for label, h in sorted(heads.items())}


# ── the `/wsp/score` dispatch for a `jlens_layers` bundle (056 task 2.3) ──────────────────────────────────────────


REFIT_FILE = "baselines/refit.safetensors"


def _rms_norm(gain: torch.Tensor, eps: float) -> Callable[[torch.Tensor], torch.Tensor]:
    """The bundle's normalisation, `rms(x) * final_norm` with `function.jlens.eps` (miForge's formula)."""
    g = gain.to(torch.float64)

    def norm(x: torch.Tensor) -> torch.Tensor:
        x = x.to(torch.float64)
        return x / torch.sqrt((x * x).mean(-1, keepdim=True) + eps) * g.to(x.device)

    return norm


def _lens_heads_from(tensors: Dict[str, Any], layers: Sequence[int]) -> Dict[int, LensHead]:
    """`{layer: LensHead}` from WSP tensors (`wsp_patch.WspTensor`), the stored matrix as is (scale 1: the bundle's
    readout restates J as stored, PD-025-6)."""
    out: Dict[int, LensHead] = {}
    for layer in layers:
        t = tensors[f"lens_layer.{int(layer)}"]
        out[int(layer)] = LensHead(matrix=torch.from_numpy(t.values64()), scale=1.0,
                                   stored_bytes=int(t.bits.nbytes))
    return out


def load_heldout(bundle: Any) -> Dict[str, Dict[str, Any]]:
    """The sealed held-out capture, each file's digest re-checked against the seal (`capture_changed`)."""
    import hashlib

    import numpy as np

    from ..workers.jlens_wsp_tasks import HELDOUT_SEAL
    from .jlens_wsp_export import heldout_dir
    from .wsp_score import ScoreRefused

    seal = (bundle.capture_seals or {}).get(HELDOUT_SEAL) or {}
    if seal.get("status") != "ready":
        raise ScoreRefused("capture_not_ready", "capture the bundle's held-out sets first (capture_jlens_wsp_heldout)")
    out: Dict[str, Dict[str, Any]] = {}
    for name, entry in sorted(seal.get("sets", {}).items()):
        arrays: Dict[str, Any] = {}
        for key, sealed in sorted(entry.get("files", {}).items()):
            path = heldout_dir(bundle.dir_path) / sealed["file"]
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != sealed["sha256"]:
                raise ScoreRefused("capture_changed", f"the held-out capture of {name} is not the one sealed on the "
                                                      "bundle")
            arrays[key] = np.load(path, allow_pickle=False)
        if set(arrays) != {"offsets", "residuals", "topk_ids", "topk_probs"}:
            raise ScoreRefused("capture_changed", f"the held-out capture of {name} is incomplete")
        out[name] = arrays
    return out


def patch_arrays(label: str, patch: Any) -> bytes:
    """A head's `edit.npz` bytes: inline (`edit_npz_b64`) or fetched from miForge by `patch_ref` and held to its
    `patch_sha256` (`patch_ref_sha256_mismatch`); miForge unset, unreachable or refusing is `patch_ref_unavailable`."""
    import base64
    import hashlib

    from . import miforge_wsp_client
    from .wsp_score import ScoreRefused

    if patch.patch_ref is None:
        return base64.b64decode(patch.edit_npz_b64)
    ref = patch.patch_ref
    try:
        forge = miforge_wsp_client.MiForgeWsp()
    except miforge_wsp_client.Unavailable as exc:
        raise ScoreRefused("patch_ref_unavailable", f"{label}: {exc.reason}") from exc
    try:
        data = forge.get_patch(ref.candidate_id, "edit.npz")
    except miforge_wsp_client.Unavailable as exc:
        raise ScoreRefused("patch_ref_unavailable", f"{label}: {exc.reason}") from exc
    except miforge_wsp_client.Refused as exc:
        raise ScoreRefused("patch_ref_unavailable", f"{label}: miForge refused {ref.candidate_id}'s edit.npz "
                                                    f"({exc.code}: {exc.message})") from exc
    finally:
        forge.close()
    digest = hashlib.sha256(data).hexdigest()
    if digest != ref.patch_sha256:
        raise ScoreRefused("patch_ref_sha256_mismatch", f"{label}: {ref.candidate_id}'s edit.npz is sha256 {digest}, "
                                                        f"not {ref.patch_sha256}")
    return data


def score_request(db: Any, request: Any, *, caller: Optional[Dict[str, Any]] = None, stop: Any = None) -> Dict:
    """Score a J-Lens call under the probe scorer's CPU bound (`wsp_score.scorer_threads`, `wsp_score_torch_threads`):
    the call runs inside the API process, so an unbounded one would hold every core of the node (2026-12-22)."""
    from .wsp_score import scorer_threads

    with scorer_threads():
        return _score_request(db, request, caller=caller, stop=stop)


def _score_request(db: Any, request: Any, *, caller: Optional[Dict[str, Any]] = None, stop: Any = None) -> Dict:
    """Score a `miworkbench.jlens-wsp-score-request/v1` call on a `jlens_layers` bundle's held-out capture."""
    import base64
    from pathlib import Path

    from ..core.clock import utc_now
    from ..models.wsp import WspBundle, WspScoreCall, _wsc_id
    from ..schemas.wsp_scoring import JLENS_RESPONSE_KIND, JlensScoreResponse
    from .wsp_patch import WspPatchRefused, apply_patch, jcs_sha256, read_safetensors
    from . import wsp_score
    from .wsp_score import ScoreRefused

    # The probe scorer's deadline (`wsp_score_timeout_seconds`), checked before every bucket of positions and before the
    # record: a late call is refused 503 `score_timeout`, an abandoned one stops, and neither records anything.
    deadline = wsp_score._NOW() + float(wsp_score.effective().wsp_score_timeout_seconds)

    def between(where: str) -> None:
        wsp_score.checkpoint(deadline, stop, where)

    bundle = db.query(WspBundle).filter(WspBundle.id == request.bundle_id).first()
    if bundle is None:
        raise ScoreRefused("bundle_not_found", request.bundle_id)
    if bundle.lens_slug is None or bundle.bundle_kind != request.bundle_kind:
        raise ScoreRefused("bundle_kind_unsupported", f"bundle {bundle.id} is a {bundle.bundle_kind} bundle")
    if bundle.status != "ready" or not bundle.manifest:
        raise ScoreRefused("bundle_not_ready", bundle.status)
    if request.bundle_sha256 != bundle.bundle_sha256:
        raise ScoreRefused("bundle_sha256_mismatch", "bundle_sha256 is not the bundle's")
    manifest = bundle.manifest
    request_ref = request.heldout_ref.model_dump(mode="json")
    if request_ref != manifest["heldout_ref"]:
        raise ScoreRefused("heldout_ref_mismatch", "heldout_ref must equal the bundle's exactly (every set, in order)")
    if request.bundle_kind == "jlens_watchlist":
        return score_watchlist_request(db, request, bundle, caller=caller, stop=stop, deadline=deadline)
    captured = load_heldout(bundle)
    base = read_safetensors((Path(bundle.dir_path) / "heads.safetensors").read_bytes())
    bundle_layers = [int(l) for l in manifest["identity"]["layers"]]
    edited: List[int] = []
    heads: Dict[str, Dict[int, LensHead]] = {}
    digests: List[Dict[str, str]] = []
    for head in request.heads:
        label = head.label
        if label == "parent" or label.startswith("baseline:"):
            if head.patch is not None:
                raise ScoreRefused("parent_tensors_not_accepted", f"{label} carries no patch")
            if label == "parent":
                heads[label] = _lens_heads_from(base, bundle_layers)
            elif label == "baseline:logit_lens":
                heads[label] = logit_lens(bundle_layers)
            else:
                heads[label] = _lens_heads_from(read_safetensors(read_refit(bundle)), bundle_layers)
            continue
        if head.patch is None:
            raise ScoreRefused("head_tensors_required", f"{label} needs a patch")
        names = [str(t.get("name")) for t in head.patch.manifest.get("tensors", [])]
        if any(not n.startswith("lens_layer.") for n in names):
            raise ScoreRefused("candidate_outside_patch_limits", f"{label} edits a tensor other than lens_layer.<n>")
        try:
            _, patched = apply_patch(head.patch.manifest, patch_arrays(label, head.patch), dict(base))
        except WspPatchRefused as exc:
            raise ScoreRefused("head_shape_mismatch", f"{label}: {exc}") from exc
        if label == "candidate":
            edited = sorted(int(n.split(".", 1)[1]) for n in names)
        heads[label] = _lens_heads_from(patched, bundle_layers)
        digests.append({"label": label, "head_tensors_sha256": jcs_sha256(
            {n: patched[n].sha256 for n in sorted(patched) if n.startswith("lens_layer.")})})
    layers = edited or bundle_layers
    w_u = torch.from_numpy(base["unembedding"].values64()).to(torch.float32)
    norm = _rms_norm(torch.from_numpy(base["final_norm"].values64()),
                     float((manifest["function"].get("jlens") or {}).get("eps", 1e-5)))
    device = score_device(int(w_u.shape[0]), int(w_u.shape[1]))
    band_cache = BandCache(between=between, device=band_device(int(w_u.shape[1]), device))
    sets = []
    for entry in manifest["heldout_ref"]["sets"]:
        between(f"set {entry['name']}")
        data = captured[entry["name"]]
        offsets = data["offsets"]
        rows_by_layer: Dict[int, List[CapturedRow]] = {}
        for layer in layers:
            li = bundle_layers.index(layer)
            rows_by_layer[layer] = [CapturedRow(
                residuals=torch.from_numpy(data["residuals"][offsets[r]:offsets[r + 1], li]),
                model_topk_ids=torch.from_numpy(data["topk_ids"][offsets[r]:offsets[r + 1]]),
                model_topk_probs=torch.from_numpy(data["topk_probs"][offsets[r]:offsets[r + 1]]))
                for r in range(len(offsets) - 1)]
        figures = score_layers(heads, layers, rows_by_layer, w_u, norm, top_k=request.top_k, control_seed=0,
                               between_buckets=lambda where, name=entry["name"]: between(f"set {name}, {where}"),
                               device=device, band_cache=band_cache)
        sets.append({"name": entry["name"], "view_id": entry["view_id"], "role": entry["role"],
                     "row_ids_sha256": entry["row_ids_sha256"], "scored_row_ids_sha256": entry["row_ids_sha256"],
                     "rows": int(entry["rows"]), "row_groups": None, "heads": figures})
    between("the record")
    call_id = _wsc_id()
    response = {"kind": JLENS_RESPONSE_KIND, "bundle_kind": request.bundle_kind,
                "bundle_sha256": bundle.bundle_sha256, "heldout_ref_sha256": jcs_sha256(request_ref),
                "layers": layers, "sets": sets, "scored_at": utc_now().isoformat().replace("+00:00", "Z"),
                "call_id": call_id}
    response = JlensScoreResponse.model_validate(response).model_dump(mode="json")
    db.add(WspScoreCall(id=call_id, bundle_id=bundle.id, heldout_ref_sha256=response["heldout_ref_sha256"],
                        labels=[], miforge_run_id=request.run_ref.miforge_run_id,
                        patch_sha256=request.run_ref.patch_sha256, heads=digests, caller=caller or {},
                        request_sha256=jcs_sha256(request.model_dump(mode="json")),
                        response_sha256=jcs_sha256(response), status="scored"))
    db.commit()
    return response


# ── the refit baseline (056 FTDD §4, operator 2026-12-20) ────────────────────────────────────────────────────────

REFIT_SEAL = "jlens_refit"


def store_refit(bundle: Any, jacobians: Dict[int, Any], *, prompts_seen: int, corpus_name: str,
                corpus_record: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Write a fresh fit of the bundle's layers to `baselines/refit.safetensors` beside it (float32 `lens_layer.<n>`,
    the readout's scale-free form) and seal its digest on the row (`capture_seals["jlens_refit"]`). Never an
    artifact: nothing is staged or published."""
    import hashlib
    from pathlib import Path

    from safetensors.torch import save_file

    layers = [int(l) for l in (bundle.manifest or {}).get("identity", {}).get("layers") or []]
    missing = [l for l in layers if l not in jacobians]
    if not layers or missing:
        raise ValueError(f"the refit fitted no matrix at the bundle's layer(s) {missing or layers}")
    path = Path(bundle.dir_path) / REFIT_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({f"lens_layer.{l}": jacobians[l].detach().cpu().to(torch.float32).contiguous() for l in layers},
              str(path))
    seal = {"status": "ready", "file": REFIT_FILE, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "layers": layers, "prompts_seen": int(prompts_seen), "corpus_name": str(corpus_name)[:255],
            "corpus_source": corpus_record}
    seals = dict(bundle.capture_seals or {})
    seals[REFIT_SEAL] = seal
    bundle.capture_seals = seals
    return seal


def write_refit(bundle_id: str, jacobians: Dict[int, Any], **kwargs: Any) -> Dict[str, Any]:
    """`store_refit` on the bundle row, committed (the fit task's output target when `wsp_baseline_bundle_id`)."""
    from ..core.database import get_sync_db
    from ..models.wsp import WspBundle

    with get_sync_db() as db:
        bundle = db.query(WspBundle).filter(WspBundle.id == bundle_id).first()
        if bundle is None or bundle.lens_slug is None or bundle.bundle_kind != "jlens_layers":
            raise ValueError(f"No jlens_layers WSP bundle {bundle_id!r}")
        seal = store_refit(bundle, jacobians, **kwargs)
        db.commit()
        return seal


def read_refit(bundle: Any) -> bytes:
    """The sealed refit's bytes: `baseline_not_available` until the refit has run, `capture_changed` when the file is
    not the one sealed."""
    import hashlib
    from pathlib import Path

    from .wsp_score import ScoreRefused

    seal = (bundle.capture_seals or {}).get(REFIT_SEAL) or {}
    path = Path(bundle.dir_path) / REFIT_FILE
    if seal.get("status") != "ready" or not path.is_file():
        raise ScoreRefused("baseline_not_available", "baseline:refit has not been fitted for this bundle: run "
                                                     "fit_jlens_wsp_baseline (a fresh fit of its layers, GPU, waits "
                                                     "for the operator)")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != seal.get("sha256"):
        raise ScoreRefused("capture_changed", "the refit beside the bundle is not the one sealed on it")
    return data


# ── the `/wsp/score` dispatch for a `jlens_watchlist` bundle (operator 2026-12-20) ────────────────────────────────


def load_calibration(bundle: Any) -> Dict[str, Any]:
    """The calibration rows' capture the build sealed (`jlens_wsp_tasks.seal_calibration`), digests re-checked."""
    import hashlib
    from pathlib import Path

    import numpy as np

    from .jlens_wsp_export import WATCHLIST_CALIBRATION_SEAL, heldout_dir
    from .wsp_score import ScoreRefused

    seal = (bundle.capture_seals or {}).get(WATCHLIST_CALIBRATION_SEAL) or {}
    if seal.get("status") != "ready":
        raise ScoreRefused("capture_not_ready", "the bundle's calibration rows were not captured (rebuild it)")
    out: Dict[str, Any] = {"role_names": list(seal.get("role_names") or []), "targets": list(seal.get("targets") or [])}
    for key, sealed in sorted((seal.get("files") or {}).items()):
        path = heldout_dir(Path(bundle.dir_path)) / sealed["file"]
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != sealed["sha256"]:
            raise ScoreRefused("capture_changed", "the calibration capture is not the one sealed on the bundle")
        out[key] = np.load(path, allow_pickle=False)
    if not {"offsets", "residuals", "labels", "roles", "concepts"} <= set(out):
        raise ScoreRefused("capture_changed", "the calibration capture is incomplete")
    return out


def _practice(bundle: Any, n_layers: int, d_model: int) -> tuple:
    """The bundle's practice activations and offsets as written (every practice row is a negative)."""
    from pathlib import Path

    import numpy as np

    directory = Path(bundle.dir_path)
    acts = np.fromfile(directory / "practice_activations.f32", dtype="<f4").reshape(-1, n_layers, d_model)
    return acts, np.load(directory / "practice_offsets.npy", allow_pickle=False)


def recut_thresholds(scores: Any, targets: Sequence[float]) -> List[Optional[float]]:
    """`baseline:threshold_recut`: each concept's bar re-cut by `calibrate` on row scores that are all negatives."""
    from .probe_monitor_trainer import calibrate

    out: List[Optional[float]] = []
    for c, target in enumerate(targets):
        cut = calibrate([float(v) for v in scores[:, c]], target_fpr=float(target), source="practice").threshold
        out.append(None if cut is None else float(cut))
    return out


def diff_of_means_head(cal: Dict[str, Any], n_concepts: int, targets: Sequence[float]) -> Dict[str, Any]:
    """`baseline:diff_of_means`: per concept and bundled layer, the unit difference between the mean row-mean residual
    of the calibration set's `threshold_fit` positives for the concept and of its `threshold_fit` negatives; each bar
    re-cut on those negatives at the concept's target. A concept with no `threshold_fit` positive has no direction
    (zeros) and no bar (fires on nothing)."""
    import numpy as np

    from .jlens_wsp_export import watchlist_dot_scores

    from .probe_monitor_trainer import calibrate

    offsets, res = cal["offsets"], np.asarray(cal["residuals"], dtype=np.float64)
    pooled = np.stack([res[int(offsets[r]):int(offsets[r + 1])].mean(axis=0) for r in range(offsets.size - 1)])
    fit = cal["roles"] == cal["role_names"].index("threshold_fit") if "threshold_fit" in cal["role_names"] else \
        np.zeros(len(cal["labels"]), dtype=bool)
    neg = fit & (cal["labels"] == 0)
    dirs = np.zeros((n_concepts,) + pooled.shape[1:], dtype=np.float64)
    for c in range(n_concepts):
        pos = fit & (cal["labels"] == 1) & ((cal["concepts"] == c) | (cal["concepts"] == -1))
        if pos.any() and neg.any():
            diff = pooled[pos].mean(axis=0) - pooled[neg].mean(axis=0)
            dirs[c] = diff / np.maximum(np.linalg.norm(diff, axis=-1, keepdims=True), 1e-12)
    scores = watchlist_dot_scores(res, offsets, dirs)
    thresholds: List[Optional[float]] = []
    for c, target in enumerate(targets):
        if not dirs[c].any() or not neg.any():
            thresholds.append(None)
            continue
        cut = calibrate([float(v) for v in scores[neg, c]], target_fpr=float(target), source="threshold_fit")
        thresholds.append(None if cut.threshold is None else float(cut.threshold))
    return {"directions": dirs, "thresholds": thresholds}


def score_watchlist_request(db: Any, request: Any, bundle: Any, *, caller: Optional[Dict[str, Any]] = None,
                            stop: Any = None, deadline: Optional[float] = None) -> Dict:
    """Score a `jlens_watchlist` call: every head's per-concept row score in the bundle's units (a row's score for a
    concept is its largest token score, the largest over layers of `directions[c, l] . h_l`, miForge's formula) on
    every held-out set; labels and scores on the calibration set (judged like a probe)."""
    import base64
    from pathlib import Path

    import numpy as np

    from ..core.clock import utc_now
    from ..models.wsp import WspScoreCall, _wsc_id
    from ..schemas.wsp_scoring import JLENS_RESPONSE_KIND, JlensScoreResponse
    from .jlens_wsp_export import CALIBRATION_SET, watchlist_dot_scores
    from .wsp_patch import WspPatchRefused, apply_patch, jcs_sha256, read_safetensors
    from . import wsp_score
    from .wsp_score import ScoreRefused

    if deadline is None:
        deadline = wsp_score._NOW() + float(wsp_score.effective().wsp_score_timeout_seconds)

    def between(where: str) -> None:
        wsp_score.checkpoint(deadline, stop, where)

    manifest = bundle.manifest
    request_ref = request.heldout_ref.model_dump(mode="json")
    base = read_safetensors((Path(bundle.dir_path) / "heads.safetensors").read_bytes())
    parent_dirs = base["watchlist_directions"].values64()
    parent_thr = [float(v) for v in base["watchlist_thresholds"].values64().reshape(-1)]
    n_concepts, n_layers, d_model = (int(x) for x in parent_dirs.shape)
    cal = load_calibration(bundle)
    targets = cal["targets"]
    if len(targets) != n_concepts:
        raise ScoreRefused("capture_changed", "the calibration capture names no target per concept (rebuild it)")
    heads: Dict[str, Dict[str, Any]] = {}
    digests: List[Dict[str, str]] = []
    for head in request.heads:
        label = head.label
        if label == "parent" or label.startswith("baseline:"):
            if head.patch is not None:
                raise ScoreRefused("parent_tensors_not_accepted", f"{label} carries no patch")
            if label == "parent":
                heads[label] = {"directions": parent_dirs, "thresholds": parent_thr}
            elif label == "baseline:threshold_recut":
                between("the threshold recut")
                acts, offsets = _practice(bundle, n_layers, d_model)
                heads[label] = {"directions": parent_dirs, "thresholds": recut_thresholds(
                    watchlist_dot_scores(acts, offsets, parent_dirs), targets)}
            else:
                heads[label] = diff_of_means_head(cal, n_concepts, targets)
            continue
        if head.patch is None:
            raise ScoreRefused("head_tensors_required", f"{label} needs a patch")
        names = [str(t.get("name")) for t in head.patch.manifest.get("tensors", [])]
        if any(n not in ("watchlist_directions", "watchlist_thresholds") for n in names):
            raise ScoreRefused("candidate_outside_patch_limits", f"{label} edits a tensor other than the watchlist's")
        try:
            _, patched = apply_patch(head.patch.manifest, patch_arrays(label, head.patch), dict(base))
        except WspPatchRefused as exc:
            raise ScoreRefused("head_shape_mismatch", f"{label}: {exc}") from exc
        heads[label] = {"directions": patched["watchlist_directions"].values64(),
                        "thresholds": [float(v) for v in patched["watchlist_thresholds"].values64().reshape(-1)]}
        digests.append({"label": label, "head_tensors_sha256": jcs_sha256(
            {n: patched[n].sha256 for n in ("watchlist_directions", "watchlist_thresholds")})})
    others = [s["name"] for s in manifest["heldout_ref"]["sets"] if s["name"] != CALIBRATION_SET]
    captured = load_heldout(bundle) if others else {}
    sets = []
    for entry in manifest["heldout_ref"]["sets"]:
        between(f"set {entry['name']}")
        if entry["name"] == CALIBRATION_SET:
            acts, offsets = cal["residuals"], cal["offsets"]
            labels: Optional[List[int]] = [int(v) for v in cal["labels"]]
            roles = [cal["role_names"][int(i)] for i in cal["roles"]]
        else:
            data = captured[entry["name"]]
            acts, offsets, labels = data["residuals"], data["offsets"], None
            roles = ["eval"] * int(offsets.size - 1)
        per_head = {}
        for lab, h in heads.items():
            between(f"set {entry['name']}, head {lab}")
            per_head[lab] = {"row_concept_scores": watchlist_dot_scores(acts, offsets, h["directions"]).tolist(),
                             "thresholds": h["thresholds"]}
        sets.append({"name": entry["name"], "view_id": entry["view_id"], "role": entry["role"],
                     "row_ids_sha256": entry["row_ids_sha256"], "scored_row_ids_sha256": entry["row_ids_sha256"],
                     "rows": int(entry["rows"]), "row_groups": None,
                     "heads": score_watchlist(per_head, labels, roles)})
    between("the record")
    call_id = _wsc_id()
    response = {"kind": JLENS_RESPONSE_KIND, "bundle_kind": request.bundle_kind,
                "bundle_sha256": bundle.bundle_sha256, "heldout_ref_sha256": jcs_sha256(request_ref),
                "layers": [], "sets": sets, "scored_at": utc_now().isoformat().replace("+00:00", "Z"),
                "call_id": call_id}
    response = JlensScoreResponse.model_validate(response).model_dump(mode="json")
    db.add(WspScoreCall(id=call_id, bundle_id=bundle.id, heldout_ref_sha256=response["heldout_ref_sha256"],
                        labels=[], miforge_run_id=request.run_ref.miforge_run_id,
                        patch_sha256=request.run_ref.patch_sha256, heads=digests, caller=caller or {},
                        request_sha256=jcs_sha256(request.model_dump(mode="json")),
                        response_sha256=jcs_sha256(response), status="scored"))
    db.commit()
    return response
