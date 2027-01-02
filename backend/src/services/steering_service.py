"""
Steering Service for feature-based model steering.

This module provides the core steering functionality:
1. Loading and managing SAE models for steering
2. Registering forward hooks on transformer layers
3. Modifying activations based on feature strengths
4. Generating steered and unsteered text
5. Computing evaluation metrics (perplexity, coherence, behavioral score)

CRITICAL: This module includes signal handlers and atexit handlers to ensure
GPU memory is properly cleaned up even on abnormal process termination.
"""

import asyncio
import atexit
import gc
import logging
import math
import os
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Callable
from uuid import uuid4

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
)

from ..core.config import settings
from ..ml.sparse_autoencoder import SparseAutoencoder
from ..ml.native_dtype import attach_load_dtype
from ..ml.community_format import (
    load_sae_auto_detect,
    CommunityStandardConfig,
)
from ..schemas.steering import (
    SelectedFeature,
    SteeringComparisonRequest,
    SteeringComparisonResponse,
    GenerationParams,
    AdvancedGenerationParams,
    GenerationMetrics,
    SteeredOutput,
    UnsteeredOutput,
    MultiStrengthResult,
    SteeredOutputMulti,
    SteeringStrengthSweepRequest,
    StrengthSweepResponse,
    StrengthSweepResult,
    CombinedSteeringRequest,
    CombinedSteeringResponse,
    CombinedFeatureApplied,
    ControlArmOutput,
)
from ..core.clock import utc_now
from . import steering_scope
from ..ml.model_devices import (
    detach_dispatch_hooks,
    empty_cache_on,
    input_device,
    module_device,
    off_gpu_modules,
)
from .gpu_placement import (
    AUTO,
    SHARD_RESERVE_MB,
    GpuRequest,
    Placement,
    is_all,
    is_auto,
    list_cards,
    normalise_uuid,
    place_job,
    resolve_request,
)

logger = logging.getLogger(__name__)

#: The free memory a card must have before a steering model load is attempted.
#: This was a post-hoc check against "the current device"; it is now the
#: requirement handed to gpu_placement, so Auto skips a card that cannot take
#: the model and a named card without it is refused with the figures.
MIN_FREE_MB_FOR_MODEL_LOAD = 2000


# Model architectures whose KV cache is incompatible with steering forward hooks
# and must therefore generate with use_cache=False. Matched (substring) against
# the model's `model_type` and `architectures`. Gemma-2 uses a hybrid
# sliding-window cache that breaks under hooks; every other architecture keeps
# the cache (verified token-identical on LFM2, ~10-15x faster). Extend this list
# if another hybrid-cache model is found to need it.
_CACHE_INCOMPATIBLE_MARKERS: tuple[str, ...] = ("gemma2", "gemma_2", "gemma-2")


# =============================================================================
# GPU CLEANUP ON ABNORMAL EXIT
# =============================================================================
# These handlers ensure GPU memory is freed even when the process is killed
# by a signal or exits abnormally. Without these, zombie processes can hold
# GPU memory indefinitely.


def _emergency_gpu_cleanup():
    """
    Emergency GPU cleanup called on process exit or signal.

    This is a last-resort cleanup that runs independently of any service instance.
    It clears ALL GPU caches across all available GPUs.
    """
    try:
        logger.warning("[Emergency GPU Cleanup] Running emergency GPU cleanup...")
        gc.collect()

        # Only a process that initialised CUDA has anything to release, and
        # only on the cards steering placed work on: a synchronize on any other
        # card would CREATE a context there on the way out.
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            devices = _steering_service.cuda_devices() if _steering_service is not None else []
            for device in devices:
                try:
                    with torch.cuda.device(device):
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize(device)
                except Exception as e:
                    logger.warning(f"[Emergency GPU Cleanup] {device} cleanup error: {e}")
            logger.warning(f"[Emergency GPU Cleanup] Cleared cache on {len(devices)} GPU(s)")

        gc.collect()
    except Exception as e:
        # Last resort - try to at least log the error
        try:
            logger.error(f"[Emergency GPU Cleanup] Failed: {e}")
        except Exception:
            pass  # If logging fails, silently ignore


def _signal_handler(signum, frame):
    """
    Signal handler for SIGTERM and SIGINT.

    Runs emergency GPU cleanup before allowing the process to terminate.

    COOPERATIVE when a steering task is executing: raising SystemExit inside
    a running task (the self-exit SIGTERM landing after the next task already
    started) crashed celery's solo pool with the unrecoverable "cannot unpack
    non-iterable ExceptionInfo" TypeError and stranded the in-flight message.
    Instead we defer: mark shutdown_deferred and return; task_postrun in
    steering_tasks.py completes the shutdown once the task has finished.
    """
    sig_name = signal.Signals(signum).name if hasattr(signal, 'Signals') else str(signum)

    try:
        from ..workers import steering_worker_state as worker_state
    except Exception:
        worker_state = None

    if worker_state is not None and worker_state.busy_task_id is not None:
        worker_state.shutdown_deferred = True
        logger.warning(
            f"[Signal Handler] Received {sig_name} mid-task "
            f"{worker_state.busy_task_id} — deferring shutdown to task end"
        )
        return

    logger.warning(f"[Signal Handler] Received {sig_name}, running GPU cleanup...")
    _emergency_gpu_cleanup()

    # Re-raise the signal to allow default handling (process termination)
    # Reset to default handler to avoid infinite loop
    signal.signal(signum, signal.SIG_DFL)
    raise SystemExit(128 + signum)


# Register signal handlers
# Note: These may not work in all contexts (e.g., inside async loops)
# but provide an extra layer of protection
try:
    signal.signal(signal.SIGTERM, _signal_handler)
    signal.signal(signal.SIGINT, _signal_handler)
    logger.info("[Signal Handler] Registered SIGTERM and SIGINT handlers for GPU cleanup")
except Exception as e:
    logger.warning(f"[Signal Handler] Could not register signal handlers: {e}")

# Register atexit handler
# This runs on normal exit, sys.exit(), and unhandled exceptions
atexit.register(_emergency_gpu_cleanup)
logger.info("[atexit] Registered emergency GPU cleanup on exit")


# =============================================================================
# GENERATION WATCHDOG
# =============================================================================
# Monitors generation time and forcefully terminates if stuck
# This prevents zombie processes from holding GPU memory


def resolve_sampling(gen_kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """A temperature of 0 means greedy decoding, so it turns sampling off.

    The schema accepts ``temperature`` from 0, and sampling was always on, so a
    request at temperature 0 reached ``model.generate`` as ``do_sample=True,
    temperature=0.0``. transformers 4 warned about that; transformers 5 refuses it,
    so every steering request at temperature 0 failed. Greedy decoding ignores the
    sampling knobs, which are dropped so transformers does not warn about them.
    """
    temperature = gen_kwargs.get("temperature")
    if gen_kwargs.get("do_sample") and temperature is not None and temperature <= 0:
        resolved = dict(gen_kwargs)
        resolved["do_sample"] = False
        for knob in ("temperature", "top_p", "top_k"):
            resolved.pop(knob, None)
        return resolved
    return gen_kwargs

class GenerationWatchdog:
    """
    Watchdog that monitors generation time and forcefully terminates if stuck.

    When model.generate() hangs (common with certain model/hook combinations),
    the async timeout can't interrupt the blocking call. This watchdog runs in
    a separate thread and will forcefully terminate the process if generation
    exceeds the hard timeout.

    This is aggressive but necessary to prevent zombie processes from holding
    GPU memory indefinitely.
    """

    def __init__(
        self,
        hard_timeout: float = 90.0,
        timeout_source: Optional[Callable[[Optional[int]], float]] = None,
    ):
        """
        Initialize watchdog.

        Args:
            hard_timeout: Seconds before forceful termination (default 90s)
            timeout_source: When given, called at every `start_generation()` to re-read the
                hard timeout for that generation's max_new_tokens (Feature 036; scaled by tokens
                2026-12-05): the steering timeout is an operator runtime setting,
                and a watchdog built once per process would otherwise keep the value it was built
                with. A generation already running keeps the timeout it started with.
        """
        self.hard_timeout = hard_timeout
        self._timeout_source = timeout_source
        self._generation_start: Optional[float] = None
        self._generation_active = False
        self._lock = threading.Lock()
        self._watchdog_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

    def start_generation(self, max_new_tokens: Optional[int] = None):
        """Mark that generation has started; the timeout scales with its ``max_new_tokens``."""
        if self._timeout_source is not None:
            try:
                timeout = float(self._timeout_source(max_new_tokens))
            except Exception:  # noqa: BLE001 - keep the last good timeout rather than none
                logger.warning("[Watchdog] Could not re-read the steering timeout; keeping %ss",
                               self.hard_timeout, exc_info=True)
            else:
                with self._lock:
                    self.hard_timeout = timeout
        with self._lock:
            self._generation_start = time.time()
            self._generation_active = True
            logger.debug(f"[Watchdog] Generation started, timeout in {self.hard_timeout}s")

    def end_generation(self):
        """Mark that generation has completed."""
        with self._lock:
            elapsed = time.time() - self._generation_start if self._generation_start else 0
            self._generation_active = False
            self._generation_start = None
            logger.debug(f"[Watchdog] Generation completed in {elapsed:.1f}s")

    def _watchdog_loop(self):
        """Watchdog thread loop - monitors for stuck generations."""
        while not self._stop_event.wait(timeout=5.0):  # Check every 5 seconds
            with self._lock:
                if self._generation_active and self._generation_start:
                    elapsed = time.time() - self._generation_start
                    if elapsed > self.hard_timeout:
                        logger.error(
                            f"[Watchdog] Generation exceeded hard timeout ({elapsed:.1f}s > {self.hard_timeout}s). "
                            f"Forcefully terminating to prevent zombie process."
                        )
                        # Clean up GPU first
                        try:
                            _emergency_gpu_cleanup()
                        except Exception:
                            pass
                        # Forcefully terminate - let supervisor restart
                        logger.error("[Watchdog] Calling os._exit(1) to terminate process")
                        os._exit(1)
                    elif elapsed > self.hard_timeout * 0.75:
                        logger.warning(
                            f"[Watchdog] Generation taking long ({elapsed:.1f}s), "
                            f"will terminate at {self.hard_timeout}s"
                        )

    def start(self):
        """Start the watchdog thread."""
        if self._watchdog_thread is None or not self._watchdog_thread.is_alive():
            self._stop_event.clear()
            self._watchdog_thread = threading.Thread(
                target=self._watchdog_loop,
                daemon=True,
                name="SteeringWatchdog"
            )
            self._watchdog_thread.start()
            logger.info(f"[Watchdog] Started with {self.hard_timeout}s hard timeout")

    def stop(self):
        """Stop the watchdog thread."""
        self._stop_event.set()
        if self._watchdog_thread:
            self._watchdog_thread.join(timeout=2.0)
            logger.info("[Watchdog] Stopped")


# Global watchdog instance
_generation_watchdog: Optional[GenerationWatchdog] = None


def _watchdog_timeout(max_new_tokens: Optional[int] = None) -> float:
    """The watchdog's hard timeout for one generation: the steering timeout in force, plus the
    per-token budget for that generation's ``max_new_tokens``, plus 30 seconds
    (services/steering_budget.py, 2026-12-05). Before, it was base + 30 whatever the token count, so
    a long-token generation was killed mid-run."""
    from .steering_budget import watchdog_timeout_seconds

    return watchdog_timeout_seconds(max_new_tokens)


def get_generation_watchdog() -> GenerationWatchdog:
    """Get or create the global generation watchdog."""
    global _generation_watchdog
    if _generation_watchdog is None:
        # Steering timeout as base, plus 30 seconds before the hard kill. Re-read at every
        # generation through the override layer (Feature 036; refreshed at task_prerun).
        _generation_watchdog = GenerationWatchdog(
            hard_timeout=_watchdog_timeout(), timeout_source=_watchdog_timeout
        )
        _generation_watchdog.start()
    return _generation_watchdog


class SteeringHookError(RuntimeError):
    """The service hook could not steer (width mismatch, missing decoder, bad index): the generation fails
    instead of returning unsteered text labelled steered (057 FR-057.23, X47)."""


@dataclass
class FeatureSteeringConfig:
    """Configuration for a single feature's steering."""

    feature_idx: int
    layer: int
    strength: float  # Raw steering coefficient (matches Neuronpedia)
    label: Optional[str] = None
    color: str = "teal"
    # Feature 015: the SAE that steers THIS feature (its own layer's SAE). None
    # in every single-SAE flow, which routes through the request-level SAE.
    sae_id: Optional[str] = None

    @property
    def multiplier(self) -> float:
        """
        Convert strength to activation multiplier.

        Neuronpedia-compatible calibration:
        The strength value IS the raw coefficient used in the formula:
            activations += coefficient * steering_vector

        Examples:
            0 -> no change
            0.07 -> very subtle effect
            1 -> add 1x the feature direction
            80 -> strong effect (80x the feature direction)
            -1 -> subtract 1x the feature direction (suppression)

        This matches Neuronpedia's steering interface exactly.
        """
        return 1 + self.strength


def resolve_decoder_weight(sae_model) -> Optional["torch.Tensor"]:
    """
    Resolve an SAE's decoder weight matrix as [d_model, d_sae].

    Single source of truth for decoder orientation across the steering hook and
    the cluster-allocation service (Feature 013) — the gain computation must see
    exactly the directions the hook will inject.
    """
    if hasattr(sae_model, 'tied_weights') and sae_model.tied_weights:
        # Tied weights: decoder = encoder.weight.T
        return sae_model.encoder.weight.t()  # [d_model, d_sae]
    if hasattr(sae_model, 'decoder_weight') and not isinstance(getattr(sae_model, 'decoder', None), nn.Linear):
        # JumpReLUSAE: decoder_weight property returns [d_model, d_sae]
        return sae_model.decoder_weight
    if hasattr(sae_model, 'decoder') and sae_model.decoder is not None:
        if hasattr(sae_model.decoder, 'weight'):
            return sae_model.decoder.weight  # [d_model, d_sae]
    return None


def resolve_encoder_weight(sae_model) -> Optional["torch.Tensor"]:
    """
    Resolve an SAE's encoder weight matrix as [d_sae, d_model].

    Companion to resolve_decoder_weight — the single orientation source for
    the cross-layer weight prior (IDL-32: cos(W_dec(Li)[:,i], W_enc(Lj)[j,:]))
    and Feature 015's hazard detection. Handles the same format families:
    tied weights, JumpReLU encoder_weight property, and nn.Linear encoders
    (whose .weight is already [d_sae, d_model] by torch convention).
    """
    if hasattr(sae_model, 'tied_weights') and sae_model.tied_weights:
        return sae_model.encoder.weight  # [d_sae, d_model] (Linear convention)
    if hasattr(sae_model, 'encoder_weight') and not isinstance(getattr(sae_model, 'encoder', None), nn.Linear):
        # Defensive branch: no current SAE class defines encoder_weight (JumpReLU
        # resolves via the encoder-compat property below). If a future format adds
        # one, VERIFY its orientation is [d_sae, d_model] before trusting it here.
        return sae_model.encoder_weight
    if hasattr(sae_model, 'encoder') and sae_model.encoder is not None:
        if hasattr(sae_model.encoder, 'weight'):
            return sae_model.encoder.weight  # [d_sae, d_model]
    return None


def load_sae_weights_cpu(sae_path, *, d_model=None, n_features=None,
                         architecture=None):
    """Load JUST the decoder+encoder weight tensors on CPU — for the
    read-only cluster-allocation math (gain G + hazard weight prior). Does NOT
    touch the GPU or the steering-service SAE cache (015 R1 QA-1: the
    allocation endpoint used to force-resident-load N full SAEs onto the 24 GB
    card on a 'read-only' click). Returns (decoder[d_model,d_sae],
    encoder[d_sae,d_model]) or (None, None) on failure."""
    from ..ml.sparse_autoencoder import create_sae

    state_dict, config, _fmt = load_sae_auto_detect(sae_path, device="cpu")
    if config is not None:
        d_in, d_sae = config.d_in, config.d_sae
        arch = config.architecture or "standard"
        normalize = config.normalize_activations or "none"
    else:
        enc = state_dict.get("encoder.weight")
        if enc is not None:
            d_sae, d_in = enc.shape
        else:
            d_in, d_sae = (d_model or 768), (n_features or 8192)
        arch = architecture or "standard"
        normalize = "constant_norm_rescale"
    sae = create_sae(architecture_type=arch, hidden_dim=d_in, latent_dim=d_sae,
                     l1_alpha=0.001, normalize_activations=normalize)
    # STRICT load (matches load_sae): a key mismatch would otherwise leave the
    # decoder at its random init and produce GARBAGE G/prior silently (R2). A
    # mismatch raises → the endpoint's try/except degrades to approximate-G,
    # which is honest, rather than a plausible-looking wrong number.
    missing, unexpected = sae.load_state_dict(state_dict, strict=False)
    # A key-name mismatch (wrong arch class) leaves a weight at its RANDOM INIT
    # while keeping the right SHAPE — so a shape check alone passes on garbage.
    # Reject when ANY weight-bearing param didn't load (missing_keys), which is
    # the actual signal of an arch/format mismatch → the endpoint degrades to
    # approximate-G rather than trusting init noise (R3).
    weighty_missing = [k for k in missing if k.endswith((".weight", "_weight"))
                       or k in ("W_enc", "W_dec")]
    dw = resolve_decoder_weight(sae)
    ew = resolve_encoder_weight(sae)
    if weighty_missing or dw is None or ew is None \
            or dw.shape[0] != d_in or ew.shape[1] != d_in:
        raise ValueError(
            f"SAE weights failed to load cleanly (missing={weighty_missing[:3]}, "
            f"unexpected={list(unexpected)[:3]}) — refusing garbage decoder/encoder")
    sae.eval()  # CPU, fp32 — never .to(cuda), never .half()
    return dw.detach(), ew.detach()


def build_steering_sae(sae_path, *, layer=None, d_model=None, n_features=None, architecture=None,
                       sae_id=None, top_k=None, normalize_activations=None):
    """Read an SAE from disk and build it for steering, on the CPU in fp32 (057 FR-057.8; FTASKS 5.3).

    Returns ``(sae, config, layer, d_in, d_sae)``. Construction goes through ``sae_loading.build_loaded_sae``: the cfg's
    architecture, normalisation and TopK k (or, with no cfg, the row's), and a strict load. Before 057 this built
    TopK with ``create_sae``'s default k = 64.

    READ ON THE CPU (review round 3): read onto the card, the fp32 state dict and the fp32 module built from it sat
    there together before the half().
    """
    from .sae_loading import build_loaded_sae

    state_dict, config, format_type = load_sae_auto_detect(sae_path, device="cpu")
    logger.info(f"SAE format detected: {format_type}")
    if config is not None:
        d_in, d_sae = config.d_in, config.d_sae
        # B11: the Gemma Scope and SAELens loaders invent ``blocks.0.hook_resid_post`` for a file recording no
        # layer, and mark it; an assumed layer is ignored in favour of the database row's, and when that is NULL
        # too the SAE is refused rather than steered somewhere it was never trained (review R3-B, R3B-11/B11).
        if (config.extra_metadata or {}).get("hook_point_assumed"):
            from .sae_hook_support import refuse_unrecorded_layer

            refuse_unrecorded_layer(layer, "Steering", sae_id)
            sae_layer = layer
        else:
            sae_layer = config.hook_point_layer
    else:
        encoder_weight = state_dict.get("encoder.weight")  # [d_sae, d_in] in the miWorkbench format
        if encoder_weight is not None:
            d_sae, d_in = encoder_weight.shape
        else:
            d_in, d_sae = d_model or 768, n_features or 8192
        # ``layer or 0`` steered layer 0 for an SAE recording no layer (review R3-B, R3B-11).
        from .sae_hook_support import refuse_unrecorded_layer

        refuse_unrecorded_layer(layer, "Steering", sae_id)
        sae_layer = layer
    logger.info(f"Building SAE for steering: d_in={d_in}, d_sae={d_sae}, layer={sae_layer}")
    sae = build_loaded_sae(config, state_dict, device=None, hidden_dim=int(d_in), latent_dim=int(d_sae),
                           architecture=architecture, top_k=top_k,
                           # With no cfg: the row's recorded normalisation (``sae_loading.recorded_build_args``,
                           # threaded through ``SaeMeta``), else constant_norm_rescale, miWorkbench's training default.
                           normalize_activations=None if config is not None
                           else (normalize_activations or "constant_norm_rescale"))
    return sae, config, sae_layer, int(d_in), int(d_sae)


@dataclass
class LoadedSAE:
    """Container for a loaded SAE model and its metadata."""

    model: SparseAutoencoder
    config: Optional[CommunityStandardConfig]
    layer: int
    d_in: int
    d_sae: int
    device: str


#: Bytes a steering SAE holds per value on a GPU: `load_sae` halves it there.
STEERING_SAE_BYTES_PER_VALUE = 2


def request_sae_mb(
    request_sae_id: Optional[str],
    d_model: Optional[int],
    n_features: Optional[int],
    feature_sae_ids: "List[Optional[str]]" = (),
    sae_meta_map: "Optional[Dict[str, SaeMeta]]" = None,
) -> float:
    """MB of every distinct SAE a steering request loads beside its model, for placement.

    Known before any SAE is loaded — placement comes first — from the request's
    metadata: the request-level SAE's ``d_model``/``n_features``, and each other
    referenced SAE's :class:`SaeMeta`. Sized as ``circuit_gpu.circuit_required_mb``
    sizes calibration's SAEs (encoder and decoder, plus biases here), at steering's
    fp16. Each distinct SAE once: one object serves every feature that names it.
    An SAE whose dimensions are unknown counts nothing.
    """
    from .base_model_budget import sae_weights_mb

    dims: Dict[str, Tuple[Optional[int], Optional[int]]] = {}
    for sid, meta in (sae_meta_map or {}).items():
        dims[sid] = (meta.d_model, meta.n_features)
    if request_sae_id is not None:
        dims[request_sae_id] = (d_model, n_features) if d_model or n_features else dims.get(
            request_sae_id, (None, None))
    wanted = {request_sae_id, *feature_sae_ids} - {None}
    return sum(
        sae_weights_mb(*dims.get(sid, (None, None)), STEERING_SAE_BYTES_PER_VALUE) for sid in wanted
    )


@dataclass
class SaeMeta:
    """Load-time metadata for one referenced SAE (Feature 015).

    Threaded from the endpoint (which owns DB access) into generate_combined so
    the worker can resolve EVERY distinct sae_id a multi-layer circuit
    references — not just the request-level one. Single-SAE flows carry exactly
    one entry, so behaviour is unchanged.
    """

    sae_id: str
    sae_path: str
    layer: Optional[int] = None
    d_model: Optional[int] = None
    n_features: Optional[int] = None
    architecture: Optional[str] = None
    # 057 FR-057.8: what the row recorded about its construction (``sae_loading.recorded_build_args``), used for a
    # checkpoint with no cfg.json.
    top_k: Optional[int] = None
    normalize_activations: Optional[str] = None


def meta_build_args(sae_meta_map, sae_id) -> Dict[str, Any]:
    """``top_k`` and ``normalize_activations`` recorded for ``sae_id`` in a worker's SaeMeta map (dicts or SaeMeta)."""
    meta = (sae_meta_map or {}).get(sae_id)
    if meta is None:
        return {}
    get = meta.get if isinstance(meta, dict) else (lambda k: getattr(meta, k, None))
    return {"top_k": get("top_k"), "normalize_activations": get("normalize_activations")}


class SaeLayerMismatchError(Exception):
    """A steered feature targets a layer whose SAE was not the one supplied.

    Raised by resolve_sae_map at SUBMIT time (the endpoint turns it into a 422
    listing offenders) so a mis-serve never reaches the GPU worker. Each
    offender is {feature_idx, layer, sae_id, sae_layer}.
    """

    def __init__(self, offenders: List[Dict[str, Any]]):
        self.offenders = offenders
        detail = ", ".join(
            f"feature {o['feature_idx']} on layer {o['layer']} routed to SAE "
            f"{o['sae_id']} (layer {o['sae_layer']})"
            for o in offenders
        )
        super().__init__(f"feature/SAE layer mismatch: {detail}")


@dataclass
class SteeringContext:
    """Context for an active steering session."""

    model: PreTrainedModel
    tokenizer: PreTrainedTokenizer
    sae: LoadedSAE
    feature_configs: Dict[int, List[FeatureSteeringConfig]]  # layer -> configs
    hook_handles: List[Any] = field(default_factory=list)

    def cleanup(self):
        """Remove all registered hooks."""
        for handle in self.hook_handles:
            handle.remove()
        self.hook_handles.clear()


#: What steering loads when the caller did not say. A task queued before the row's quantization
#: was sent carries none; it keeps the behaviour it was queued under, loudly.
LEGACY_STEERING_QUANTIZATION = "FP16"


def steering_quantization(quantization: Optional[str]) -> str:
    """The quantization a steering load uses: the model row's, normalised.

    ⚠ STEERING IGNORED THE ROW'S QUANTIZATION UNTIL 2026-10-03. Every load decision — the dtype,
    the preflight, the split plan, the placement size and `from_pretrained` itself — was
    hardcoded to FP16, so a Q4 or Q8 row steered a model miServer never serves, and was sized at
    2 bytes a parameter (1.8x and 3.3x the real cost). The row now decides all of them.

    Q2 is refused: miWorkbench would build bitsandbytes fp4 while miServer serves a Q2 row unquantized,
    so the steer would describe a model nothing serves (operator decision 2026-10-03).
    """
    if quantization is None:
        logger.warning(
            "steering was given no model quantization (a request queued before it was sent, or "
            "a model with no row); loading %s as before", LEGACY_STEERING_QUANTIZATION,
        )
        return LEGACY_STEERING_QUANTIZATION
    from .served_quantization import refuse_unserved_quantization

    return refuse_unserved_quantization(quantization)


def is_bnb_quantized(model: Any) -> bool:
    """Whether bitsandbytes holds this model's weights. Such a model cannot be moved with `.to()`.

    Compared with `is True` so a test double's auto-created attribute does not read as quantized.
    """
    return any(
        getattr(model, flag, False) is True
        for flag in ("is_quantized", "is_loaded_in_4bit", "is_loaded_in_8bit")
    )


class SteeringService:
    """
    Service class for SAE-based model steering.

    Handles:
    - Loading and caching SAE models
    - Registering steering hooks on transformer layers
    - Generating steered and unsteered text
    - Computing evaluation metrics
    """

    def __init__(self):
        """Initialize the steering service."""
        self._loaded_saes: Dict[str, LoadedSAE] = {}
        self._loaded_models: Dict[str, Tuple[PreTrainedModel, PreTrainedTokenizer]] = {}
        self._sentence_model = None  # Lazy-loaded for coherence metrics
        # Where work runs. CPU until a request is placed: every generation path
        # calls place_model() before it loads anything, so no load can reach
        # "the current device" (index 0) by default.
        self._device: torch.device = torch.device("cpu")
        #: The most recent placement: the card VRAM reporting reads.
        self._placement: Optional[Placement] = None
        #: The card each cached model was loaded onto.
        self._model_placements: Dict[str, Placement] = {}
        #: The quantization each cached model was loaded at. A request at another
        #: quantization is a different model and must not be served this one.
        self._model_quantizations: Dict[str, str] = {}

    # =========================================================================
    # GPU PLACEMENT (Multi-GPU Phase 1)
    # =========================================================================

    def place_model(
        self,
        model_id: str,
        gpu: GpuRequest = AUTO,
        model_path: Optional[str] = None,
        sae_mb: float = 0.0,
        quantization: Optional[str] = None,
    ) -> Placement:
        """The card(s) ``model_id`` runs on for this request, honouring the model cache.

        * Loaded, and the request is Auto: it stays wherever it is — no reload.
        * Loaded on the card the request names: it stays. A model SPLIT across
          cards never satisfies a request naming one card, even its first.
        * Loaded somewhere other than asked: it is unloaded here and placed again.
        * Not loaded: placed by ``gpu_placement.place_job`` against live free
          memory, needing the model's estimated size (or
          ``MIN_FREE_MB_FOR_MODEL_LOAD`` when the size is unknown). A model no
          single card holds is SPLIT across cards (Multi-GPU Phase 2).

        Makes the first card current and this service's working device, so the
        SAEs a request loads after this land on a card the model uses; each SAE
        then moves to its own layer's card when its hook is registered.

        Raises:
            GpuPlacementError: no card, or set of cards, can take the model as
                asked. A named card is never swapped for another, nor for the CPU.
        """
        quantization = steering_quantization(quantization)
        current = self._model_placements.get(model_id) if model_id in self._loaded_models else None
        if current is not None and self._loaded_quantization(model_id) != quantization:
            logger.info(
                "[Placement] Model %s is loaded at %s but %s was requested; unloading it",
                model_id, self._loaded_quantization(model_id), quantization,
            )
            self.unload_model(model_id)
            current = None
        if current is not None:
            if is_auto(gpu) or self._names_card(gpu, current):
                # MULTI-GPU PHASE 3: LEASED AGAIN BEFORE IT IS USED. Every
                # generation path force-reloads the model on the placement kept
                # here, and `load_model` re-reads each card's free memory to
                # budget the reload. A worker that outlives its task (its
                # self-exit fires only when the PID file is its own) keeps this
                # placement while the next request's claim holds nothing, so the
                # reload would read, and fill, a card another job has leased.
                # A no-op in single mode and inside an execution that already
                # holds these cards; otherwise it leases them or waits, as
                # `jlens_progress.reuse_card` does for a resident J-lens copy.
                #
                # AN AUTO REQUEST DOES NOT WAIT FOR ITS OWN KEPT MODEL'S CARD
                # (review round 1). The kept weights are themselves what the job
                # now holding that card needs, and waiting could only end in a
                # refusal after the steering wait while a free card sat idle. Auto
                # never asked for that card: release the model and place again.
                # A named card or "all" still waits and then refuses with its reason.
                from .gpu_job_claim import cards_held_by_other_jobs, claim_exact_cards

                busy = cards_held_by_other_jobs(current.all_cards) if current.all_cards and is_auto(gpu) else []
                if not busy:
                    if current.all_cards:
                        claim_exact_cards(current.all_cards, gpu)
                    self._use_placement(current)
                    return current
                logger.info(
                    "[Placement] Model %s is kept on %s, which another job now holds (%s); "
                    "releasing it and placing the request again",
                    model_id, current.describe(), ", ".join(card.describe() for card in busy),
                )
            else:
                logger.info(
                    "[Placement] Model %s is on %s but %r was requested; unloading to move it",
                    model_id, current.describe(), gpu,
                )
            self.unload_model(model_id)

        # The model's size, not the 2 GB floor. Against the floor, Auto found a
        # card with 2 GB free for every model, so a model no card holds went to
        # one card and died in the preflight — a split could never be chosen.
        placement = place_job(
            gpu,
            required_mb=self._placement_need_mb(model_id, model_path, sae_mb, quantization),
            allow_shard=True,
        )
        self._use_placement(placement)
        return placement

    def _loaded_quantization(self, model_id: str) -> str:
        """The quantization the cached ``model_id`` was loaded at.

        A model cached without a record was loaded before steering honoured the row, when every
        load was 16-bit — so that is what it is, not an unknown to be reloaded.
        """
        return self._model_quantizations.get(model_id, LEGACY_STEERING_QUANTIZATION)

    def _placement_need_mb(
        self, model_id: str, model_path: Optional[str], sae_mb: float = 0.0,
        quantization: str = LEGACY_STEERING_QUANTIZATION,
    ) -> float:
        """The memory a steering load of ``model_id`` needs, for placement.

        The same arithmetic ``preflight_gpu_capacity`` refuses a load with —
        the row's bytes a parameter plus its activation headroom — so the card(s) placement
        chooses are the card(s) the preflight then accepts. Unknown size (no
        readable config) falls back to the free-memory floor, which can place
        on one card and never split: there is nothing to split against.

        Plus ``sae_mb``, the request's SAEs, which sit on the model's card(s)
        beside it — sized as calibration sizes its SAEs, encoder and decoder
        each, at steering's fp16 (:func:`request_sae_mb`). Without them a model
        just under one card's free memory was placed alone on that card, and the
        SAEs then did not fit beside it.
        """
        from transformers import AutoConfig

        from ..ml.model_loader import estimate_parameter_count
        from .resource_config import _ACTIVATION_HEADROOM_GB, _BYTES_PER_PARAM

        try:
            params_count = estimate_parameter_count(
                AutoConfig.from_pretrained(
                    self._resolve_load_path(model_id, model_path), trust_remote_code=True
                )
            )
        except Exception as exc:  # noqa: BLE001 - unknown size: the floor applies
            logger.info("No size estimate for %s (%s); placing against the floor", model_id, exc)
            params_count = None
        if not params_count:
            return MIN_FREE_MB_FOR_MODEL_LOAD + sae_mb
        need_mb = (
            params_count * _BYTES_PER_PARAM[quantization] + _ACTIVATION_HEADROOM_GB * 1024**3
        ) / 1024**2
        return max(float(MIN_FREE_MB_FOR_MODEL_LOAD), need_mb + sae_mb)

    @staticmethod
    def _names_card(gpu: GpuRequest, placement: Placement) -> bool:
        """Whether an explicit request names where ``placement`` is.

        ``"all"`` is satisfied by a placement over every visible card: a split,
        or on a node with one card, that card. A named card
        is satisfied only by a single-card placement on that card: a split whose
        FIRST card is the one named still spreads the model over another card
        the user did not choose.
        """
        if is_all(gpu):
            # Every visible card, however many there are. On a one-card node
            # "all" IS that card: treated as unsatisfied, every request asking
            # for it unloaded the model and placed it again on the same card.
            try:
                visible = {normalise_uuid(card.uuid) for card in list_cards()}
            except Exception:  # noqa: BLE001 - place_job reports the real error
                return False
            return visible == {normalise_uuid(uuid) for uuid in placement.uuids}
        if placement.card is None or placement.is_shard:
            return False
        if isinstance(gpu, int) or str(gpu).strip().isdigit():
            # An index means whatever card holds it now.
            try:
                gpu = resolve_request(gpu)
            except Exception:  # noqa: BLE001 - place_job reports the real error
                return False
        return normalise_uuid(gpu) == normalise_uuid(placement.card.uuid)

    def _use_placement(self, placement: Placement) -> None:
        self._placement = placement
        self._device = placement.device
        if placement.device.type == "cuda":
            torch.cuda.set_device(placement.device)

    def cuda_devices(self) -> List[torch.device]:
        """The CUDA devices this service has placed work on, and no others.

        The steering worker sees every GPU now. A synchronize on a card creates
        a CUDA context there — hundreds of MB — so cleanup must never sweep
        cards this process did not use.
        """
        # EVERY card of a split, not its first: a split model's memory, kernels
        # and cache sit on each card it spans, and cleanup built from
        # `placement.device` alone left the second card's share unreleased.
        devices = {d for placement in self._model_placements.values() for d in placement.all_devices}
        if self._placement is not None:
            devices.update(self._placement.all_devices)
        return sorted((d for d in devices if d.type == "cuda"), key=lambda d: d.index or 0)

    def synchronize(self) -> None:
        """Wait for queued kernels on every card steering uses."""
        for device in self.cuda_devices():
            torch.cuda.synchronize(device)

    def empty_caches(self) -> None:
        """Release cached allocator memory on every card steering uses.

        A bare ``torch.cuda.empty_cache()`` acts on the current device only —
        the first card of a split model.
        """
        if torch.cuda.is_available():
            empty_cache_on(self.cuda_devices())

    def _placement_for(self, model: Any) -> Optional[Placement]:
        """The placement a cached model was loaded with; the latest one otherwise."""
        for model_id, (cached, _tokenizer) in self._loaded_models.items():
            if cached is model:
                return self._model_placements.get(model_id, self._placement)
        return self._placement

    @staticmethod
    def _is_split(model: Any, placement: Optional[Placement]) -> bool:
        """Whether ``model`` is dispatched across more than one device."""
        if placement is not None and placement.is_shard:
            return True
        device_map = getattr(model, "hf_device_map", None)
        return isinstance(device_map, dict) and len({str(v) for v in device_map.values()}) > 1

    def _release_model(self, model: Any, placement: Optional[Placement]) -> None:
        """Drop a model's hold on its card(s) before its references are deleted.

        One card: moved to the CPU, as before. A SPLIT model is never moved: its
        accelerate dispatch hooks would keep sending activations to the cards
        while the weights sat in host RAM (accelerate warns "You shouldn't move a
        model that is dispatched", and raises outright when any module is
        offloaded), and copying tens of GB to host memory only to delete it
        frees nothing sooner. Its hooks are detached instead, so they hold no
        references once the model is dropped.
        """
        if self._is_split(model, placement):
            detach_dispatch_hooks(model)
            return
        if is_bnb_quantized(model):
            # bitsandbytes refuses `.to()`; its memory is freed when the references go.
            return
        model.to("cpu")

    def cleanup_gpu(self, model: Optional[PreTrainedModel] = None, devices=()) -> None:
        """
        Clean up GPU memory to prevent memory leaks.

        Releases cached memory on the cards this service placed work on — not on
        every visible card, where the synchronize would create a context.

        This should be called:
        - After any error during model operations
        - After completing steering operations
        - When explicitly unloading models

        Args:
            model: Optional model to clear hooks from before cleanup
            devices: Cards to release as well as the ones this service still
                records — a model just unloaded is no longer in
                ``_model_placements``, so its cards must be named here.
        """
        try:
            # Clear hooks from the model if provided
            if model is not None:
                self._clear_all_model_hooks(model)

            # Force garbage collection first to release Python references
            gc.collect()

            if torch.cuda.is_available():
                devices = sorted(
                    {*self.cuda_devices(), *(d for d in devices if d.type == "cuda")},
                    key=lambda d: d.index or 0,
                )
                for device in devices:
                    with torch.cuda.device(device):
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize(device)
                if devices:
                    logger.info(f"[GPU Cleanup] Cleared cache on {[str(d) for d in devices]}")

            # Second garbage collection pass, then release what it freed
            gc.collect()
            if torch.cuda.is_available():
                empty_cache_on(devices)

        except Exception as e:
            logger.warning(f"[GPU Cleanup] Error during cleanup: {e}")

    def unload_model(self, model_id: str) -> bool:
        """
        Explicitly unload a model from cache and GPU memory.

        Args:
            model_id: The model identifier to unload

        Returns:
            True if model was unloaded, False if not found
        """
        if model_id not in self._loaded_models:
            logger.info(f"[Unload] Model {model_id} not in cache")
            return False

        try:
            model, tokenizer = self._loaded_models.pop(model_id)
            placement = self._model_placements.pop(model_id, None)
            self._model_quantizations.pop(model_id, None)

            # Clear any hooks
            self._clear_all_model_hooks(model)

            # One card: to the CPU first. A split model: dispatch hooks detached,
            # never moved (see _release_model). The placement is kept on
            # self._placement, so cleanup below still covers every card it used.
            try:
                self._release_model(model, placement)
            except Exception:
                pass

            # Delete references
            del model
            del tokenizer

            # Clean up GPU — on THIS model's cards too. Its placement was popped
            # above, and when the last request used another model it is no
            # longer the current placement either, so `cuda_devices()` alone
            # left its cards (the second card of a split, or its one card)
            # holding reserved blocks that NVML, and so placement, still counts.
            self.cleanup_gpu(devices=placement.all_devices if placement is not None else ())

            logger.info(f"[Unload] Model {model_id} unloaded and GPU cleaned")
            return True

        except Exception as e:
            logger.error(f"[Unload] Error unloading model {model_id}: {e}")
            self.cleanup_gpu()
            return False

    def unload_all_models(self) -> int:
        """
        Unload all cached models and clean GPU memory.

        Returns:
            Number of models unloaded
        """
        model_ids = list(self._loaded_models.keys())
        count = 0

        for model_id in model_ids:
            if self.unload_model(model_id):
                count += 1

        # Final cleanup
        self.cleanup_gpu()
        logger.info(f"[Unload] Unloaded {count} models, GPU cleaned")
        return count

    async def load_sae(
        self,
        sae_path: Path,
        sae_id: str,
        force_reload: bool = False,
        # Fallback metadata from database (used when config is not in checkpoint)
        layer: Optional[int] = None,
        d_model: Optional[int] = None,
        n_features: Optional[int] = None,
        architecture: Optional[str] = None,
        top_k: Optional[int] = None,
        normalize_activations: Optional[str] = None,
    ) -> LoadedSAE:
        """
        Load an SAE from disk.

        Args:
            sae_path: Path to the SAE directory
            sae_id: Unique identifier for caching
            force_reload: Whether to reload even if cached
            layer: Fallback layer from database
            d_model: Fallback hidden dimension from database
            n_features: Fallback latent dimension from database
            architecture: Fallback architecture type from database

        Returns:
            LoadedSAE instance
        """
        if sae_id in self._loaded_saes and not force_reload:
            return self._loaded_saes[sae_id]

        # If force_reload and SAE exists in cache, clean it up first
        if force_reload and sae_id in self._loaded_saes:
            logger.info(f"[Force Reload] Cleaning up existing SAE {sae_id}")
            try:
                old_sae = self._loaded_saes.pop(sae_id)
                # Move SAE model to CPU and delete
                if hasattr(old_sae.model, 'cpu'):
                    old_sae.model.cpu()
                del old_sae
                gc.collect()
                self.empty_caches()
            except Exception as e:
                logger.warning(f"[Force Reload] SAE cleanup error: {e}")

        logger.info(f"Loading SAE from {sae_path}")

        # READ ON THE CPU (review round 3). Read onto the card, the fp32 state
        # dict and the fp32 module built from it sat there together before the
        # half(): four times the fp16 SAE that placement and the split planner
        # charge for — while a model kept from the last request, which every
        # generation path force-reloads only AFTER its SAEs, still filled the card.
        # 057 FR-057.8 (N3): read and build through the one constructor (recorded k and normalisation, strict).
        sae_model, config, sae_layer, d_in, d_sae = build_steering_sae(
            sae_path, layer=layer, d_model=d_model, n_features=n_features, architecture=architecture,
            sae_id=sae_id, top_k=top_k, normalize_activations=normalize_activations)
        # Convert to FP16 if on CUDA to match model dtype, BEFORE it moves: the
        # card only ever holds the fp16 copy. `.type`: a torch.device never
        # equals the string "cuda", even torch.device("cuda").
        on_cuda = self._device.type == "cuda"
        if on_cuda:
            sae_model.half()
        # A SPLIT'S SAEs STAY ON THE CPU until their hooks put each on its
        # layer's card (`_register_steering_hooks`). Loaded onto the placement's
        # first card they only moved off it again in `load_model`, and meanwhile
        # took memory on a card the kept model still filled.
        home = (torch.device("cpu") if on_cuda and self._placement is not None and self._placement.is_shard
                else self._device)
        sae_model.to(home)
        sae_model.eval()

        loaded = LoadedSAE(
            model=sae_model,
            config=config,
            layer=sae_layer,
            d_in=d_in,
            d_sae=d_sae,
            device=str(home),
        )

        self._loaded_saes[sae_id] = loaded
        logger.info(f"Loaded SAE {sae_id}: d_in={d_in}, d_sae={d_sae}, layer={sae_layer}")

        return loaded

    async def resolve_sae_map(
        self,
        request: "CombinedSteeringRequest",
        sae_meta_map: Dict[str, "SaeMeta"],
        *,
        force_reload: bool = False,
    ) -> Dict[str, LoadedSAE]:
        """Load every DISTINCT SAE a combined request references (Feature 015).

        Each feature steers through the SAE trained on ITS layer: the SAE for a
        feature is ``feature.sae_id`` when present, else the request-level
        ``request.sae_id``. This collects the distinct ids, loads each via the
        EXISTING ``load_sae`` (a cache hit when already resident), and validates
        ``feature.layer == loaded.layer`` for every feature — raising
        ``SaeLayerMismatchError`` listing offenders BEFORE any generation.

        Regression note: when only one distinct sae_id is referenced (every
        single-SAE flow), the returned map has a single entry and the caller's
        behaviour is unchanged.

        Args:
            request: the combined steering request.
            sae_meta_map: {sae_id -> SaeMeta} load metadata for the referenced
                ids (built by the endpoint, which owns DB access).
            force_reload: forwarded to ``load_sae`` (the request-level SAE is
                force-reloaded today to dodge cached-state corruption).

        Returns:
            {sae_id -> LoadedSAE} for exactly the referenced ids.
        """
        referenced: List[str] = []
        for f in request.selected_features:
            sid = f.sae_id or request.sae_id
            if sid not in referenced:
                referenced.append(sid)

        sae_map: Dict[str, LoadedSAE] = {}
        for sid in referenced:
            meta = sae_meta_map.get(sid)
            if meta is None:
                # Endpoint validates existence up-front; this guards the worker
                # path against a request that slipped through with an unknown id.
                raise SaeLayerMismatchError([{
                    "feature_idx": -1, "layer": -1,
                    "sae_id": sid, "sae_layer": None,
                }])
            sae_map[sid] = await self.load_sae(
                Path(meta.sae_path),
                sid,
                force_reload=force_reload,
                layer=meta.layer,
                d_model=meta.d_model,
                n_features=meta.n_features,
                architecture=meta.architecture,
                top_k=meta.top_k,
                normalize_activations=meta.normalize_activations,
            )

        # Per-feature layer validation against the SAE that will steer it.
        offenders: List[Dict[str, Any]] = []
        for f in request.selected_features:
            sid = f.sae_id or request.sae_id
            loaded = sae_map[sid]
            if f.layer != loaded.layer:
                offenders.append({
                    "feature_idx": f.feature_idx,
                    "layer": f.layer,
                    "sae_id": sid,
                    "sae_layer": loaded.layer,
                })
        if offenders:
            raise SaeLayerMismatchError(offenders)

        return sae_map

    def _find_hf_model_path(self, base_path: Path) -> Optional[Path]:
        """
        Find the actual model path in HuggingFace cache structure.

        HF cache structure is: base_path/models--org--name/snapshots/hash/
        This method finds the most recent snapshot.

        Args:
            base_path: Base path that may contain HF cache structure

        Returns:
            Path to the actual model files or None if not found
        """
        base_path = Path(base_path)

        # Check if there's a models-- subdirectory (HF cache format)
        model_dirs = list(base_path.glob("models--*"))
        if not model_dirs:
            # Not HF cache format, check if it's a direct model directory
            if (base_path / "config.json").exists():
                return base_path
            return None

        # Get the first (should be only one) model directory
        model_dir = model_dirs[0]

        # Find snapshots
        snapshots_dir = model_dir / "snapshots"
        if not snapshots_dir.exists():
            return None

        # Get the most recent snapshot (by directory listing order)
        snapshots = list(snapshots_dir.iterdir())
        if not snapshots:
            return None

        # Return the first snapshot (usually there's only one)
        for snapshot in snapshots:
            if (snapshot / "config.json").exists():
                return snapshot

        return None

    async def load_model(
        self,
        model_id: str,
        model_path: Optional[str] = None,
        force_reload: bool = False,
        gpu: GpuRequest = AUTO,
        placement: Optional[Placement] = None,
        saes_by_layer: Optional[Dict[int, List["LoadedSAE"]]] = None,
        quantization: Optional[str] = None,
    ) -> Tuple[PreTrainedModel, PreTrainedTokenizer]:
        """
        Load a transformer model for steering.

        Args:
            model_id: Model identifier (HF model name or local path)
            model_path: Optional local path override
            force_reload: Whether to reload even if cached
            gpu: "auto", an index or a UUID; see :meth:`place_model`. Ignored
                when ``placement`` is given.
            placement: Where to load, when the caller already placed the request
                (the generation paths do, so the SAEs they load first share the
                model's card).
            saes_by_layer: The request's SAEs by the layer each is hooked at. A
                SPLIT is mapped so each layer's card holds its SAEs beside the
                layer (``_plan_split``), with the SAEs off the cards while the
                budget is read; one card ignores it.
            quantization: The model ROW's quantization (FP32, FP16, Q8, Q4). Every load decision
                below — dtype, preflight, split plan, bitsandbytes config — follows it.

        Returns:
            Tuple of (model, tokenizer)
        """
        quantization = steering_quantization(quantization)
        if placement is None:
            placement = self.place_model(model_id, gpu, model_path, quantization=quantization)

        cache_key = model_id

        if (
            cache_key in self._loaded_models
            and self._loaded_quantization(cache_key) != quantization
        ):
            # Another quantization of the same repo is a different model.
            force_reload = True
        if cache_key in self._loaded_models and not force_reload:
            return self._loaded_models[cache_key]

        # If force_reload and model exists in cache, clean it up first
        if force_reload and cache_key in self._loaded_models:
            logger.info(f"[Force Reload] Cleaning up existing model {model_id}")
            try:
                old_model, _ = self._loaded_models.pop(cache_key)
                old_placement = self._model_placements.pop(cache_key, None)
                self._model_quantizations.pop(cache_key, None)
                # Clear hooks before cleanup
                self._clear_all_model_hooks(old_model)
                # One card: to the CPU. A split: hooks detached, never moved.
                self._release_model(old_model, old_placement)
                del old_model
                gc.collect()
                self.empty_caches()
            except Exception as e:
                logger.warning(f"[Force Reload] Cleanup error: {e}")

        logger.info(f"Loading model {model_id}")

        load_path = self._resolve_load_path(model_id, model_path)

        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            load_path,
            trust_remote_code=True,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # Load onto the placed card, named explicitly — or, for a model no single
        # card holds, SPLIT over exactly the placement's cards with its per-card
        # budget, both taken from the placement. An automatic map with no budget
        # spread a model over every visible card and could silently put layers
        # on the CPU.
        device = placement.device
        on_cuda = device.type == "cuda"
        split = placement.is_shard
        if not on_cuda and quantization in ("Q8", "Q4"):
            # bitsandbytes needs CUDA. Loading the row at full precision instead would steer a
            # model nothing serves while the result claimed otherwise.
            raise RuntimeError(
                f"Model {model_id} is quantized {quantization}, which needs a GPU; refusing to "
                f"steer it unquantized on {device}."
            )
        if split:
            # Budgeted NOW, from the memory each card has free as the weights
            # load — not when the cards were chosen. Every generation path
            # force-reloads the model on the placement the cache KEPT, so a
            # budget read at the first placement was reused for every request
            # after it, however the cards had filled or emptied since; and on
            # the first load the SAEs have taken memory on the first card
            # between placement and this line. A stale budget lets accelerate
            # fill a card past what it has, and the load dies part-way.
            #
            # The request's SAEs leave the cards first (review round 2). They
            # loaded onto the placement's first card, and each moves to its
            # hooked LAYER's card when its hook is registered. Read with them in
            # place, the budget charged every SAE to the first card, while the
            # layer it goes to kept only SHARD_RESERVE_MB for it; `_plan_split`
            # below charges each SAE to its layer's card instead.
            if saes_by_layer and on_cuda:
                for held in self._distinct_saes(saes_by_layer):
                    self._move_sae_to(held, torch.device("cpu"))
                empty_cache_on(placement.all_devices)
            placement = self._budget_split_from_free_memory(placement)
        # The budget a split loads with: the placement's, or the one mapped
        # before loading below (`_plan_split`).
        split_max_memory = placement.max_memory if split else None

        if on_cuda:
            # Refuse a model this card cannot hold, with the arithmetic, before a
            # single weight is read. place_job was only asked for the free-memory
            # floor — the size is unknown until the path is resolved — so a 12B
            # model named onto the 12 GB card would otherwise run out of memory
            # partway through from_pretrained.
            from transformers import AutoConfig

            from ..ml.model_loader import estimate_parameter_count
            from .resource_config import preflight_gpu_capacity

            try:
                config = AutoConfig.from_pretrained(load_path, trust_remote_code=True)
                params_count = estimate_parameter_count(config)
            except Exception as exc:  # noqa: BLE001 - unknown size: the floor below still applies
                logger.info(
                    "No size estimate for %s (%s); only the free-memory floor applies", model_id, exc
                )
                config = None
                params_count = None
            # At the ROW's bytes a parameter. Against the memory the load can use: its one
            # card, or a split's own cards together.
            preflight_gpu_capacity(
                params_count=params_count,
                quantization=quantization,
                device=tuple(placement.max_memory) if split else device,
                model_name=model_id,
            )
            if split and config is not None:
                split_max_memory = self._plan_split(
                    config, placement, model_id, saes_by_layer, quantization=quantization
                )

        # CRITICAL: Check the card's memory BEFORE loading. place_job judged it a
        # moment ago; this re-reads it, because another process may have taken
        # the memory since. A split reads every card it was given.
        if on_cuda:
            gpu_free_mb = sum(
                torch.cuda.mem_get_info(d)[0] for d in placement.all_devices
            ) / 1024**2 if split else torch.cuda.mem_get_info(device)[0] / 1024**2
            if gpu_free_mb < MIN_FREE_MB_FOR_MODEL_LOAD:
                raise RuntimeError(
                    f"Insufficient GPU memory for model loading on {placement.describe()}. "
                    f"Available: {gpu_free_mb:.0f}MB, Required: ~{MIN_FREE_MB_FOR_MODEL_LOAD}MB minimum. "
                    f"Another process may be holding GPU memory (check for zombie processes)."
                )
            logger.info(f"[GPU Memory] {gpu_free_mb:.0f}MB free on {placement.describe()} before model load")

        # THE ROW'S PRECISION AND QUANTIZATION (`ml/native_dtype.py`), float32 on the CPU. This
        # was a hardcoded float16 and then a hardcoded "FP16" row, so steering ran cast away from
        # what miServer serves — the same detector-vs-served mismatch that failed probe parity.
        from ..ml.model_loader import get_quantization_config

        resolved_dtype = self._steering_dtype(load_path, on_cuda, quantization)
        quantization_config = get_quantization_config(quantization, resolved_dtype.torch_dtype)
        if split:
            # GPUs ONLY (operator decision 3): the budget has no "cpu" key, so
            # accelerate cannot offload a layer to host RAM. It can still map one
            # to "disk", which is refused below.
            model = AutoModelForCausalLM.from_pretrained(
                load_path,
                torch_dtype=resolved_dtype.torch_dtype,
                quantization_config=quantization_config,
                device_map=placement.device_map,
                max_memory=split_max_memory,
                trust_remote_code=True,
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                load_path,
                torch_dtype=resolved_dtype.torch_dtype,
                quantization_config=quantization_config,
                device_map={"": device} if on_cuda else None,
                trust_remote_code=True,
            )
        attach_load_dtype(model, resolved_dtype)

        if not on_cuda:
            model.to(device)

        model.eval()

        # CRITICAL: Verify the model is on the card(s) it was placed on
        if on_cuda:
            self._refuse_off_placement(model, model_id, placement)

        self._loaded_models[cache_key] = (model, tokenizer)
        self._model_placements[cache_key] = placement
        self._model_quantizations[cache_key] = quantization
        logger.info(f"Loaded model {model_id} ({quantization}) on {placement.describe()}")

        return model, tokenizer

    @classmethod
    def _plan_split(
        cls,
        config: Any,
        placement: Placement,
        model_id: str,
        saes_by_layer: Optional[Dict[int, List["LoadedSAE"]]] = None,
        quantization: str = LEGACY_STEERING_QUANTIZATION,
    ) -> dict:
        """The budget a split steering load passes, verified against transformers' own map.

        Steering loads through ``from_pretrained`` directly, not the shared loader,
        so it maps its own split (``ml/split_load.py``): transformers holds back the
        largest layer's size on the lowest-index card, so a split the budgets held
        spilled to disk and was refused only after every weight had been read.
        Mapped with the kwargs the load passes: the row's resolved dtype and bitsandbytes config,
        remote code trusted. A config that cannot be mapped here keeps the placement's
        budget, and the post-load check still refuses anything off the GPUs.

        ``saes_by_layer`` (review round 2): every hook moves its SAE to its
        layer's card, and the budget keeps only ``SHARD_RESERVE_MB`` free on a
        card. Each layer's SAEs are charged to the card that layer maps to, so
        the split is mapped to hold them or refused before loading.

        Raises:
            RuntimeError: transformers would map part of the model off the split's GPUs.
        """
        from ..ml.model_loader import get_quantization_config
        from ..ml.native_dtype import resolve_for_config
        from ..ml.split_load import SplitDoesNotFit, plan_split_load

        # The SAME rule the load applies (`_steering_dtype`), from the same config.
        resolved = resolve_for_config(quantization, config)
        try:
            plan = plan_split_load(
                config,
                max_memory=placement.max_memory,
                dtype=resolved.torch_dtype,
                quantization_config=get_quantization_config(quantization, resolved.torch_dtype),
                trust_remote_code=True,
                model_name=f"Steering model {model_id}",
                extra_mb_by_layer={
                    layer: sum(cls._steering_sae_mb(sae) for sae in group)
                    for layer, group in (saes_by_layer or {}).items()
                } or None,
            )
        except SplitDoesNotFit as refusal:
            raise RuntimeError(str(refusal)) from refusal
        return placement.max_memory if plan is None else dict(plan.max_memory)

    @staticmethod
    def _saes_by_layer(pairs) -> Dict[int, List[LoadedSAE]]:
        """{layer: the distinct SAEs hooked there} from (layer, SAE) pairs; a None SAE is skipped.

        The generation paths build this from the same (layer, SAE) choice their
        hooks make, and hand it to :meth:`load_model`.
        """
        by_layer: Dict[int, List[LoadedSAE]] = {}
        for layer, sae in pairs:
            if sae is None:
                continue
            group = by_layer.setdefault(int(layer), [])
            if all(sae is not other for other in group):
                group.append(sae)
        return by_layer

    @staticmethod
    def _distinct_saes(saes_by_layer: Dict[int, List[LoadedSAE]]) -> List[LoadedSAE]:
        distinct: List[LoadedSAE] = []
        for group in saes_by_layer.values():
            for sae in group:
                if all(sae is not other for other in distinct):
                    distinct.append(sae)
        return distinct

    @staticmethod
    def _steering_sae_mb(sae: LoadedSAE) -> float:
        """MB an SAE holds on its card: its tensors as loaded, else its dimensions at fp16."""
        from .base_model_budget import sae_weights_mb

        model = getattr(sae, "model", None)
        tensors = [*model.parameters(), *model.buffers()] if isinstance(model, nn.Module) else []
        if tensors:
            return sum(t.numel() * t.element_size() for t in tensors) / 1024**2
        return sae_weights_mb(sae.d_in, sae.d_sae, STEERING_SAE_BYTES_PER_VALUE)

    @staticmethod
    def _budget_split_from_free_memory(placement: Placement) -> Placement:
        """The same cards in the same order, each budgeted from the memory free on it now.

        A card's budget is its free memory less ``SHARD_RESERVE_MB``, the rule
        ``gpu_placement.place_job`` applies when it chooses the cards; only the
        moment of reading changes. Read from ``torch.cuda.mem_get_info``, which,
        like NVML, counts every process on the card. The cards themselves are
        never changed here: which cards a model runs on is placement's decision.
        """
        from dataclasses import replace

        budgets = {
            device.index: max(int(torch.cuda.mem_get_info(device)[0] // 1024**2) - SHARD_RESERVE_MB, 0)
            for device in placement.devices
        }
        if budgets != placement.max_memory_mb:
            logger.info(
                "[Placement] Split budget for %s re-read at load: %s MB (was %s MB when placed)",
                placement.describe(), budgets, placement.max_memory_mb,
            )
        return replace(placement, max_memory_mb=budgets)

    def _refuse_off_placement(self, model: Any, model_id: str, placement: Placement) -> None:
        """Raise unless every parameter is on one of the placement's cards.

        Checked over ALL parameters, not the first: on a split the first
        registered parameter (the embedding) sits on whichever card accelerate
        filled first — accelerate sorts ``max_memory`` by index, so that is
        cuda:0, not necessarily ``placement.device`` — and a check against one
        device would refuse every correct split while letting a stray layer on
        the CPU through. A refused model is released before raising, so its
        weights do not stay on the cards with nothing referencing them.
        """
        offloaded = off_gpu_modules(model)
        allowed = set(placement.all_devices)
        strays = {}
        named = (
            model.named_parameters() if hasattr(model, "named_parameters")
            else enumerate(model.parameters())
        )
        for name, param in named:
            if param.device not in allowed:
                strays.setdefault(str(param.device), str(name))
        if not offloaded and not strays:
            logger.info(f"[GPU Verification] Model confirmed on {placement.describe()}")
            return
        where = (
            ", ".join(f"{module} on {target}" for module, target in list(offloaded.items())[:3])
            if offloaded
            else ", ".join(f"{name} on {dev}" for dev, name in list(strays.items())[:3])
        )
        try:
            self._release_model(model, placement)
        except Exception:  # noqa: BLE001 - the refusal is the point
            pass
        del model
        gc.collect()
        if torch.cuda.is_available():
            empty_cache_on(placement.all_devices)
        raise RuntimeError(
            f"Model {model_id} failed to load on {placement.describe()}: {where}. "
            f"miWorkbench runs steering models on GPUs only. This usually means GPU memory is "
            f"insufficient or held by another process. Check for zombie processes with: "
            f"nvidia-smi --query-compute-apps=pid --format=csv"
        )

    @staticmethod
    def _steering_dtype(
        load_path: str, on_cuda: bool, quantization: str = LEGACY_STEERING_QUANTIZATION
    ):
        """What steering loads at: the row's rule over the checkpoint on a GPU, float32 on the CPU.

        Read from the SAME source `_plan_split` reads (`AutoConfig`), so the split is planned at
        the dtype the load uses — two sources for one decision can disagree. The CPU case is the
        rule's own FP32 branch (half-precision matmuls on a CPU are slow or unsupported), not a
        literal.
        """
        from transformers import AutoConfig

        from ..ml.native_dtype import resolve_for_config

        try:
            config = AutoConfig.from_pretrained(load_path, trust_remote_code=True)
        except Exception as exc:  # noqa: BLE001 - nothing recorded: the rule's default applies
            logger.warning("No config for %s (%s); its dtype is not recorded", load_path, exc)
            config = None
        return resolve_for_config(quantization if on_cuda else "FP32", config)

    def _resolve_load_path(self, model_id: str, model_path: Optional[str]) -> str:
        """Where ``from_pretrained`` reads ``model_id`` from."""
        load_path = model_path or model_id

        # Check if it's a local path
        local_path = settings.data_dir / "models" / model_id
        if local_path.exists():
            load_path = str(local_path)

        # If model_path is provided, check for HF cache structure
        if model_path:
            actual_model_path = self._find_hf_model_path(Path(model_path))
            if actual_model_path:
                load_path = str(actual_model_path)
                logger.info(f"Found model in HF cache at {load_path}")
            else:
                logger.warning(f"Could not find model files in {model_path}, using as-is")
        return load_path

    def _ensure_model_on_gpu(self, model: PreTrainedModel) -> None:
        """
        Verify and ensure model is on GPU after operations.

        Sometimes models can drift to CPU under memory pressure or due to
        automatic device placement. This ensures the model stays on the
        intended device for optimal performance.
        """
        if not torch.cuda.is_available() or self._device.type != "cuda":
            return

        # A SPLIT model is never moved: `model.to(self._device)` would pull every
        # layer onto the first card — the model is split because that card
        # cannot hold it — and leave accelerate's hooks routing to the old cards.
        # Its placement was verified over every parameter at load; there is
        # nothing safe to "restore" here, so a stray is reported, not moved.
        placement = self._placement_for(model)
        if self._is_split(model, placement):
            allowed = set(placement.all_devices) if placement is not None else set()
            strays = {str(p.device) for p in model.parameters() if allowed and p.device not in allowed}
            if strays:
                logger.error(
                    f"[Model Device] Split model has parameters on {sorted(strays)}, outside "
                    f"{placement.describe()}; not moving a split model. Reload it."
                )
            return

        if is_bnb_quantized(model):
            # bitsandbytes refuses `.to()`. It was loaded onto its card and verified there.
            return

        # Check if any parameter is on CPU when it shouldn't be
        try:
            first_param = next(model.parameters())
            if first_param.device.type == "cpu":
                logger.warning(
                    f"[Model Device] Model found on CPU, moving back to {self._device}"
                )
                model.to(self._device)
                logger.info(f"[Model Device] Model restored to {self._device}")
        except StopIteration:
            pass  # No parameters to check
        except Exception as e:
            logger.warning(f"[Model Device] Could not verify device: {e}")

    def _clear_all_model_hooks(self, model: PreTrainedModel) -> int:
        """
        Clear all forward hooks from transformer layer modules.

        This prevents stale hooks from previous requests that may have timed out
        or failed from contaminating subsequent generations. Critical for ensuring
        unsteered baselines are truly unsteered.

        Uses dynamic layer discovery to find layers, then walks ALL submodules
        of each layer to clear hooks regardless of naming convention.

        Args:
            model: The transformer model to clear hooks from

        Returns:
            Number of hooks cleared
        """
        from ..ml.layer_discovery import discover_transformer_structure

        hooks_cleared = 0

        # Use dynamic discovery to find transformer layers
        try:
            structure = discover_transformer_structure(model)
            layers_module = structure.layers_module
        except ValueError:
            logger.warning("Could not find transformer layers to clear hooks from")
            return 0

        for layer_idx, layer in enumerate(layers_module):
            # Clear hooks on the layer module itself
            if hasattr(layer, "_forward_hooks") and layer._forward_hooks:
                count = len(layer._forward_hooks)
                layer._forward_hooks.clear()
                hooks_cleared += count

            # Walk ALL submodules of this layer (architecture-agnostic)
            for name, submodule in layer.named_modules():
                if name == "":
                    continue  # Skip the layer itself (already handled)
                if hasattr(submodule, "_forward_hooks") and submodule._forward_hooks:
                    count = len(submodule._forward_hooks)
                    submodule._forward_hooks.clear()
                    hooks_cleared += count

        if hooks_cleared > 0:
            logger.warning(
                f"Cleared {hooks_cleared} stale forward hooks from model. "
                "This indicates a previous request did not clean up properly."
            )

        return hooks_cleared

    def _reset_model_state(self, model: PreTrainedModel) -> None:
        """
        Reset all internal model state to ensure clean generation.

        CRITICAL: This ensures prior prompts have NO influence on subsequent generations.
        Must be called before EVERY generation to guarantee context isolation.

        Clears:
        - KV cache (past_key_values)
        - Static cache (for Gemma-2 and similar)
        - Internal cache buffers
        - Any other mutable state

        Args:
            model: The transformer model to reset
        """
        # 1. Clear any past_key_values attribute
        if hasattr(model, "past_key_values"):
            model.past_key_values = None

        # 2. Reset static cache for models that use it (Gemma-2, etc.)
        if hasattr(model, "_cache"):
            model._cache = None

        # 3. Call model's reset_cache method if available (transformers >= 4.38)
        if hasattr(model, "_reset_cache"):
            try:
                model._reset_cache()
                logger.debug("[Model State] Called model._reset_cache()")
            except Exception as e:
                logger.debug(f"[Model State] _reset_cache() not applicable: {e}")

        # 4. For models with HybridCache or StaticCache
        if hasattr(model, "model") and hasattr(model.model, "_cache"):
            model.model._cache = None

        # 5. Clear cache on config level
        if hasattr(model, "config"):
            # Ensure we don't accidentally enable caching
            if hasattr(model.config, "use_cache"):
                # Note: Don't persist this, just check it
                pass

        # 6. Clear per-layer caches (sliding window, attention KV cache, etc.)
        # Use dynamic discovery to find layers for any architecture
        from ..ml.layer_discovery import discover_transformer_structure
        try:
            structure = discover_transformer_structure(model)
            for layer in structure.layers_module:
                # Clear any layer-level cache
                if hasattr(layer, "_cache"):
                    layer._cache = None
                # Walk all submodules to clear attention caches
                for name, submodule in layer.named_modules():
                    if hasattr(submodule, "_cache"):
                        submodule._cache = None
                    if hasattr(submodule, "past_key_value"):
                        submodule.past_key_value = None
        except ValueError:
            pass  # If layers can't be found, skip per-layer cache clearing

        logger.debug("[Model State] Model state reset for clean generation")

    def _get_target_module(
        self,
        model: PreTrainedModel,
        layer: int,
        hook_type: str = "resid_post",
    ) -> Optional[nn.Module]:
        """
        Get the target module for hook registration.

        Uses dynamic layer discovery to support any transformer architecture
        without hardcoded mappings.

        Args:
            model: The transformer model
            layer: Layer index
            hook_type: Type of hook (resid_pre, resid_post, attn, mlp)

        Returns:
            Target module or None if not found
        """
        from ..ml.layer_discovery import discover_transformer_structure

        try:
            structure = discover_transformer_structure(model)
            layers_module = structure.layers_module

            if layer < len(layers_module):
                return layers_module[layer]
            else:
                logger.warning(
                    f"Layer {layer} exceeds model depth {len(layers_module)}"
                )
                return None
        except ValueError as e:
            logger.error(f"Could not discover transformer layers: {e}")
            return None

    def _create_steering_hook(
        self,
        sae: LoadedSAE,
        feature_configs: List[FeatureSteeringConfig],
        *,
        scope: str = "all",
        transform: Optional[Callable[[torch.Tensor, int], torch.Tensor]] = None,
    ) -> Callable:
        """
        Create a steering hook function using direct steering method.

        For each steered feature, we:
        1. Get the steering vector from the SAE (feature's decoder weights)
        2. Compute steering_coefficient = multiplier - 1 (so multiplier=1 means no change)
        3. Add (steering_coefficient * steering_vector) at the positions ``scope`` selects
           (057 FR-057.16: ``all`` = every position, today's expression byte for byte; ``generated`` = at or
           after the prompt length).

        ``transform(v, layer)`` (057 FR-057.22) replaces the summed vector with a control arm's.

        This direct method applies steering regardless of whether the feature naturally activates on the
        input. Benefits:
        - Works for sparse features that may not activate on the prompt
        - Consistent results regardless of activation values
        - Simpler and more predictable behavior

        Reference: https://www.neuronpedia.org/gemma-2-2b/20-gemmascope-res-16k/11859

        IMPORTANT: We use IN-PLACE modification of hidden_states and return the
        original output tuple. This is required for compatibility with Gemma-2 and
        other models that use internal tensor references. Creating new tensors and
        returning a new tuple causes shape mismatches in subsequent layers.

        057 FR-057.23 (X47): a hidden state that is not 3-D refuses ``layout_not_supported``; a width
        mismatch, a missing decoder, an out-of-range feature index and any exception inside the hook FAIL
        the generation (re-raised) instead of returning the output unsteered.

        Args:
            sae: Loaded SAE model
            feature_configs: List of feature steering configurations

        Returns:
            Hook function compatible with PyTorch register_forward_hook
        """
        tracker = steering_scope.ScopeTracker(scope)
        layer = feature_configs[0].layer if feature_configs else 0

        def steering_hook(module, input, output):
            try:
                # Handle both tuple and single tensor outputs
                # Standard transformers return tuples (hidden_states, ...) but some
                # architectures (e.g., LFM2/Liquid, custom models) return single tensors
                is_tuple = isinstance(output, tuple)
                if is_tuple:
                    hidden_states = output[0]
                else:
                    hidden_states = output

                # MIS-E2E-068(3): DEBUG, and guarded.
                #
                # This was `logger.info` inside the forward hook, so it fired on
                # every forward pass — hundreds of lines per generation, each
                # rebuilding two lists by comprehension purely to format a
                # message that is almost always discarded. The guard matters as
                # much as the level: without it the f-string and both
                # comprehensions are evaluated even when DEBUG is off.
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        f"[Steering Hook] FIRED on {type(module).__name__}, "
                        f"output_type={'tuple' if is_tuple else 'tensor'}, "
                        f"shape={hidden_states.shape}, dtype={hidden_states.dtype}, "
                        f"features={[c.feature_idx for c in feature_configs]}, "
                        f"strengths={[c.strength for c in feature_configs]}"
                    )

                # Validate shape - we steer a 3D tensor [batch, seq, hidden] and refuse anything else.
                steering_scope.check_layout(hidden_states)
                mask = tracker.mask(hidden_states)

                batch_size, seq_len, hidden_dim = hidden_states.shape
                input_dtype = hidden_states.dtype

                # Validate hidden_dim matches SAE's expected input dimension
                if hidden_dim != sae.d_in:
                    raise SteeringHookError(
                        f"hidden width {hidden_dim} does not match the SAE's d_in {sae.d_in}; "
                        f"nothing was steered")

                with torch.no_grad():
                    # Get decoder weights via the shared resolver (kept in
                    # lock-step with the cluster-allocation gain computation).
                    decoder_weight = resolve_decoder_weight(sae.model)

                    if decoder_weight is None:
                        raise SteeringHookError("the SAE has no decoder weight; nothing was steered")

                    # Compute total steering vector for all features
                    # Using direct steering method: activations += steering_coefficient * steering_vector
                    total_steering_vector = torch.zeros(hidden_dim, device=hidden_states.device, dtype=input_dtype)

                    # Get SAE dimension for validation
                    sae_dim = decoder_weight.shape[1]  # Number of features in SAE

                    for config in feature_configs:
                        feat_idx = config.feature_idx

                        # CRITICAL: Validate feature index is within SAE bounds
                        if feat_idx >= sae_dim:
                            raise SteeringHookError(
                                f"feature index {feat_idx} is out of bounds for an SAE of {sae_dim} features")

                        # Steering coefficient: multiplier - 1 (so multiplier=1 means no change)
                        steering_coefficient = config.multiplier - 1.0

                        if steering_coefficient == 0:
                            continue  # No change needed

                        # Get the steering vector (decoder direction for this feature)
                        # CRITICAL: Move to hidden_states device/dtype for proper accumulation
                        steering_vector = decoder_weight[:, feat_idx].to(
                            device=hidden_states.device,
                            dtype=input_dtype
                        )  # [d_in]

                        # Accumulate: steering_coefficient * steering_vector
                        total_steering_vector.add_(steering_coefficient * steering_vector)

                    if transform is not None:
                        total_steering_vector = transform(total_steering_vector, layer).to(
                            device=hidden_states.device, dtype=input_dtype)

                    if mask is None:
                        # Scope `all`: broadcast to every token [batch, seq, hidden] (today's expression).
                        delta_3d = total_steering_vector.unsqueeze(0).unsqueeze(0).expand(batch_size, seq_len, -1)

                        # Ensure delta dtype matches input dtype
                        if delta_3d.dtype != input_dtype:
                            delta_3d = delta_3d.to(input_dtype)

                        # CRITICAL: Apply steering delta IN-PLACE
                        # This preserves internal tensor references required by some models (e.g., Gemma-2)
                        hidden_states.add_(delta_3d)
                    else:
                        steering_scope.add_scoped(hidden_states, total_steering_vector, mask)

                # Return the ORIGINAL output tuple (hidden_states was modified in place)
                return output

            except Exception as e:
                # 057 FR-057.23: never return the output unsteered as if it were steered.
                logger.error(f"[Steering Hook] Error in hook: {e}", exc_info=True)
                raise

        steering_hook.scope_tracker = tracker
        return steering_hook

    def _register_steering_hooks(
        self,
        model: PreTrainedModel,
        sae,
        feature_configs: List[FeatureSteeringConfig],
        *,
        default_sae_id: Optional[str] = None,
        scope: str = "all",
        transform: Optional[Callable[[torch.Tensor, int], torch.Tensor]] = None,
    ) -> List[Any]:
        """
        Register steering hooks on the model.

        Supports multi-layer / multi-SAE steering: each feature is steered
        through the SAE trained on ITS OWN layer (Feature 015). Features are
        grouped by ``(sae_id, layer)`` and one hook is registered per group,
        created with THAT group's SAE — so a feature placed on layer L is always
        steered with the SAE whose ``.layer == L`` (no wrong-basis steering).

        Regression guarantee: when ``sae`` is a single ``LoadedSAE`` (every
        solo/compare/single-SAE-combined caller), the grouping collapses to the
        prior group-by-layer and each hook receives that one SAE — byte-identical
        to the pre-015 behaviour.

        Args:
            model: The transformer model.
            sae: EITHER a single ``LoadedSAE`` (legacy single-SAE path) OR a
                ``{sae_id -> LoadedSAE}`` map (Feature 015 multi-SAE path).
            feature_configs: All feature steering configurations. Each config's
                ``sae_id`` (falling back to ``default_sae_id``) selects its SAE
                from the map.
            default_sae_id: The request-level SAE id used when a config carries
                no ``sae_id`` (ignored in the single-SAE overload).

        Returns:
            List of hook handles for cleanup.
        """
        single_sae = sae if isinstance(sae, LoadedSAE) else None
        sae_map: Optional[Dict[str, LoadedSAE]] = None if single_sae is not None else sae

        # Group features by (sae_id, layer). In the single-SAE overload the
        # sae_id is a constant so this is exactly the prior group-by-layer.
        groups: Dict[Tuple[Optional[str], int], List[FeatureSteeringConfig]] = {}
        for config in feature_configs:
            sid = config.sae_id or default_sae_id
            key = (sid, config.layer)
            groups.setdefault(key, []).append(config)

        handles = []

        for (sid, layer), layer_features in groups.items():
            # Resolve the SAE for THIS group's layer.
            if single_sae is not None:
                group_sae = single_sae
            else:
                group_sae = sae_map.get(sid)
                if group_sae is None:
                    logger.warning(
                        f"[Steering] No SAE for id {sid} (layer {layer}), skipping group"
                    )
                    continue

            # Get target module
            target_module = self._get_target_module(model, layer)

            if target_module is None:
                logger.warning(f"Could not find layer {layer} in model, skipping")
                continue

            # The SAE lives on its hooked LAYER's device. SAEs load onto the
            # placement's first card, before the model exists; on a split model
            # a layer on the other card then copied its steering vector across
            # the PCIe link on every forward pass. On one card this is a no-op.
            self._move_sae_to(
                group_sae,
                module_device(target_module) if isinstance(target_module, nn.Module) else None,
            )

            # Create and register hook with the SAE whose layer matches the group.
            hook_fn = self._create_steering_hook(group_sae, layer_features, scope=scope,
                                                 transform=transform)
            handle = target_module.register_forward_hook(hook_fn)
            handles.append(handle)

            logger.info(
                f"[Steering] Registered hook on layer {layer} (sae={sid}), "
                f"module type: {type(target_module).__name__}, "
                f"features: {[f.feature_idx for f in layer_features]}"
            )

        return handles

    @staticmethod
    def _move_sae_to(sae: LoadedSAE, device: Optional[torch.device]) -> None:
        """Put an SAE on ``device`` (its hooked layer's), recording where it is now.

        Left alone when the layer holds no tensors to take a device from, or the
        SAE is already there. The dtype is not changed: the hook casts the
        steering vector to the hidden state's dtype.
        """
        if device is None or sae.device == str(device):
            return
        sae.model.to(device)
        sae.device = str(device)

    def _needs_cache_disabled(self, model: PreTrainedModel) -> bool:
        """
        Whether this model's KV cache must be disabled when steering hooks are active.

        Steering hooks add a constant vector to each token's residual stream
        independently of other tokens, so a standard (growing) KV cache yields
        output identical to an uncached forward. Only models with a hook-hostile
        cache — Gemma-2's hybrid sliding-window cache is the known case — need the
        cache turned off. Detected by model_type / architecture name so the list
        stays architecture-agnostic and easy to extend.
        """
        config = getattr(model, "config", None)
        if config is None:
            # No config to reason about — be safe and disable.
            return True
        model_type = (getattr(config, "model_type", "") or "").lower()
        arch_names = " ".join(getattr(config, "architectures", []) or []).lower()
        haystack = f"{model_type} {arch_names}"
        return any(marker in haystack for marker in _CACHE_INCOMPATIBLE_MARKERS)

    async def _generate_text(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        prompt: str,
        params: GenerationParams,
        advanced_params: Optional[AdvancedGenerationParams] = None,
        disable_cache: bool = False,
    ) -> Tuple[str, int, int]:
        """
        Generate text using the model.

        CRITICAL: This method resets ALL model state before generation to ensure
        prior prompts have NO influence on the output. Each call is guaranteed
        to start with a clean slate.

        Args:
            model: The transformer model
            tokenizer: The tokenizer
            prompt: Input prompt
            params: Generation parameters
            advanced_params: Optional advanced generation parameters
            disable_cache: If True, disable KV cache (needed for some models with hooks)

        Returns:
            Tuple of (generated_text, token_count, generation_time_ms)
        """
        start_time = time.time()

        # CRITICAL: Reset ALL model state BEFORE generation
        # This ensures prior prompts have absolutely NO influence on this generation
        self._reset_model_state(model)

        # Tokenize - fresh tokenization of ONLY the current prompt
        #
        # MIS-E2E-068(2): the window comes from the MODEL, not a constant.
        #
        # This was `max_length=2048 - params.max_new_tokens`, which ignores the
        # real context window and silently truncates. Two ways it bit: on a
        # model with a larger window it discarded prompt the model could have
        # read, and at the schema-allowed `max_new_tokens=2048` the budget went
        # to zero or negative — so the prompt was cut to nothing and the model
        # generated from an empty context, with no error anywhere.
        #
        # A prompt that genuinely does not fit is now REFUSED rather than
        # quietly shortened: a truncated prompt produces a confident answer to
        # a question the user did not ask.
        # `model` is the function's own parameter. I first wrote `self._model`,
        # which does not exist on this service — models live in the
        # `_loaded_models` cache — so every generation raised
        # `'SteeringService' object has no attribute '_model'` and steering
        # failed outright. Caught in production, not by the suite.
        context_window = getattr(getattr(model, "config", None),
                                 "max_position_embeddings", None) \
            or getattr(tokenizer, "model_max_length", None) or 2048
        # Some tokenizers use a sentinel for "no limit".
        if context_window > 1_000_000:
            context_window = getattr(getattr(model, "config", None),
                                     "max_position_embeddings", 2048)

        prompt_budget = context_window - params.max_new_tokens
        if prompt_budget <= 0:
            raise ValueError(
                f"max_new_tokens={params.max_new_tokens} leaves no room for a "
                f"prompt in this model's {context_window}-token context window. "
                f"Reduce max_new_tokens to at most {context_window - 1}."
            )

        # Inputs go to the EMBEDDING's device. `self._device` is the placement's
        # first card; accelerate fills a split's cards in index order, so on a
        # split the embedding can be on the other card and the lookup fails.
        inputs = tokenizer(prompt, return_tensors="pt").to(input_device(model))
        # Every card the model spans: kernels queued on the second card of a
        # split are not waited for by a synchronize on the first.
        placement = self._placement_for(model)
        sync_devices = [
            d for d in (placement.all_devices if placement is not None else (self._device,))
            if d.type == "cuda"
        ]
        if inputs["input_ids"].shape[-1] > prompt_budget:
            raise ValueError(
                f"Prompt is {inputs['input_ids'].shape[-1]} tokens but only "
                f"{prompt_budget} fit alongside max_new_tokens="
                f"{params.max_new_tokens} in this model's {context_window}-token "
                f"context window. Shorten the prompt or lower max_new_tokens."
            )

        # 057 trap T5: every scoped hook's positions restart at this generation's prompt.
        steering_scope.begin_scope_trackers(model, int(inputs["input_ids"].shape[-1]))

        # Build generation config with sensible defaults
        gen_kwargs = {
            "max_new_tokens": params.max_new_tokens,
            "do_sample": True,
            "temperature": params.temperature,
            "top_p": params.top_p,
            "top_k": params.top_k if params.top_k > 0 else None,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "repetition_penalty": 1.15,  # Default to prevent degenerate repetition
            # CRITICAL: Explicitly pass None to ensure no stale KV cache is used
            "past_key_values": None,
        }

        # Disable the KV cache ONLY for architectures whose cache is actually
        # incompatible with forward hooks. Steering hooks add a fixed vector to
        # every token's hidden state independently, so for a standard KV cache the
        # cached (incremental) forward produces token-identical output to the
        # uncached one — verified on LFM2 (match_ids=True, ~14x faster). The
        # blanket disable was a Gemma-2 workaround: its hybrid sliding-window
        # cache breaks under hooks. Keep it disabled only there; every other
        # model keeps the cache and generates ~10-15x faster. See
        # _needs_cache_disabled().
        if disable_cache and self._needs_cache_disabled(model):
            gen_kwargs["use_cache"] = False
            logger.debug(
                "KV cache disabled for generation (hook-incompatible cache: "
                f"{getattr(getattr(model, 'config', None), 'model_type', '?')})"
            )

        if params.seed is not None:
            torch.manual_seed(params.seed)

        # Override with advanced params if provided
        if advanced_params:
            gen_kwargs["repetition_penalty"] = advanced_params.repetition_penalty
            gen_kwargs["do_sample"] = advanced_params.do_sample

            if advanced_params.stop_sequences:
                # Convert stop sequences to token IDs
                stop_ids = [
                    tokenizer.encode(seq, add_special_tokens=False)
                    for seq in advanced_params.stop_sequences
                ]
                # Use first token of each stop sequence as eos
                additional_eos = [ids[0] for ids in stop_ids if ids]
                if additional_eos:
                    gen_kwargs["eos_token_id"] = [tokenizer.eos_token_id] + additional_eos

        gen_kwargs = resolve_sampling(gen_kwargs)

        # Generate with clean state
        # Use watchdog to monitor for hung generation
        watchdog = get_generation_watchdog()
        # The watchdog's limit scales with THIS generation's tokens (steering_budget).
        watchdog.start_generation(max_new_tokens=params.max_new_tokens)

        try:
            # CRITICAL: Synchronize CUDA before generation to ensure clean state
            # This prevents hung operations from prior calls affecting this one.
            # The model's card, never "the current device".
            for device in sync_devices:
                torch.cuda.synchronize(device)

            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    **gen_kwargs,
                )

            # CRITICAL: Synchronize after generation to ensure completion
            # This prevents async CUDA ops from causing issues in subsequent calls
            for device in sync_devices:
                torch.cuda.synchronize(device)
        finally:
            # Always mark generation as complete (even on error)
            watchdog.end_generation()

        # Decode (only new tokens)
        input_len = inputs["input_ids"].shape[1]
        generated_ids = outputs[0, input_len:]
        generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)

        generation_time_ms = int((time.time() - start_time) * 1000)
        token_count = len(generated_ids)

        # A model that emits EOS immediately yields token_count>0 and, after
        # skip_special_tokens, an EMPTY string. Every layer above reports that
        # as a normal success, which is worse than an error during CALIBRATION:
        # a strength that collapses the model into instant-EOS looks like a
        # clean run, and a sweep reads it as "this strength is fine".
        # Not an exception — an empty generation is real model behaviour, and
        # raising here would abort a sweep partway through.
        if not generated_text.strip():
            logger.warning(
                "Steered generation produced NO text (%d token(s), all "
                "special/whitespace) in %dms. Treat any metric derived from "
                "this sample as invalid — the usual cause is a steering "
                "strength high enough to collapse the output distribution.",
                token_count, generation_time_ms,
            )

        # CRITICAL: Reset state again after generation to ensure clean slate for next call
        self._reset_model_state(model)

        return generated_text, token_count, generation_time_ms

    async def _calculate_perplexity(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        text: str,
    ) -> float:
        """
        Calculate perplexity of generated text.

        Lower perplexity indicates more fluent/likely text.

        Args:
            model: The transformer model
            tokenizer: The tokenizer
            text: Text to evaluate

        Returns:
            Perplexity score
        """
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=2048,
        # The embedding's device, as for generation; the loss inside the model
        # moves the labels to the logits' card itself.
        ).to(input_device(model))

        with torch.no_grad():
            outputs = model(**inputs, labels=inputs["input_ids"])
            loss = outputs.loss

        return math.exp(loss.item())

    async def _calculate_coherence(
        self,
        prompt: str,
        generated: str,
    ) -> Optional[float]:
        """
        Calculate semantic coherence between prompt and generation.

        Uses sentence embeddings to measure how topically related
        the generation is to the prompt.

        Args:
            prompt: Original prompt
            generated: Generated text

        Returns:
            Coherence score (0-1, higher = more coherent), or None when the
            embedding model is unavailable. NEVER a placeholder constant.
        """
        # MIS-E2E-063. This returned the CONSTANT 0.5 when the embedding model
        # was unavailable — and `sentence-transformers` is in neither
        # requirements.txt nor the venv, so the import always failed and every
        # coherence score this product has ever displayed was 0.5.
        #
        # The UI renders it as a measured quality score beside real generated
        # text, so a user comparing steering strengths sees 0.5 at every dial
        # and reads it as "coherence is unaffected by strength" — a finding
        # about the model, manufactured by a missing dependency. A constant must
        # never occupy a field the user reads as a measurement; "not measured"
        # is the honest value and both the schema (`Optional[float]`) and the
        # frontend type (`number | null`) already carry it.
        #
        # `except Exception`, not `except ImportError`: the model downloads on
        # first use, and this deployment is offline — so the *normal* failure
        # here was never an ImportError at all, and it aborted the whole
        # steering request instead of degrading.
        if self._sentence_model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._sentence_model = SentenceTransformer("all-MiniLM-L6-v2")
                self._sentence_model.to(self._device)
            except Exception as exc:
                logger.warning(
                    "Coherence not measured — embedding model unavailable (%s: %s). "
                    "Install sentence-transformers to enable it.",
                    type(exc).__name__, exc,
                )
                return None

        with torch.no_grad():
            embeddings = self._sentence_model.encode(
                [prompt, generated],
                convert_to_tensor=True,
                device=str(self._device),
            )

            # Cosine similarity
            similarity = F.cosine_similarity(
                embeddings[0].unsqueeze(0),
                embeddings[1].unsqueeze(0),
            ).item()

        # Normalize to 0-1 range (cosine similarity is -1 to 1)
        return (similarity + 1) / 2

    async def _calculate_behavioral_score(
        self,
        steered_text: str,
        unsteered_text: str,
        feature_labels: List[str],
    ) -> Optional[float]:
        """
        Calculate behavioral score measuring steering effectiveness.

        Higher score indicates the steering had a noticeable effect
        on the generation while maintaining coherence.

        Args:
            steered_text: Text generated with steering
            unsteered_text: Baseline text without steering
            feature_labels: Labels of steered features for context

        Returns:
            Behavioral score (0-1), or None when it could not be measured.
        """
        # MIS-E2E-063, same field, same rule. This one is worse in kind: the
        # score is meant to say whether steering had an effect, so a constant
        # here reports "steering works, moderately" whatever happened.
        if self._sentence_model is None:
            logger.warning("Behavioral score not measured — embedding model unavailable")
            return None

        with torch.no_grad():
            embeddings = self._sentence_model.encode(
                [steered_text, unsteered_text],
                convert_to_tensor=True,
                device=str(self._device),
            )

            # Measure difference from baseline
            similarity = F.cosine_similarity(
                embeddings[0].unsqueeze(0),
                embeddings[1].unsqueeze(0),
            ).item()

        # Behavioral score: how different is steered from unsteered?
        # We want some difference (indicating steering worked) but not too much
        # (indicating it didn't break the generation)
        difference = 1 - similarity

        # Optimal difference is around 0.3-0.5
        # Score peaks around 0.4 difference
        optimal_diff = 0.4
        score = 1 - abs(difference - optimal_diff) / optimal_diff

        return max(0, min(1, score))

    async def _compute_metrics(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        prompt: str,
        generated_text: str,
        token_count: int,
        generation_time_ms: int,
        unsteered_text: Optional[str] = None,
        feature_labels: Optional[List[str]] = None,
    ) -> GenerationMetrics:
        """
        Compute all metrics for a generation.

        Args:
            model: The transformer model
            tokenizer: The tokenizer
            prompt: Original prompt
            generated_text: Generated text
            token_count: Number of tokens generated
            generation_time_ms: Generation time in milliseconds
            unsteered_text: Optional baseline for behavioral score
            feature_labels: Optional feature labels for behavioral analysis

        Returns:
            GenerationMetrics instance
        """
        # Calculate perplexity
        perplexity = await self._calculate_perplexity(
            model, tokenizer, prompt + " " + generated_text
        )

        # Calculate coherence
        coherence = await self._calculate_coherence(prompt, generated_text)

        # Calculate behavioral score if we have baseline
        behavioral_score = None
        if unsteered_text is not None and feature_labels:
            behavioral_score = await self._calculate_behavioral_score(
                generated_text, unsteered_text, feature_labels
            )

        return GenerationMetrics(
            perplexity=perplexity,
            coherence=coherence,
            behavioral_score=behavioral_score,
            token_count=token_count,
            generation_time_ms=generation_time_ms,
        )

    # ── 057 FR-057.20 to .22, .45: measurement, arms and the unsteered reply perplexity ─────────────────────

    async def _generate_measured(
        self, model, tokenizer, prompt: str, params, advanced_params, layers, scope: str,
    ) -> Tuple[str, int, int, Dict[int, Tuple[Optional[float], int]]]:
        """An UNSTEERED generation that records mean |h| at each of ``layers`` over the positions ``scope``
        selects (FTDD 4.5). Returns (text, tokens, ms, {layer: (h_norm_mean, n_positions)})."""
        meters: Dict[int, steering_scope.HNormMeter] = {}
        handles = []
        for L in sorted(set(int(x) for x in layers)):
            try:
                target = self._get_target_module(model, L)
            except Exception as exc:  # no layer stack: the push then reads not_measured, it is not guessed
                logger.warning("[Steering] no layer %s to measure |h| at: %s", L, exc)
                target = None
            if target is None:
                continue
            meter = steering_scope.HNormMeter(scope, L)
            meters[L] = meter
            handles.append(target.register_forward_hook(meter))
        try:
            text, token_count, gen_time = await self._generate_text(
                model, tokenizer, prompt, params, advanced_params, disable_cache=True)
        finally:
            for h in handles:
                h.remove()
        return text, token_count, gen_time, {L: (m.mean, m.count) for L, m in meters.items()}

    @staticmethod
    def _relative_push_reports(
        configs: List[FeatureSteeringConfig], sae_for, h_norms: Dict[int, Tuple[Optional[float], int]],
        scope: str, transform_name: Optional[str] = None,
    ) -> Tuple[List[Dict[str, Any]], List[str]]:
        """One report per steered layer (FR-057.20, .21). The coefficient is ``multiplier - 1`` (trap T7)."""
        by_layer: Dict[int, List[Tuple[int, float, Any]]] = {}
        for c in configs:
            sae = sae_for(c)
            dec = resolve_decoder_weight(sae.model) if sae is not None else None
            if not isinstance(dec, torch.Tensor) or c.feature_idx >= dec.shape[1]:
                continue
            by_layer.setdefault(int(c.layer), []).append((c.feature_idx, c.multiplier - 1.0, dec[:, c.feature_idx]))
        reports, flags = [], []
        for L, feats in sorted(by_layer.items()):
            h, n = h_norms.get(L, (None, 0))
            r = steering_scope.relative_push(feats, h, layer=L, scope=scope, n_positions=n)
            reports.append(r)
            for f in r["flags"]:
                if f not in flags:
                    flags.append(f)
        return reports, flags

    async def _run_control_arms(
        self, model, tokenizer, prompt: str, params, advanced_params, saes, configs: List[FeatureSteeringConfig],
        *, default_sae_id: Optional[str], scope: str, controls: bool,
    ) -> List[ControlArmOutput]:
        """Each control arm is a generation with the same prompt, seed, scope and strengths, the summed vector per
        layer replaced by the arm's (FR-057.22)."""
        out: List[ControlArmOutput] = []
        for arm, seed in steering_scope.arms_for(controls):
            norms: List[float] = []

            def transform(v, layer, _arm=arm, _seed=seed):
                w = steering_scope.control_arm_vector(_arm, _seed, v, layer)
                norms.append(float(w.detach().float().norm()))
                return w

            self._clear_all_model_hooks(model)
            self._reset_model_state(model)
            handles = self._register_steering_hooks(model, saes, configs, default_sae_id=default_sae_id,
                                                    scope=scope, transform=transform)
            try:
                text, _n, _ms = await self._generate_text(
                    model, tokenizer, prompt, params, advanced_params, disable_cache=True)
            finally:
                for h in handles:
                    h.remove()
                self._reset_model_state(model)
            out.append(ControlArmOutput(arm=arm, seed=seed, text=text,
                                        vector_norm=norms[0] if norms else None))
        return out

    async def _reply_perplexity_unsteered(self, model, tokenizer, prompt: str, reply: str,
                                          handles=()) -> Optional[float]:
        """FR-057.45: remove the steering hooks first, then perplexity of the reply tokens only, given the prompt."""
        for h in handles:
            h.remove()
        try:
            return reply_perplexity(model, tokenizer, prompt, reply)
        except Exception as exc:  # a report, not the result: it reads null rather than failing the generation
            logger.warning("[Steering] reply perplexity not measured: %s", exc)
            return None

    async def generate_comparison(
        self,
        request: SteeringComparisonRequest,
        sae_path: Path,
        model_id: str,
        model_path: Optional[str] = None,
        model_quantization: Optional[str] = None,
        # SAE metadata from database for fallback
        sae_layer: Optional[int] = None,
        sae_d_model: Optional[int] = None,
        sae_n_features: Optional[int] = None,
        sae_architecture: Optional[str] = None,
        # MIS-E2E-064: every referenced SAE, so each feature is decoded through
        # the dictionary trained on ITS layer. None ⇒ single-SAE flow.
        sae_meta_map: Optional[Dict[str, "SaeMeta"]] = None,
        # Progress callback for Celery tasks
        progress_callback: Optional[Callable[[int, str], None]] = None,
    ) -> SteeringComparisonResponse:
        """
        Generate a steering comparison with steered and unsteered outputs.

        Args:
            request: Steering comparison request
            sae_path: Path to the SAE directory
            model_id: Model identifier
            model_path: Optional local model path
            sae_layer: SAE target layer from database
            sae_d_model: Model hidden dimension from database
            sae_n_features: Number of SAE features from database
            sae_architecture: SAE architecture type from database

        Returns:
            SteeringComparisonResponse with all outputs and metrics
        """
        start_time = time.time()
        comparison_id = f"cmp_{uuid4().hex[:12]}"
        model = None  # Track for cleanup

        # Helper for progress emission
        def emit_progress(percent: int, message: str):
            if progress_callback:
                progress_callback(percent, message)

        try:
            # Load SAE and model
            # Multi-GPU Phase 1: choose the card FIRST. The SAEs load onto this
            # service's device before the model does; placing afterwards could
            # put the SAEs and the model on two different cards.
            # Sized with the SAEs, which sit beside the model on its card(s).
            placement = self.place_model(
                model_id, request.gpu, model_path, quantization=model_quantization,
                sae_mb=request_sae_mb(
                    request.sae_id, sae_d_model, sae_n_features,
                    [f.sae_id for f in request.selected_features], sae_meta_map),
            )

            emit_progress(5, "Loading SAE...")
            # CRITICAL: Force reload SAE to avoid corruption from cached state
            sae = await self.load_sae(
                sae_path,
                request.sae_id,
                force_reload=True,
                layer=sae_layer,
                d_model=sae_d_model,
                n_features=sae_n_features,
                architecture=sae_architecture,
                **meta_build_args(sae_meta_map, request.sae_id),
            )

            # MIS-E2E-064. Compare placed its hook at `feature.layer` but always
            # steered through the REQUEST-level SAE, discarding each feature's
            # own `sae_id`. Because `d_model` is uniform across layers the
            # `hidden_dim != sae.d_in` shape guard never fires, so a feature from
            # layer 20's dictionary was decoded through layer 12's SAE and
            # applied at layer 20 — right shape, wrong basis, no error. The
            # combined path was fixed for Feature 015; this one was not.
            steering_saes = {request.sae_id: sae}
            if sae_meta_map:
                steering_saes = await self.resolve_sae_map(
                    request, sae_meta_map, force_reload=True,
                )
                steering_saes.setdefault(request.sae_id, sae)

            emit_progress(15, "Loading model...")
            # CRITICAL: Always force reload the model to avoid corruption from cached state
            # With --pool=solo, the worker doesn't restart between tasks, so cached models
            # can have corrupted state (hooks, KV cache, internal buffers) from prior tasks
            model, tokenizer = await self.load_model(
                model_id, model_path, force_reload=True, placement=placement,
                quantization=model_quantization,
                # Each feature's hook uses its own SAE from the map, or the
                # request's (the multi-strength path hooks that one throughout).
                saes_by_layer=self._saes_by_layer(
                    (f.layer, steering_saes.get(f.sae_id or request.sae_id, sae))
                    for f in request.selected_features),
            )

            # CRITICAL: Clear any stale hooks from previous requests that may have timed out
            # This ensures unsteered baseline is truly unsteered and not contaminated
            # by steering hooks from a previous request that didn't clean up properly
            self._clear_all_model_hooks(model)

            # CRITICAL: Reset all model state to ensure NO context from prior prompts
            # This guarantees each generation starts with a completely clean slate
            self._reset_model_state(model)

            # Use all selected features - duplicates with different strengths are intentional
            # (e.g., same feature at +50 and -50 for A/B comparison)
            # Inject comparison_id into each feature for tracking which job they belong to
            unique_features = [
                SelectedFeature(
                    instance_id=f.instance_id,
                    comparison_id=comparison_id,
                    feature_idx=f.feature_idx,
                    layer=f.layer,
                    strength=f.strength,
                    additional_strengths=f.additional_strengths,
                    label=f.label,
                    color=f.color,
                )
                for f in request.selected_features
            ]

            feature_configs = [
                FeatureSteeringConfig(
                    feature_idx=f.feature_idx,
                    layer=f.layer,
                    strength=f.strength,
                    label=f.label,
                    color=f.color,
                )
                for f in unique_features
            ]

            # Generate unsteered baseline
            unsteered_output = None
            unsteered_text = None

            scope = steering_scope.check_scope(request.scope)
            controls = bool(request.controls)
            h_norms: Dict[int, Tuple[Optional[float], int]] = {}

            if request.include_unsteered:
                emit_progress(20, "Generating unsteered baseline...")
                # Disable KV cache for consistency with steered generation
                # Some models (e.g., Gemma-2) behave differently with/without cache
                # 057 FR-057.20: the unsteered arm also measures |h| at every steered layer.
                text, token_count, gen_time, h_norms = await self._generate_measured(
                    model, tokenizer, request.prompt,
                    request.generation_params,
                    request.advanced_params,
                    [f.layer for f in unique_features], scope,
                )
                unsteered_text = text

                metrics = None
                if request.compute_metrics:
                    metrics = await self._compute_metrics(
                        model, tokenizer, request.prompt,
                        text, token_count, gen_time,
                    )

                unsteered_output = UnsteeredOutput(
                    text=text,
                    metrics=metrics,
                )

            # Check if any feature has additional_strengths (multi-strength mode)
            has_multi_strength = any(
                f.additional_strengths and len(f.additional_strengths) > 0
                for f in unique_features
            )

            if has_multi_strength:
                emit_progress(25, "Generating multi-strength outputs...")
                # Multi-strength mode: generate at multiple strengths per feature
                steered_multi_outputs = await self._generate_multi_strength_outputs(
                    model=model,
                    tokenizer=tokenizer,
                    sae=sae,
                    request=request,
                    unique_features=unique_features,
                    unsteered_text=unsteered_text,
                    progress_callback=progress_callback,
                    scope=scope, h_norms=h_norms, controls=controls,
                )

                # Build metrics summary for multi-strength mode
                metrics_summary = None
                if request.compute_metrics and steered_multi_outputs:
                    first_result = steered_multi_outputs[0].primary_result
                    metrics_summary = {
                        "steered_perplexity": first_result.metrics.perplexity if first_result.metrics else None,
                        "unsteered_perplexity": unsteered_output.metrics.perplexity if unsteered_output and unsteered_output.metrics else None,
                        "coherence": first_result.metrics.coherence if first_result.metrics else None,
                        "behavioral_score": first_result.metrics.behavioral_score if first_result.metrics else None,
                    }

                total_time_ms = int((time.time() - start_time) * 1000)

                return SteeringComparisonResponse(
                    comparison_id=comparison_id,
                    sae_id=request.sae_id,
                    model_id=model_id,
                    prompt=request.prompt,
                    unsteered=unsteered_output,
                    steered=[],  # Empty for multi-strength mode
                    steered_multi=steered_multi_outputs,
                    metrics_summary=metrics_summary,
                    total_time_ms=total_time_ms,
                    created_at=utc_now(),
                    gpu_uuid=placement.uuid, gpu_uuids=placement.gpu_columns()["gpu_uuids"],
                )

            # Single-strength mode: one output per feature (existing behavior)
            emit_progress(25, "Generating steered outputs...")
            steered_outputs = []
            total_features = len(unique_features)

            for feature_idx, feature in enumerate(unique_features):
                # Calculate progress: 25% to 90% range for generation loop
                loop_progress = 25 + int((feature_idx / total_features) * 65)
                emit_progress(loop_progress, f"Generating feature {feature_idx + 1}/{total_features}...")
                # CRITICAL: Clear stale hooks BEFORE registering new ones
                # This prevents hook accumulation from previous iterations
                self._clear_all_model_hooks(model)

                # CRITICAL: Reset model state BEFORE each feature iteration
                # This guarantees NO context from prior prompt/feature affects this generation
                self._reset_model_state(model)

                # Create config for just this feature
                single_feature_config = [
                    FeatureSteeringConfig(
                        feature_idx=feature.feature_idx,
                        layer=feature.layer,
                        strength=feature.strength,
                        label=feature.label,
                        # MIS-E2E-064: carry the feature's OWN SAE. Dropping it
                        # here is what routed every feature through the
                        # request-level dictionary.
                        sae_id=getattr(feature, "sae_id", None),
                    )
                ]

                # Register steering hooks for this single feature (now on clean
                # model). Passing the MAP — not a single SAE — lets
                # `_register_steering_hooks` group by (sae_id, layer) and decode
                # each feature in its own basis; it already did so for combined.
                handles = self._register_steering_hooks(
                    model, steering_saes, single_feature_config,
                    default_sae_id=request.sae_id, scope=scope,
                )

                try:
                    # Generate with steering for this feature
                    # Disable KV cache because some models (e.g., Gemma-2 with hybrid cache)
                    # are incompatible with forward hooks when caching is enabled
                    text, token_count, gen_time = await self._generate_text(
                        model, tokenizer, request.prompt,
                        request.generation_params,
                        request.advanced_params,
                        disable_cache=True,
                    )

                    metrics = None
                    if request.compute_metrics:
                        feature_label = feature.label or f"Feature {feature.feature_idx}"
                        metrics = await self._compute_metrics(
                            model, tokenizer, request.prompt,
                            text, token_count, gen_time,
                            unsteered_text=unsteered_text,
                            feature_labels=[feature_label],
                        )
                        metrics.reply_perplexity_unsteered = await self._reply_perplexity_unsteered(
                            model, tokenizer, request.prompt, text, handles)
                    for handle in handles:
                        handle.remove()

                    sae_for = (lambda c: steering_saes.get(c.sae_id or request.sae_id, sae))
                    reports, flags = self._relative_push_reports(
                        single_feature_config, sae_for, h_norms, scope)
                    arms = await self._run_control_arms(
                        model, tokenizer, request.prompt, request.generation_params, request.advanced_params,
                        steering_saes, single_feature_config, default_sae_id=request.sae_id,
                        scope=scope, controls=controls)

                    steered_outputs.append(SteeredOutput(
                        text=text,
                        feature_config=feature,
                        metrics=metrics,
                        relative_push=reports,
                        arms=arms,
                        flags=flags,
                    ))

                finally:
                    # Clean up hooks
                    for handle in handles:
                        handle.remove()

                    # CRITICAL: Reset state after generation completes or errors
                    # This ensures clean slate for next iteration even if error occurred
                    self._reset_model_state(model)

                    # Clear GPU cache between features to prevent memory fragmentation
                    self.empty_caches()

                logger.debug(
                    f"[Single-Strength] Completed feature {feature_idx + 1}/{len(unique_features)}"
                )

            # Build metrics summary
            metrics_summary = None
            if request.compute_metrics and steered_outputs:
                metrics_summary = {
                    "steered_perplexity": steered_outputs[0].metrics.perplexity if steered_outputs[0].metrics else None,
                    "unsteered_perplexity": unsteered_output.metrics.perplexity if unsteered_output and unsteered_output.metrics else None,
                    "coherence": steered_outputs[0].metrics.coherence if steered_outputs[0].metrics else None,
                    "behavioral_score": steered_outputs[0].metrics.behavioral_score if steered_outputs[0].metrics else None,
                }

            total_time_ms = int((time.time() - start_time) * 1000)

            return SteeringComparisonResponse(
                comparison_id=comparison_id,
                sae_id=request.sae_id,
                model_id=model_id,
                prompt=request.prompt,
                unsteered=unsteered_output,
                steered=steered_outputs,
                steered_multi=None,  # Not in multi-strength mode
                metrics_summary=metrics_summary,
                total_time_ms=total_time_ms,
                created_at=utc_now(),
                gpu_uuid=placement.uuid, gpu_uuids=placement.gpu_columns()["gpu_uuids"],
                scope=scope,
                controls=sorted({a for a, _ in steering_scope.arms_for(controls)}),
                controls_off=not controls,
            )

        except Exception as e:
            logger.error(f"[Steering] Error during generate_comparison: {e}")
            raise

        finally:
            # CRITICAL: Always clean up GPU memory, even on error
            # This prevents zombie processes holding GPU memory
            if model is not None:
                self._clear_all_model_hooks(model)
            self.cleanup_gpu(model)

            # CRITICAL: Ensure model stays on GPU for subsequent requests
            # Memory pressure during generation can sometimes cause drift to CPU
            if model is not None:
                self._ensure_model_on_gpu(model)

            logger.info("[Steering] GPU cleanup completed")

    async def _generate_multi_strength_outputs(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        sae: LoadedSAE,
        request: SteeringComparisonRequest,
        unique_features: List[SelectedFeature],
        unsteered_text: Optional[str],
        progress_callback: Optional[Callable[[int, str], None]] = None,
        scope: str = "all",
        h_norms: Optional[Dict[int, Tuple[Optional[float], int]]] = None,
        controls: bool = False,
    ) -> List[SteeredOutputMulti]:
        """
        Generate outputs for each feature at multiple strength values.

        For each feature that has additional_strengths, generates text at:
        - The primary strength
        - Each additional strength

        CRITICAL: This method ensures complete context isolation between:
        - Different features (outer loop)
        - Different strengths within a feature (inner loop)

        Each generation starts with:
        1. All stale hooks cleared
        2. Model state fully reset (KV cache, internal buffers)
        3. Fresh hook registration
        4. GPU cache cleared

        Args:
            model: The transformer model
            tokenizer: The tokenizer
            sae: Loaded SAE model
            request: Original steering request
            unique_features: List of features (may include same feature_idx/layer with different strengths)
            unsteered_text: Baseline text for metrics comparison

        Returns:
            List of SteeredOutputMulti, one per feature with multi-strength results
        """
        # Helper for progress emission
        def emit_progress(percent: int, message: str):
            if progress_callback:
                progress_callback(percent, message)

        results = []
        total_features = len(unique_features)
        # Calculate total generations for progress tracking
        total_generations = sum(
            1 + len(f.additional_strengths or [])
            for f in unique_features
        )
        generation_count = 0

        for feature_idx, feature in enumerate(unique_features):
            # CRITICAL: Reset model state at START of each feature iteration
            # This ensures no state leakage from previous feature's generations
            self._reset_model_state(model)
            self._clear_all_model_hooks(model)

            # Collect all strengths to test for this feature
            all_strengths = [feature.strength]  # Primary first
            if feature.additional_strengths:
                all_strengths.extend(feature.additional_strengths)

            # Sort strengths for consistent ordering in results
            all_strengths = sorted(all_strengths)

            logger.info(
                f"[Multi-Strength] Generating for feature {feature.feature_idx} "
                f"at strengths: {all_strengths}"
            )

            # Generate for each strength
            strength_results: List[MultiStrengthResult] = []

            for strength_idx, strength in enumerate(all_strengths):
                # Calculate progress: 25% to 90% range
                generation_count += 1
                loop_progress = 25 + int((generation_count / total_generations) * 65)
                emit_progress(
                    loop_progress,
                    f"Feature {feature_idx + 1}/{total_features} @ strength {strength:.1f}"
                )

                # CRITICAL: Clear any stale hooks BEFORE registering new ones
                # This prevents hook accumulation from previous iterations
                self._clear_all_model_hooks(model)

                # CRITICAL: Reset model state BEFORE each strength iteration
                # This guarantees NO context from prior prompt/strength affects this generation
                self._reset_model_state(model)

                # Create feature config with this strength
                single_feature_config = [
                    FeatureSteeringConfig(
                        feature_idx=feature.feature_idx,
                        layer=feature.layer,
                        strength=strength,
                        label=feature.label,
                        color=feature.color,
                    )
                ]

                # Register steering hooks (now on clean model)
                handles = self._register_steering_hooks(model, sae, single_feature_config, scope=scope)

                try:
                    # Generate with this strength
                    text, token_count, gen_time = await self._generate_text(
                        model, tokenizer, request.prompt,
                        request.generation_params,
                        request.advanced_params,
                        disable_cache=True,
                    )

                    metrics = None
                    if request.compute_metrics:
                        feature_label = feature.label or f"Feature {feature.feature_idx}"
                        metrics = await self._compute_metrics(
                            model, tokenizer, request.prompt,
                            text, token_count, gen_time,
                            unsteered_text=unsteered_text,
                            feature_labels=[feature_label],
                        )
                        metrics.reply_perplexity_unsteered = await self._reply_perplexity_unsteered(
                            model, tokenizer, request.prompt, text, handles)

                    strength_results.append(MultiStrengthResult(
                        strength=strength,
                        text=text,
                        metrics=metrics,
                    ))

                finally:
                    # Clean up hooks
                    for handle in handles:
                        handle.remove()

                    # CRITICAL: Reset state after generation completes or errors
                    # This ensures clean slate for next iteration even if error occurred
                    self._reset_model_state(model)

                    # Clear GPU cache between iterations to prevent memory fragmentation
                    self.empty_caches()

                logger.debug(
                    f"[Multi-Strength] Completed strength {strength_idx + 1}/{len(all_strengths)} "
                    f"for feature {feature.feature_idx}"
                )

            # Find primary result (matches original strength)
            primary_idx = all_strengths.index(feature.strength)
            primary_result = strength_results[primary_idx]
            additional_results = [r for i, r in enumerate(strength_results) if i != primary_idx]

            # 057 FR-057.20, .22: the push and the control arms at the PRIMARY strength.
            primary_config = [FeatureSteeringConfig(feature_idx=feature.feature_idx, layer=feature.layer,
                                                    strength=feature.strength, label=feature.label)]
            reports, flags = self._relative_push_reports(primary_config, lambda _c: sae, h_norms or {}, scope)
            arms = await self._run_control_arms(
                model, tokenizer, request.prompt, request.generation_params, request.advanced_params,
                sae, primary_config, default_sae_id=None, scope=scope, controls=controls)
            results.append(SteeredOutputMulti(
                feature_config=feature,
                primary_result=primary_result,
                additional_results=additional_results,
                relative_push=reports,
                arms=arms,
                flags=flags,
            ))

            # Clear GPU cache between features
            self.empty_caches()

        return results

    async def generate_strength_sweep(
        self,
        request: SteeringStrengthSweepRequest,
        sae_path: Path,
        model_id: str,
        model_path: Optional[str] = None,
        model_quantization: Optional[str] = None,
        # SAE metadata from database for fallback
        sae_layer: Optional[int] = None,
        sae_d_model: Optional[int] = None,
        sae_n_features: Optional[int] = None,
        sae_architecture: Optional[str] = None,
        sae_meta_map: Optional[Dict[str, Any]] = None,
        # Progress callback for Celery tasks
        progress_callback: Optional[Callable[[int, str], None]] = None,
    ) -> StrengthSweepResponse:
        """
        Generate a strength sweep testing multiple steering strengths.

        Args:
            request: Strength sweep request
            sae_path: Path to the SAE directory
            model_id: Model identifier
            model_path: Optional local model path
            sae_layer: SAE target layer from database
            sae_d_model: Model hidden dimension from database
            sae_n_features: Number of SAE features from database
            sae_architecture: SAE architecture type from database

        Returns:
            StrengthSweepResponse with results for each strength
        """
        start_time = time.time()
        sweep_id = f"sweep_{uuid4().hex[:12]}"
        model = None  # Track for cleanup

        # Helper for progress emission
        def emit_progress(percent: int, message: str):
            if progress_callback:
                progress_callback(percent, message)

        try:
            # Load SAE and model
            # Multi-GPU Phase 1: choose the card FIRST. The SAEs load onto this
            # service's device before the model does; placing afterwards could
            # put the SAEs and the model on two different cards.
            # Sized with its SAE, which sits beside the model on its card(s).
            placement = self.place_model(
                model_id, request.gpu, model_path, quantization=model_quantization,
                sae_mb=request_sae_mb(request.sae_id, sae_d_model, sae_n_features),
            )

            emit_progress(5, "Loading SAE...")
            # CRITICAL: Force reload SAE to avoid corruption from cached state
            sae = await self.load_sae(
                sae_path,
                request.sae_id,
                force_reload=True,
                layer=sae_layer,
                d_model=sae_d_model,
                n_features=sae_n_features,
                architecture=sae_architecture,
                **meta_build_args(sae_meta_map, request.sae_id),
            )
            emit_progress(15, "Loading model...")
            # CRITICAL: Always force reload the model to avoid corruption from cached state
            model, tokenizer = await self.load_model(
                model_id, model_path, force_reload=True, placement=placement,
                quantization=model_quantization,
                # Every strength hooks this one SAE at the swept layer.
                saes_by_layer=self._saes_by_layer([(request.layer, sae)]),
            )

            # CRITICAL: Clear any stale hooks from previous requests that may have timed out
            # This ensures unsteered baseline is truly unsteered
            self._clear_all_model_hooks(model)

            # CRITICAL: Reset all model state to ensure NO context from prior prompts
            self._reset_model_state(model)

            emit_progress(20, "Generating unsteered baseline...")
            # Generate unsteered baseline
            # Disable KV cache for consistency - some models behave differently with/without cache
            scope = steering_scope.check_scope(request.scope)
            controls = bool(request.controls)
            # 057 FR-057.20/.44: the unsteered arm measures |h| at the swept layer over the scoped positions.
            text, token_count, gen_time, h_norms = await self._generate_measured(
                model, tokenizer, request.prompt,
                request.generation_params, None, [request.layer], scope,
            )
            residual_norm = h_norms.get(int(request.layer), (None, 0))[0]

            unsteered_metrics = await self._compute_metrics(
                model, tokenizer, request.prompt,
                text, token_count, gen_time,
            )

            unsteered = UnsteeredOutput(
                text=text,
                metrics=unsteered_metrics,
            )

            # Generate for each strength value
            emit_progress(25, "Starting strength sweep...")
            results = []
            total_strengths = len(request.strength_values)

            for strength_idx, strength in enumerate(request.strength_values):
                # Calculate progress: 25% to 90% range
                loop_progress = 25 + int((strength_idx / total_strengths) * 65)
                emit_progress(loop_progress, f"Testing strength {strength_idx + 1}/{total_strengths}: {strength:.1f}")

                # CRITICAL: Clear stale hooks BEFORE registering new ones
                # This prevents hook accumulation from previous iterations
                self._clear_all_model_hooks(model)

                # CRITICAL: Reset model state BEFORE each strength iteration
                # This guarantees NO context from prior prompt/strength affects this generation
                self._reset_model_state(model)

                # Create feature config
                feature_config = FeatureSteeringConfig(
                    feature_idx=request.feature_idx,
                    layer=request.layer,
                    strength=strength,
                )

                # Register hook (now on clean model)
                handles = self._register_steering_hooks(model, sae, [feature_config], scope=scope)

                try:
                    # Disable KV cache for consistency with unsteered generation
                    text, token_count, gen_time = await self._generate_text(
                        model, tokenizer, request.prompt,
                        request.generation_params,
                        disable_cache=True,
                    )

                    metrics = await self._compute_metrics(
                        model, tokenizer, request.prompt,
                        text, token_count, gen_time,
                        unsteered_text=unsteered.text,
                        feature_labels=[f"Feature {request.feature_idx}"],
                    )
                    # FR-057.45: the reply under the model with every steering hook removed.
                    metrics.reply_perplexity_unsteered = await self._reply_perplexity_unsteered(
                        model, tokenizer, request.prompt, text, handles)

                    reports, flags = self._relative_push_reports(
                        [feature_config], lambda _c: sae, h_norms, scope)
                    report = reports[0] if reports else None
                    if report is None:
                        raise SteeringHookError(
                            f"feature {request.feature_idx} has no decoder column; the sweep cannot report its scale")
                    arms = await self._run_control_arms(
                        model, tokenizer, request.prompt, request.generation_params, None,
                        sae, [feature_config], default_sae_id=None, scope=scope, controls=controls)

                    results.append(StrengthSweepResult(
                        strength=strength,
                        text=text,
                        metrics=metrics,
                        relative_push=report["relative_push"],
                        residual_norm=residual_norm,
                        decoder_norm=report["features"][0]["decoder_norm"],
                        flags=flags,
                        arms=arms,
                    ))

                finally:
                    # Clean up hooks
                    for handle in handles:
                        handle.remove()

                    # CRITICAL: Reset state after generation completes or errors
                    # This ensures clean slate for next iteration even if error occurred
                    self._reset_model_state(model)

                    # Clear GPU cache between iterations to prevent memory fragmentation
                    self.empty_caches()

                logger.debug(
                    f"[Strength Sweep] Completed strength {strength_idx + 1}/{len(request.strength_values)}"
                )

            total_time_ms = int((time.time() - start_time) * 1000)

            return StrengthSweepResponse(
                sweep_id=sweep_id,
                sae_id=request.sae_id,
                model_id=model_id,
                prompt=request.prompt,
                feature_idx=request.feature_idx,
                layer=request.layer,
                unsteered=unsteered,
                results=results,
                total_time_ms=total_time_ms,
                created_at=utc_now(),
                gpu_uuid=placement.uuid, gpu_uuids=placement.gpu_columns()["gpu_uuids"],
                scope=scope,
                controls=sorted({a for a, _ in steering_scope.arms_for(controls)}),
                controls_off=not controls,
            )

        except Exception as e:
            logger.error(f"[Strength Sweep] Error during generate_strength_sweep: {e}")
            raise

        finally:
            # CRITICAL: Always clean up GPU memory on all GPUs, even on error
            # This prevents zombie processes holding GPU memory
            if model is not None:
                self._clear_all_model_hooks(model)
            self.cleanup_gpu(model)

            # CRITICAL: Ensure model stays on GPU for subsequent requests
            # Memory pressure during generation can sometimes cause drift to CPU
            if model is not None:
                self._ensure_model_on_gpu(model)

            logger.info("[Strength Sweep] GPU cleanup completed")

    async def generate_combined(
        self,
        request: CombinedSteeringRequest,
        sae_path: Path,
        model_id: str,
        model_path: Optional[str] = None,
        model_quantization: Optional[str] = None,
        # SAE metadata from database for fallback
        sae_layer: Optional[int] = None,
        sae_d_model: Optional[int] = None,
        sae_n_features: Optional[int] = None,
        sae_architecture: Optional[str] = None,
        # Feature 015: load metadata for EVERY distinct sae_id the request
        # references ({sae_id -> SaeMeta}). None ⇒ single-SAE flow, built from
        # the scalar sae_* params below → byte-identical to the pre-015 path.
        sae_meta_map: Optional[Dict[str, "SaeMeta"]] = None,
        # Progress callback for Celery tasks
        progress_callback: Optional[Callable[[int, str], None]] = None,
    ) -> CombinedSteeringResponse:
        """
        Generate text with ALL selected features applied simultaneously.

        Unlike generate_comparison which tests each feature separately, this method
        applies all features together in a single generation pass. This enables:
        - Testing synergistic effects (e.g., "formal" + "positive" = professional tone)
        - Creating complex behavioral changes with multiple influences
        - Exploring feature interactions and emergent behaviors

        The steering vectors from all features are accumulated and applied at once:
            total_steering = Σ (strength_i × decoder_direction_i)

        Args:
            request: Combined steering request with multiple features
            sae_path: Path to the SAE directory
            model_id: Model identifier
            model_path: Optional local model path
            sae_layer: SAE target layer from database
            sae_d_model: Model hidden dimension from database
            sae_n_features: Number of SAE features from database
            sae_architecture: SAE architecture type from database
            progress_callback: Optional callback for progress updates

        Returns:
            CombinedSteeringResponse with combined output and optional baseline
        """
        start_time = time.time()
        combined_id = f"cmb_{uuid4().hex[:12]}"
        model = None  # Track for cleanup

        # Helper for progress emission
        def emit_progress(percent: int, message: str):
            if progress_callback:
                progress_callback(percent, message)

        try:
            # Build the per-SAE load metadata. Absent a caller-supplied map
            # (single-SAE flow), synthesize a one-entry map from the scalar
            # params so downstream code takes the identical multi-SAE codepath
            # with N=1 — no behavioural fork.
            if sae_meta_map is None:
                sae_meta_map = {
                    request.sae_id: SaeMeta(
                        sae_id=request.sae_id,
                        sae_path=str(sae_path),
                        layer=sae_layer,
                        d_model=sae_d_model,
                        n_features=sae_n_features,
                        architecture=sae_architecture,
                    )
                }

            # Load EVERY distinct SAE the request references and validate that
            # each feature's layer matches its SAE. The request-level SAE is
            # force-reloaded (as before) to dodge cached-state corruption;
            # additional SAEs use the cache when resident.
            # Multi-GPU Phase 1: choose the card FIRST. The SAEs load onto this
            # service's device before the model does; placing afterwards could
            # put the SAEs and the model on two different cards.
            # Sized with the SAEs, which sit beside the model on its card(s).
            placement = self.place_model(
                model_id, request.gpu, model_path, quantization=model_quantization,
                sae_mb=request_sae_mb(
                    request.sae_id, sae_d_model, sae_n_features,
                    [f.sae_id for f in request.selected_features], sae_meta_map),
            )

            emit_progress(5, "Loading SAE(s)...")
            sae_map = await self.resolve_sae_map(
                request, sae_meta_map, force_reload=True,
            )
            # Preserve the historical `sae` local for the single-SAE path so the
            # rest of this method reads unchanged when only one SAE is used.
            sae = sae_map[request.sae_id]

            # Resolve each feature's SAE id ONCE (feature.sae_id ?? request-level)
            # — this is the source of truth threaded into both the hook configs
            # and the applied-summary, so features_applied[].sae_id reflects the
            # SAE actually used at hook time, never merely the request. Resolved
            # before the load, which maps a split around each layer's SAE.
            resolved_sae_ids = [
                (f.sae_id or request.sae_id) for f in request.selected_features
            ]

            emit_progress(15, "Loading model...")
            # CRITICAL: Always force reload the model to avoid corruption from cached state
            model, tokenizer = await self.load_model(
                model_id, model_path, force_reload=True, placement=placement,
                quantization=model_quantization,
                saes_by_layer=self._saes_by_layer(
                    (f.layer, sae_map.get(sid))
                    for f, sid in zip(request.selected_features, resolved_sae_ids)),
            )

            # CRITICAL: Clear any stale hooks from previous requests
            self._clear_all_model_hooks(model)

            # CRITICAL: Reset all model state to ensure NO context from prior prompts
            self._reset_model_state(model)

            # Build list of applied features for response (sae_id = the config
            # used at hook time — Feature 015 source of truth).
            features_applied = [
                CombinedFeatureApplied(
                    feature_idx=f.feature_idx,
                    layer=f.layer,
                    sae_id=sid,
                    strength=f.strength,
                    label=f.label,
                    color=f.color,
                )
                for f, sid in zip(request.selected_features, resolved_sae_ids)
            ]

            # Calculate total steering strength (sum of absolute values)
            total_steering_strength = sum(abs(f.strength) for f in request.selected_features)

            # Generate unsteered baseline (if requested)
            baseline_output = None
            baseline_metrics = None
            baseline_text = None

            scope = steering_scope.check_scope(request.scope)
            controls = bool(request.controls)
            h_norms: Dict[int, Tuple[Optional[float], int]] = {}
            if request.include_baseline:
                emit_progress(25, "Generating unsteered baseline...")
                # Disable KV cache for consistency with steered generation
                # 057 FR-057.20: measured on the unsteered arm at every steered layer.
                text, token_count, gen_time, h_norms = await self._generate_measured(
                    model, tokenizer, request.prompt,
                    request.generation_params,
                    request.advanced_params,
                    [f.layer for f in request.selected_features], scope,
                )
                baseline_text = text
                baseline_output = text

                if request.compute_metrics:
                    baseline_metrics = await self._compute_metrics(
                        model, tokenizer, request.prompt,
                        text, token_count, gen_time,
                    )

            # Build feature configs for ALL features together
            emit_progress(50, f"Generating with {len(request.selected_features)} features combined...")

            # CRITICAL: Clear stale hooks before registering new ones
            self._clear_all_model_hooks(model)

            # CRITICAL: Reset model state before combined generation
            self._reset_model_state(model)

            # Create configs for ALL features, threading each feature's resolved
            # SAE id so _register_steering_hooks groups by (sae_id, layer) and
            # steers each feature through its OWN layer's SAE.
            all_feature_configs = [
                FeatureSteeringConfig(
                    feature_idx=f.feature_idx,
                    layer=f.layer,
                    strength=f.strength,
                    label=f.label,
                    color=f.color,
                    sae_id=sid,
                )
                for f, sid in zip(request.selected_features, resolved_sae_ids)
            ]

            # Register steering hooks for ALL features at once.
            # The existing _create_steering_hook already accumulates multiple
            # features. When exactly one SAE is referenced we pass the single
            # LoadedSAE so the hook path is byte-identical to the pre-015 flow;
            # when several are referenced we pass the whole map + the request's
            # default id so each (sae_id, layer) group steers through its own SAE.
            steer_saes = sae if len(sae_map) == 1 else sae_map
            steer_default = None if len(sae_map) == 1 else request.sae_id
            if len(sae_map) == 1:
                handles = self._register_steering_hooks(model, sae, all_feature_configs, scope=scope)
            else:
                handles = self._register_steering_hooks(
                    model, sae_map, all_feature_configs,
                    default_sae_id=request.sae_id, scope=scope,
                )

            try:
                # Generate with ALL features applied simultaneously
                combined_text, token_count, gen_time = await self._generate_text(
                    model, tokenizer, request.prompt,
                    request.generation_params,
                    request.advanced_params,
                    disable_cache=True,
                )

                # Compute metrics for combined output
                combined_metrics = None
                if request.compute_metrics:
                    feature_labels = [
                        f.label or f"Feature {f.feature_idx}"
                        for f in request.selected_features
                    ]
                    combined_metrics = await self._compute_metrics(
                        model, tokenizer, request.prompt,
                        combined_text, token_count, gen_time,
                        unsteered_text=baseline_text,
                        feature_labels=feature_labels,
                    )
                    combined_metrics.reply_perplexity_unsteered = await self._reply_perplexity_unsteered(
                        model, tokenizer, request.prompt, combined_text, handles)

            finally:
                # Clean up hooks
                for handle in handles:
                    handle.remove()

                # CRITICAL: Reset state after generation
                self._reset_model_state(model)

                # Clear GPU cache
                self.empty_caches()

            reports, flags = self._relative_push_reports(
                all_feature_configs, lambda cfg: sae_map.get(cfg.sae_id or request.sae_id, sae), h_norms, scope)
            arms = await self._run_control_arms(
                model, tokenizer, request.prompt, request.generation_params, request.advanced_params,
                steer_saes, all_feature_configs, default_sae_id=steer_default, scope=scope, controls=controls)

            emit_progress(90, "Finalizing results...")

            total_time_ms = int((time.time() - start_time) * 1000)

            logger.info(
                f"[Combined Steering] Generated with {len(request.selected_features)} features "
                f"(total strength: {total_steering_strength:.1f}) in {total_time_ms}ms"
            )

            return CombinedSteeringResponse(
                combined_id=combined_id,
                sae_id=request.sae_id,
                model_id=model_id,
                prompt=request.prompt,
                combined_output=combined_text,
                features_applied=features_applied,
                baseline_output=baseline_output,
                combined_metrics=combined_metrics,
                baseline_metrics=baseline_metrics,
                total_steering_strength=total_steering_strength,
                total_time_ms=total_time_ms,
                created_at=utc_now(),
                gpu_uuid=placement.uuid, gpu_uuids=placement.gpu_columns()["gpu_uuids"],
                relative_push=reports, arms=arms, flags=flags,
                scope=scope,
                controls=sorted({a for a, _ in steering_scope.arms_for(controls)}),
                controls_off=not controls,
            )

        except Exception as e:
            logger.error(f"[Combined Steering] Error during generate_combined: {e}")
            raise

        finally:
            # CRITICAL: Always clean up GPU memory, even on error
            if model is not None:
                self._clear_all_model_hooks(model)
            self.cleanup_gpu(model)

            # CRITICAL: Ensure model stays on GPU for subsequent requests
            if model is not None:
                self._ensure_model_on_gpu(model)

            logger.info("[Combined Steering] GPU cleanup completed")

    def unload_sae(self, sae_id: str) -> bool:
        """
        Unload a cached SAE from memory and clean up GPU.

        Args:
            sae_id: SAE identifier

        Returns:
            True if unloaded, False if not found
        """
        if sae_id not in self._loaded_saes:
            logger.info(f"[Unload SAE] SAE {sae_id} not in cache")
            return False

        try:
            loaded_sae = self._loaded_saes.pop(sae_id)

            # Move SAE model to CPU first (helps with GPU memory release)
            try:
                if hasattr(loaded_sae.model, 'to'):
                    loaded_sae.model.to("cpu")
            except Exception:
                pass

            # Delete reference
            del loaded_sae

            # Clean up GPU
            self.cleanup_gpu()

            logger.info(f"[Unload SAE] SAE {sae_id} unloaded and GPU cleaned")
            return True

        except Exception as e:
            logger.error(f"[Unload SAE] Error unloading SAE {sae_id}: {e}")
            self.cleanup_gpu()
            return False

    def unload_all_saes(self) -> int:
        """
        Unload all cached SAEs and clean GPU memory.

        Returns:
            Number of SAEs unloaded
        """
        sae_ids = list(self._loaded_saes.keys())
        count = 0

        for sae_id in sae_ids:
            if self.unload_sae(sae_id):
                count += 1

        # Final cleanup
        self.cleanup_gpu()
        logger.info(f"[Unload SAE] Unloaded {count} SAEs, GPU cleaned")
        return count

    def unload_all(self) -> Dict[str, int]:
        """
        Unload all cached models and SAEs, clean all GPUs.

        Returns:
            Dictionary with counts of unloaded models and SAEs
        """
        models_unloaded = self.unload_all_models()
        saes_unloaded = self.unload_all_saes()

        # Final comprehensive cleanup on all GPUs
        self.cleanup_gpu()

        logger.info(
            f"[Unload All] Unloaded {models_unloaded} models, "
            f"{saes_unloaded} SAEs, all GPUs cleaned"
        )

        return {
            "models_unloaded": models_unloaded,
            "saes_unloaded": saes_unloaded,
        }

    def _get_system_vram_usage_gb(self) -> float:
        """
        VRAM used on the card steering's model is on, by ALL processes.

        Read from NVML by the card's UUID (as System Monitor reads it). It read
        NVML index 0 — a different card from the model's whenever steering ran
        anywhere else. Falls back to this process's allocation on that card if
        NVML is unavailable.

        Returns:
            VRAM usage in GB; 0.0 before anything has been placed on a GPU,
            since steering then holds no card to report.
        """
        placement = self._placement
        if placement is None or placement.card is None:
            return 0.0
        try:
            import pynvml
            pynvml.nvmlInit()
            try:
                # Summed over every card of a split: the first card alone
                # under-reported a split model by the share on the other card,
                # so a clear-cache looked like it freed less than it did.
                return sum(
                    pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByUUID(card.uuid)).used
                    for card in placement.all_cards
                ) / (1024 ** 3)
            finally:
                pynvml.nvmlShutdown()
        except Exception as e:
            logger.debug(f"pynvml unavailable, falling back to torch: {e}")
            # Fallback to torch (only measures current process)
            if torch.cuda.is_available():
                return sum(
                    torch.cuda.memory_allocated(device) for device in placement.all_devices
                ) / (1024 ** 3)
            return 0.0

    def clear_cache(self) -> dict:
        """
        Clear all cached models and SAEs and free GPU memory system-wide.

        This aggressively clears ALL GPU memory, not just what this service loaded.
        Includes clearing other services' caches and forcing full CUDA cleanup.

        Returns:
            Dict with clearing results including VRAM usage info.
        """
        import gc

        # Get system-wide VRAM usage before clearing (using pynvml like System Monitor)
        vram_before_gb = self._get_system_vram_usage_gb()

        # Log what we're clearing from steering service
        sae_count = len(self._loaded_saes)
        model_count = len(self._loaded_models)
        logger.info(f"Clearing steering cache: {sae_count} SAEs, {model_count} models")

        # Move models to CPU before clearing to help with memory release
        for model_id, (model, tokenizer) in list(self._loaded_models.items()):
            try:
                # One card: to the CPU. A split model: hooks detached, not moved.
                self._release_model(model, self._model_placements.get(model_id))
                del model
                del tokenizer
            except Exception as e:
                logger.warning(f"Error moving model {model_id} to CPU: {e}")

        # Clear SAEs
        for sae_id, loaded_sae in list(self._loaded_saes.items()):
            try:
                if hasattr(loaded_sae, 'model'):
                    loaded_sae.model.cpu()
                    del loaded_sae.model
            except Exception as e:
                logger.warning(f"Error clearing SAE {sae_id}: {e}")

        # The cards to release, read before the dictionaries forget them.
        devices = self.cuda_devices()

        # Clear the dictionaries
        self._loaded_saes.clear()
        self._loaded_models.clear()
        self._model_placements.clear()
        self._sentence_model = None

        # Count stray GPU objects (for reporting)
        stray_count = self._count_gpu_objects()

        # Force aggressive garbage collection
        for _ in range(5):
            gc.collect()

        # Clear CUDA cache
        if torch.cuda.is_available():
            for device in devices:
                with torch.cuda.device(device):
                    torch.cuda.synchronize(device)
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
            if hasattr(torch.cuda, 'ipc_collect'):
                torch.cuda.ipc_collect()

        # Get system-wide VRAM usage after clearing
        vram_after_gb = self._get_system_vram_usage_gb()
        vram_freed = max(0, vram_before_gb - vram_after_gb)

        logger.info(f"Cache clear: freed {vram_freed:.2f} GB, {vram_after_gb:.2f} GB remaining")

        was_already_clear = model_count == 0 and sae_count == 0 and stray_count == 0

        return {
            "models_unloaded": model_count,
            "saes_unloaded": sae_count,
            "stray_objects_found": stray_count,
            "vram_before_gb": round(vram_before_gb, 2),
            "vram_after_gb": round(vram_after_gb, 2),
            "vram_freed_gb": round(vram_freed, 2),
            "was_already_clear": was_already_clear,
            "needs_restart": vram_after_gb > 1.0 and vram_freed < 0.5,
        }

    def _count_gpu_objects(self) -> int:
        """
        Count GPU objects that might be holding VRAM (for diagnostic purposes).

        Returns:
            Number of GPU objects found
        """
        import gc

        count = 0

        model_classes = {
            'PreTrainedModel', 'LlamaForCausalLM', 'Gemma2ForCausalLM',
            'GPT2LMHeadModel', 'PhiForCausalLM', 'MistralForCausalLM',
            'Qwen2ForCausalLM', 'SparseAutoencoder', 'JumpReLUSAE',
            'GemmaForCausalLM', 'Gemma2Model', 'AutoModelForCausalLM',
        }

        for obj in gc.get_objects():
            try:
                if not hasattr(obj, '__class__'):
                    continue

                class_name = obj.__class__.__name__

                if class_name in model_classes:
                    logger.info(f"Found stray model: {class_name}")
                    count += 1
                elif class_name == 'Tensor' and hasattr(obj, 'device'):
                    if obj.device.type == 'cuda':
                        count += 1

            except (ReferenceError, TypeError, RuntimeError, OSError, AttributeError):
                pass

        return count


    # =========================================================================
    # SYNCHRONOUS WRAPPERS FOR CELERY TASKS
    # =========================================================================

    def generate_comparison_sync(
        self,
        request_dict: Dict[str, Any],
        sae_path: str,
        model_id: str,
        model_path: Optional[str] = None,
        model_quantization: Optional[str] = None,
        sae_layer: Optional[int] = None,
        sae_d_model: Optional[int] = None,
        sae_n_features: Optional[int] = None,
        sae_architecture: Optional[str] = None,
        # MIS-E2E-064: JSON {sae_id -> SaeMeta} from the endpoint.
        sae_meta_map: Optional[Dict[str, Dict[str, Any]]] = None,
        progress_callback: Optional[Callable[[int, str], None]] = None,
    ) -> Dict[str, Any]:
        """
        Synchronous wrapper for generate_comparison.

        Used by Celery tasks where async is not needed. Converts request dict
        to Pydantic model and runs the async method synchronously.

        Args:
            request_dict: Serialized SteeringComparisonRequest as dict
            sae_path: Path to SAE weights file
            model_id: Model identifier for HuggingFace loading
            model_path: Optional local path to model weights
            sae_layer: SAE layer index
            sae_d_model: SAE model dimension
            sae_n_features: Number of SAE features
            sae_architecture: SAE architecture type
            progress_callback: Optional callback for progress updates (percent, message)

        Returns:
            Dict representation of SteeringComparisonResponse
        """
        # Convert request_dict back to Pydantic model
        request = SteeringComparisonRequest(**request_dict)

        # MIS-E2E-064: rehydrate the SaeMeta map so each feature can steer
        # through its own layer's dictionary.
        meta_map: Optional[Dict[str, SaeMeta]] = None
        if sae_meta_map:
            meta_map = {sid: SaeMeta(**meta) for sid, meta in sae_meta_map.items()}

        # Run the async method synchronously
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            result = loop.run_until_complete(
                self.generate_comparison(
                    request=request,
                    sae_path=Path(sae_path),
                    model_id=model_id,
                    model_path=model_path,
                    model_quantization=model_quantization,
                    sae_layer=sae_layer,
                    sae_d_model=sae_d_model,
                    sae_n_features=sae_n_features,
                    sae_architecture=sae_architecture,
                    sae_meta_map=meta_map,
                    progress_callback=progress_callback,
                )
            )
            # Convert Pydantic model to dict for JSON serialization
            return result.model_dump(mode="json")
        finally:
            loop.close()

    def generate_strength_sweep_sync(
        self,
        request_dict: Dict[str, Any],
        sae_path: str,
        model_id: str,
        model_path: Optional[str] = None,
        model_quantization: Optional[str] = None,
        sae_layer: Optional[int] = None,
        sae_d_model: Optional[int] = None,
        sae_n_features: Optional[int] = None,
        sae_architecture: Optional[str] = None,
        sae_meta_map: Optional[Dict[str, Dict[str, Any]]] = None,
        progress_callback: Optional[Callable[[int, str], None]] = None,
    ) -> Dict[str, Any]:
        """
        Synchronous wrapper for generate_strength_sweep.

        Used by Celery tasks where async is not needed.

        Args:
            request_dict: Serialized SteeringStrengthSweepRequest as dict
            sae_path: Path to SAE weights file
            model_id: Model identifier for HuggingFace loading
            model_path: Optional local path to model weights
            sae_layer: SAE layer index
            sae_d_model: SAE model dimension
            sae_n_features: Number of SAE features
            sae_architecture: SAE architecture type
            progress_callback: Optional callback for progress updates (percent, message)

        Returns:
            Dict representation of StrengthSweepResponse
        """
        # Convert request_dict back to Pydantic model
        request = SteeringStrengthSweepRequest(**request_dict)

        # Run the async method synchronously
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            result = loop.run_until_complete(
                self.generate_strength_sweep(
                    request=request,
                    sae_path=Path(sae_path),
                    model_id=model_id,
                    model_path=model_path,
                    model_quantization=model_quantization,
                    sae_layer=sae_layer,
                    sae_d_model=sae_d_model,
                    sae_n_features=sae_n_features,
                    sae_architecture=sae_architecture,
                    sae_meta_map=sae_meta_map,
                    progress_callback=progress_callback,
                )
            )
            # Convert Pydantic model to dict for JSON serialization
            return result.model_dump(mode="json")
        finally:
            loop.close()

    def generate_combined_sync(
        self,
        request_dict: Dict[str, Any],
        sae_path: str,
        model_id: str,
        model_path: Optional[str] = None,
        model_quantization: Optional[str] = None,
        sae_layer: Optional[int] = None,
        sae_d_model: Optional[int] = None,
        sae_n_features: Optional[int] = None,
        sae_architecture: Optional[str] = None,
        # Feature 015: JSON-serializable {sae_id -> SaeMeta-as-dict} for every
        # distinct SAE the request references. None ⇒ single-SAE flow.
        sae_meta_map: Optional[Dict[str, Dict[str, Any]]] = None,
        progress_callback: Optional[Callable[[int, str], None]] = None,
    ) -> Dict[str, Any]:
        """
        Synchronous wrapper for generate_combined.

        Used by Celery tasks where async is not needed. Converts request dict
        to Pydantic model and runs the async method synchronously.

        Args:
            request_dict: Serialized CombinedSteeringRequest as dict
            sae_path: Path to SAE weights file
            model_id: Model identifier for HuggingFace loading
            model_path: Optional local path to model weights
            sae_layer: SAE layer index
            sae_d_model: SAE model dimension
            sae_n_features: Number of SAE features
            sae_architecture: SAE architecture type
            sae_meta_map: Feature 015 — {sae_id -> SaeMeta dict} for multi-SAE
                requests; None keeps the byte-identical single-SAE path.
            progress_callback: Optional callback for progress updates (percent, message)

        Returns:
            Dict representation of CombinedSteeringResponse
        """
        # Convert request_dict back to Pydantic model
        request = CombinedSteeringRequest(**request_dict)

        # Rehydrate the SaeMeta map (if any) from its JSON dict form.
        meta_map: Optional[Dict[str, SaeMeta]] = None
        if sae_meta_map:
            meta_map = {
                sid: SaeMeta(**meta) for sid, meta in sae_meta_map.items()
            }

        # Run the async method synchronously
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            result = loop.run_until_complete(
                self.generate_combined(
                    request=request,
                    sae_path=Path(sae_path),
                    model_id=model_id,
                    model_path=model_path,
                    model_quantization=model_quantization,
                    sae_layer=sae_layer,
                    sae_d_model=sae_d_model,
                    sae_n_features=sae_n_features,
                    sae_architecture=sae_architecture,
                    sae_meta_map=meta_map,
                    progress_callback=progress_callback,
                )
            )
            # Convert Pydantic model to dict for JSON serialization
            return result.model_dump(mode="json")
        finally:
            loop.close()


# Global service instance
_steering_service: Optional[SteeringService] = None


def get_steering_service() -> SteeringService:
    """Get or create the global steering service instance."""
    global _steering_service
    if _steering_service is None:
        _steering_service = SteeringService()
    return _steering_service


def reply_perplexity(model, tokenizer, prompt: str, reply: str) -> Optional[float]:
    """exp(mean NLL) of the reply tokens given the prompt (057 FR-057.45). Prompt positions are masked to -100, so
    only reply tokens enter the mean. Runs whatever hooks the model holds: callers remove the steering hooks first."""
    prompt_ids = tokenizer(prompt, return_tensors="pt")["input_ids"]
    reply_ids = tokenizer(reply, return_tensors="pt", add_special_tokens=False)["input_ids"]
    if reply_ids.shape[1] == 0:
        return None
    ids = torch.cat([prompt_ids, reply_ids], dim=1).to(input_device(model))
    labels = ids.clone()
    labels[:, : prompt_ids.shape[1]] = -100
    with torch.no_grad():
        loss = model(input_ids=ids, labels=labels).loss
    return math.exp(float(loss))
