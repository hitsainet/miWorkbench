"""The readout's compute device follows the PLACEMENT, not a hardcoded CPU.

Operator report 2026-12-13: the J-Lens readout loaded the model on the card and
did every J transport and `W_U @ normed` on the CPU (`READOUT_DEVICE = "cpu"`).
The compute device is now `readout_device(model, final_norm)`: the final norm's
card, else the output embedding's, else the input embedding's; CPU only when the
placement is the CPU or the card has no room for W_U in fp32.

CI has no GPU, so the wiring tests stand the `meta` device in for a card: it is a
real non-CPU torch device that needs no hardware, so a readout that ignores the
placement (puts W_U or the residuals on the CPU) is caught. The numerical
agreement test needs CUDA and skips without it.

MUTATION CONTROLS (recorded in the commit):
  * `device = compute_device or readout_device(...)` -> `CPU_FALLBACK_DEVICE`
      -> test_w_u_and_residuals_live_on_the_placement_device fails
  * capture hook `.to(self.compute_device)` -> `.to("cpu")`
      -> test_w_u_and_residuals_live_on_the_placement_device fails
  * drop the final-norm candidate in `readout_device`
      -> test_split_model_reads_out_on_the_final_norms_card fails
  * `_fits_on` ignored (no CPU fallback)
      -> test_falls_back_to_cpu_only_when_the_card_cannot_hold_w_u fails
"""

from __future__ import annotations

import pytest
import torch

import src.ml.model_devices as model_devices
from src.services import jlens_readout_service as svc_mod
from src.services.jlens_readout_service import (
    CPU_FALLBACK_DEVICE,
    IdentityTransport,
    JacobianTransport,
    readout_device,
)
from tests.unit.test_jlens_model_agnostic import make_service


def test_w_u_and_residuals_live_on_the_placement_device(monkeypatch):
    """The service asks the placement where to compute, and W_U, the captured residuals
    and the J transport all land there."""
    calls = []

    def placed(model, final_norm=None):
        calls.append((model, final_norm))
        return "meta"

    monkeypatch.setattr(svc_mod, "readout_device", placed)
    service = make_service(n_layers=3)

    assert len(calls) == 1 and calls[0][0] is service.model, "the placement was not consulted"
    assert calls[0][1] is service._final_norm, "the final norm was not passed to the placement rule"
    assert service.compute_device == "meta"
    assert service.W_U.device.type == "meta", "W_U stayed on the CPU while the model is placed elsewhere"
    assert service.W_U.dtype == torch.float32

    input_ids = torch.tensor([[1, 2, 3]])
    captured = service._capture_residuals(input_ids, [0, 2])
    for layer, h in captured.by_layer.items():
        assert h.device.type == "meta", f"layer {layer} residual copied to {h.device}, not the compute device"

    transport = JacobianTransport({0: torch.eye(8)})
    out = transport.apply(captured.by_layer[0][0], 0)
    assert out.device.type == "meta"
    # Lazy and cached: one copy per (layer, device), not one per cell.
    transport.apply(captured.by_layer[0][1], 0)
    assert list(transport._on_device) == [(0, "meta")]


def test_cpu_placement_reads_out_on_the_cpu():
    service = make_service()
    assert service.compute_device == "cpu"
    assert service.W_U.device.type == "cpu"


def test_split_model_reads_out_on_the_final_norms_card(monkeypatch):
    """Embedding on cuda:0, final norm on cuda:1: the readout runs on cuda:1, where the norm
    it borrows on every cell lives (and lm_head with it)."""
    service = make_service()
    norm = torch.nn.LayerNorm(8)

    def fake_module_device(module):
        return torch.device("cuda:1") if module is norm else torch.device("cuda:0")

    monkeypatch.setattr(model_devices, "module_device", fake_module_device)
    monkeypatch.setattr(model_devices, "input_device", lambda model: torch.device("cuda:0"))
    assert readout_device(service.model, norm) == "cuda:1"
    # No norm: the input embedding's card, never the CPU.
    assert readout_device(service.model, None) in ("cuda:0",)


def test_meta_placement_is_not_a_compute_device(monkeypatch):
    """A disk-offloaded module holds `meta` tensors; that is not somewhere to compute."""
    service = make_service()
    monkeypatch.setattr(model_devices, "module_device", lambda module: torch.device("meta"))
    monkeypatch.setattr(model_devices, "input_device", lambda model: torch.device("meta"))
    assert readout_device(service.model, service._final_norm) == CPU_FALLBACK_DEVICE


def test_falls_back_to_cpu_only_when_the_card_cannot_hold_w_u(monkeypatch, caplog):
    monkeypatch.setattr(svc_mod, "readout_device", lambda model, final_norm=None: "meta")
    asked = []

    def no_room(device, n_bytes):
        asked.append((device, n_bytes))
        return False

    monkeypatch.setattr(svc_mod, "_fits_on", no_room)
    with caplog.at_level("WARNING"):
        service = make_service(d_model=8, vocab=50)
    assert asked == [("meta", 50 * 8 * 4)], "the capacity check did not measure W_U in fp32 on the placed device"
    assert service.compute_device == CPU_FALLBACK_DEVICE
    assert service.W_U.device.type == "cpu"
    assert "falls back to the CPU" in caplog.text


def test_fits_on_measures_cuda_free_memory(monkeypatch):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (1000, 10_000))
    assert svc_mod._fits_on("cuda:0", 700) is True     # 700 * 1.25 = 875 <= 1000
    assert svc_mod._fits_on("cuda:0", 900) is False    # 1125 > 1000
    assert svc_mod._fits_on("cpu", 10**15) is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_gpu_readout_agrees_with_cpu():
    """Same model, same W_U, same J: the GPU readout ranks identically and its probabilities
    agree with the CPU's at rel 1e-5 / abs 1e-6 (the suite's score tolerance; both compute in
    fp32, so the only difference is reduction order)."""
    torch.manual_seed(0)
    cpu = make_service(d_model=16, n_layers=3, vocab=64)
    jac = JacobianTransport({l: torch.randn(16, 16) * 0.3 for l in range(3)})

    gpu_model = cpu.model.to("cuda")
    gpu = svc_mod.ReadoutService(
        model=gpu_model,
        tokenizer=cpu.tokenizer,
        structure=cpu.structure,
        unembedding=cpu.W_U.cpu(),
        model_name="fake",
    )
    assert gpu.compute_device.startswith("cuda")
    cpu_model = gpu_model.to("cpu")
    cpu = svc_mod.ReadoutService(
        model=cpu_model, tokenizer=cpu.tokenizer, structure=cpu.structure,
        unembedding=gpu.W_U.cpu(), model_name="fake",
    )
    want = [m for m in cpu.stream("abcd", [jac, IdentityTransport()], top_n=5) if m.kind == "token"]
    gpu.model.to("cuda")
    got = [m for m in gpu.stream("abcd", [jac, IdentityTransport()], top_n=5) if m.kind == "token"]
    for a, b in zip(want, got):
        for sa, sb in zip(a.results, b.results):
            assert sa.top_tokens == sb.top_tokens
            for pa, pb in zip(sa.top_probs, sb.top_probs):
                assert pb == pytest.approx(pa, rel=1e-5, abs=1e-6)
