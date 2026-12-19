"""The J-Lens readout's CALLERS keep every tensor on the readout's compute device.

Review of d1b2cd895 (readout maths follows the GPU placement): the caller changes in
the watchlist calibration scoring, the decomposition and the dictionary were pinned
by no test. CI has no GPU, and `meta` alone proves nothing here: torch lets a `meta`
tensor mix with a CPU tensor silently. So these tests run under `strict_devices`, a
torch-function mode that raises on any op whose tensor operands sit on two devices
(indexing excepted: a CPU index into a CUDA tensor is legal on a real card), with
`meta` standing in for the card and `Tensor.cpu()` on a meta tensor returning zeros
so the serialisation step can run.

MUTATION CONTROLS (each red, restored from saved bytes; review record):
  * watchlist `rows = ...to(device=readout.compute_device...)` -> `.cpu()`
  * watchlist `h = ...to(device=readout.compute_device...)` -> `.cpu()`
  * watchlist `(transported @ rows.T).cpu()` -> no `.cpu()`
  * gradient_pursuit `h.to(device=device, ...)` -> `h.to(dtype=...)`
  * LensDictionary._atom_norms `out` allocated without `device=`
  * JacobianTransport capacity guard ignored (J copied to a card with no room)
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch.overrides import TorchFunctionMode

from src.services import jlens_readout_service as svc_mod
from src.services.jlens_decomposition import LensDictionary, gradient_pursuit
from src.services.jlens_readout_service import IdentityTransport, JacobianTransport
from tests.unit.test_jlens_model_agnostic import FakeModel, FakeTokenizer, make_structure

_INDEXING = {torch.Tensor.__getitem__, torch.Tensor.__setitem__, torch.Tensor.to, torch.Tensor.copy_}


def _devices(obj, found):
    if isinstance(obj, torch.Tensor):
        if obj.dim() > 0:
            found.add(obj.device.type)
    elif isinstance(obj, (list, tuple)):
        for o in obj:
            _devices(o, found)
    elif isinstance(obj, dict):
        for o in obj.values():
            _devices(o, found)


class _StrictDevices(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func not in _INDEXING:
            found: set = set()
            _devices(args, found)
            _devices(kwargs, found)
            if len(found) > 1:
                raise RuntimeError(f"{getattr(func, '__name__', func)} mixes devices {sorted(found)}")
        return func(*args, **kwargs)


@pytest.fixture
def strict_devices(monkeypatch):
    real_cpu = torch.Tensor.cpu

    def cpu(self, *a, **k):
        if self.device.type == "meta":
            return torch.zeros(self.shape, dtype=self.dtype)
        return real_cpu(self, *a, **k)

    monkeypatch.setattr(torch.Tensor, "cpu", cpu)
    monkeypatch.setattr(svc_mod, "readout_device", lambda model, final_norm=None: "meta")
    with _StrictDevices():
        yield


def test_strict_devices_catches_a_mix(strict_devices):
    """The guard bites: without it, meta @ cpu passes silently."""
    with pytest.raises(RuntimeError, match="mixes devices"):
        torch.randn(2, 3, device="meta") @ torch.randn(3, 2)


def test_watchlist_scoring_computes_on_the_readout_device(strict_devices, monkeypatch):
    from src.services import jlens_scoring_definitions as sd
    from src.workers.jlens_watchlist_tasks import per_position_scores

    model = FakeModel(8, 3, 50, None)
    loaded = SimpleNamespace(model=model, tokenizer=FakeTokenizer(50), structure=make_structure(model),
                             unembedding=torch.randn(50, 8), name="fake")
    seen = []

    class Recording:
        def score(self, logits, n_concepts):
            seen.append({layer: t.device.type for layer, t in logits.items()})
            return n_concepts

    monkeypatch.setattr(sd, "get", lambda definition_id: Recording())
    out = per_position_scores(loaded, IdentityTransport(), ["abc", "de"], ["a", "b"], ["c"], [0, 2], "any")
    assert out == [2, 2]
    # Scoring is serialised on the CPU: the logits come back from the card.
    assert seen == [{0: "cpu", 2: "cpu"}, {0: "cpu", 2: "cpu"}]


def test_pursuit_moves_the_residual_to_the_dictionary_device():
    """The dictionary sits on the readout's device (`meta` standing in for the card); a residual
    captured on the CPU is moved to it before any arithmetic. Moved, the first scalar read is a
    meta read (which has no data); left on the CPU, the first matvec mixes devices."""
    with _StrictDevices():
        dictionary = LensDictionary(torch.randn(20, 6, device="meta"), IdentityTransport(), 0)
        with pytest.raises(RuntimeError, match="meta tensors"):
            gradient_pursuit(torch.randn(6), dictionary, 3)


def test_jacobian_atom_norms_live_on_the_dictionary_device():
    jac = JacobianTransport({0: torch.eye(6)})
    with _StrictDevices():
        dictionary = LensDictionary(torch.randn(20, 6, device="meta"), jac, 0)
    assert dictionary.norms.device.type == "meta", "atom norms left on the CPU while W_U is on the card"


def test_a_jacobian_that_does_not_fit_stays_home_and_is_measured_once(monkeypatch):
    """Every layer's J copied to the card is L x d_model^2 fp32 that the W_U check never
    counted (~21 GB at 80 x 8192). A J the card cannot hold stays where it is."""
    asked = []

    def no_room(device, n_bytes):
        asked.append((device, n_bytes))
        return False

    monkeypatch.setattr(svc_mod, "_fits_on", no_room)
    transport = JacobianTransport({0: torch.eye(6), 1: torch.eye(6)})
    for _ in range(3):
        j = transport._matrix(0, torch.device("meta"))
        assert j.device.type == "cpu"
    assert transport._on_device == {}
    assert asked == [("meta", 6 * 6 * 4)], "the J copy was not measured, or measured on every cell"
    # Applied where J stays, the answer comes back to the caller's device.
    h = torch.randn(6)
    assert torch.equal(JacobianTransport._apply_on(transport._j[0], h, torch.float32), h)


def test_a_jacobian_that_fits_is_copied_once(monkeypatch):
    monkeypatch.setattr(svc_mod, "_fits_on", lambda device, n_bytes: True)
    transport = JacobianTransport({0: torch.eye(6)})
    assert transport._matrix(0, torch.device("meta")).device.type == "meta"
    transport._matrix(0, torch.device("meta"))
    assert list(transport._on_device) == [(0, "meta")]


def test_fits_on_counts_memory_this_process_holds_but_does_not_use(monkeypatch):
    """After a fit, the caching allocator keeps its freed blocks: free to this process,
    taken to `mem_get_info`. Not counting them sends the fit's own gate readout to the CPU."""
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (100, 10_000))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 5_000)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 1_000)
    assert svc_mod._fits_on("cuda:0", 3_000) is True      # (100 + 4000) >= 3750
    assert svc_mod._fits_on("cuda:0", 3_400) is False     # 4250 > 4100


def test_a_meta_final_norm_is_skipped_for_the_next_candidate(monkeypatch):
    """A disk-offloaded final norm holds `meta` tensors: the rule moves on to the output
    embedding's card instead of computing on `meta`."""
    import src.ml.model_devices as model_devices

    norm = torch.nn.LayerNorm(8).to("meta")
    head = torch.nn.Linear(8, 50, bias=False)
    model = SimpleNamespace(get_output_embeddings=lambda: head)
    monkeypatch.setattr(model_devices, "module_device",
                        lambda m: torch.device("meta") if m is norm else torch.device("cuda:1"))
    assert svc_mod.readout_device(model, norm) == "cuda:1"


def test_w_u_is_fp32_whatever_the_checkpoint_dtype():
    """The ranking matches the CPU readout because W_U is fp32 on the card, not the served dtype."""
    from tests.unit.test_jlens_model_agnostic import make_service

    base = make_service()
    service = svc_mod.ReadoutService(model=base.model, tokenizer=base.tokenizer, structure=base.structure,
                                     unembedding=base.W_U.to(torch.bfloat16), model_name="fake")
    assert service.W_U.dtype == torch.float32


def test_a_transport_kept_home_returns_its_answer_to_the_callers_device():
    """J on `meta` (standing in for where it stayed), h on the CPU: the answer is copied back to
    the CPU, which from `meta` is refused. Returned without the copy, a meta tensor comes back."""
    with pytest.raises((NotImplementedError, RuntimeError)):
        JacobianTransport._apply_on(torch.eye(6, device="meta"), torch.randn(6), torch.float32)
