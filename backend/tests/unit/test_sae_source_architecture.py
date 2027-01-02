"""A BatchTopK SAE loads as JumpReLU (its learned threshold is its exact encode) but must not be RECORDED as
JumpReLU (debt 2026-12-23: andyrdt Llama-3.1-8B-Instruct L19 BatchTopK k64 read `sae_architecture: jumprelu`)."""
import ast
import inspect
from types import SimpleNamespace

from src.ml.batchtopk import source_architecture
from src.services import extraction_service


def _cfg(meta):
    return SimpleNamespace(architecture="jumprelu", extra_metadata=meta)


def test_a_published_batchtopk_reads_batchtopk():
    cfg = _cfg({"thresholds_exact": True, "published_format": {"source_architecture": "BatchTopKSAE"}})
    assert source_architecture(cfg, "jumprelu") == "batchtopk"


def test_a_batchtopk_trained_here_reads_batchtopk():
    assert source_architecture(_cfg({"trained_architecture": "batchtopk"}), "jumprelu") == "batchtopk"


def test_a_real_jumprelu_stays_jumprelu():
    cfg = _cfg({"thresholds_exact": True, "published_format": {"source_architecture": "JumpReluAutoEncoder"}})
    assert source_architecture(cfg, "jumprelu") == "jumprelu"
    assert source_architecture(None, "standard") == "standard"


def test_the_extraction_record_uses_the_source_architecture():
    """The wiring: the statistics' `sae_architecture` is `source_architecture(...)`, and the encode is kept apart."""
    tree = ast.parse(inspect.getsource(extraction_service))
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if isinstance(k, ast.Constant) and k.value in ("sae_architecture", "sae_encode"):
                    found[k.value] = v
    call = found["sae_architecture"]
    assert isinstance(call, ast.Call) and call.func.id == "source_architecture"
    assert isinstance(found["sae_encode"], ast.Name) and found["sae_encode"].id == "architecture_type"
