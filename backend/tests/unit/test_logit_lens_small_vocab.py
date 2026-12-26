"""A feature's logit lens answers for a vocabulary smaller than ten tokens.

`AnalysisService.calculate_logit_lens` took `torch.topk(probs, k=10)`, which
raises for a vocabulary under ten (a toy or test model), so the lens failed
instead of listing every token. k is now clamped to the vocabulary size.

NEGATIVE CONTROL (2026-12-20): with `k=10` restored the small-vocabulary test
raised "selected index k out of range"; restored from saved bytes (cp + cmp).
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import torch

from src.services import analysis_service as module
from src.services.analysis_service import AnalysisService


def _run(monkeypatch, tmp_path, vocab: int):
    d_model, d_sae = 3, 4
    lm_head = torch.zeros(vocab, d_model)
    lm_head[:, 0] = torch.arange(vocab, dtype=torch.float32)  # token i scores i * W_dec[0]
    weights = tmp_path / "model"
    weights.mkdir()
    feature = SimpleNamespace(external_sae_id="sae_1", neuron_index=1, training_id=None)
    external_sae = SimpleNamespace(local_path="sae", model_id="m_1", model_name=None)
    model_row = SimpleNamespace(file_path=str(weights), repo_id="org/toy", quantization="FP32")

    db = MagicMock()
    rows = iter([external_sae, model_row])
    db.execute.side_effect = lambda stmt: SimpleNamespace(scalar_one_or_none=lambda: next(rows))
    svc = AnalysisService(db)
    svc._get_cached_analysis = AsyncMock(return_value=None)
    svc._get_feature = AsyncMock(return_value=feature)
    svc._cache_analysis = AsyncMock()

    W_dec = torch.zeros(d_sae, d_model)
    W_dec[1, 0] = 1.0
    monkeypatch.setattr(module, "resolve_training_id", AsyncMock(return_value=None))
    monkeypatch.setattr(module, "settings", SimpleNamespace(
        resolve_data_path=lambda p: weights if p == str(weights) else tmp_path / p))
    monkeypatch.setattr(module, "load_sae_auto_detect", lambda path, device: ({"W_dec": W_dec}, None, "community"))
    monkeypatch.setattr(module, "resolve_snapshot_dir", lambda path, repo: weights)
    monkeypatch.setattr(module, "load_unembedding_matrix", lambda snap, device: lm_head)
    tokenizer = MagicMock()
    tokenizer.decode.side_effect = lambda ids: f"t{ids[0]}"
    import transformers
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: tokenizer)
    return asyncio.run(svc.calculate_logit_lens("f_1", hub_auth="stored"))


@pytest.mark.parametrize("vocab", [1, 5])
def test_a_vocabulary_under_ten_lists_every_token(monkeypatch, tmp_path, vocab):
    result = _run(monkeypatch, tmp_path, vocab)

    assert result.top_tokens == [f"t{i}" for i in reversed(range(vocab))]
    assert len(result.probabilities) == vocab


def test_a_large_vocabulary_still_lists_ten(monkeypatch, tmp_path):
    result = _run(monkeypatch, tmp_path, 50)

    assert result.top_tokens == [f"t{i}" for i in range(49, 39, -1)]
