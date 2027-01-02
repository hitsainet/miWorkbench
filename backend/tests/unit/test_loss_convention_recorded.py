"""Declared loss conventions (feature 057, FR-057.2; findings M2a, M2c, M12b).

Each training records ``loss_convention`` (``l1_elementmean_mse`` for the standard family, ``topk_normalised_mse``
for TopK and BatchTopK after FR-057.3); the J-Lens fit records ``position_aggregation: sum_tprime_mean_t``. Nothing
in the loss or the fit changes. The names come from ``core/math_names.py``.

Control (FR-057.2 NC): drop ``loss_convention`` from the recorder; ``test_a_created_training_row_records_it`` red.
"""
from __future__ import annotations

import pytest

from src.core.framework_defaults import resolve_training_defaults
from src.core.math_names import LOSS_CONVENTIONS


@pytest.mark.parametrize("arch,expected", [
    ("standard_saelens", "l1_elementmean_mse"), ("standard_anthropic", "l1_elementmean_mse"),
    ("skip", "l1_elementmean_mse"), ("transcoder", "l1_elementmean_mse"), ("standard", "l1_elementmean_mse"),
    ("topk", "topk_normalised_mse"), ("batchtopk", "topk_normalised_mse"),
])
def test_the_resolver_names_the_convention(arch, expected):
    hp = resolve_training_defaults({"architecture_type": arch, "hidden_dim": 64, "latent_dim": 256, "top_k": 4})
    assert hp["loss_convention"] == expected and expected in LOSS_CONVENTIONS


def test_jumprelu_records_no_l1_convention():
    hp = resolve_training_defaults({"architecture_type": "jumprelu", "hidden_dim": 64, "latent_dim": 256})
    assert hp.get("loss_convention") not in ("l1_elementmean_mse", "topk_normalised_mse")


def test_a_stored_convention_is_never_rewritten():
    hp = resolve_training_defaults({"architecture_type": "topk", "hidden_dim": 64, "latent_dim": 256, "top_k": 4,
                                    "loss_convention": "l1_elementmean_mse"})
    assert hp["loss_convention"] == "l1_elementmean_mse"


@pytest.mark.asyncio
async def test_a_created_training_row_records_it(async_session):
    """Through the service that persists the row: the stored hyperparameters carry the convention and the resolved
    defaults (an absent λ for standard_anthropic is 5/D)."""
    import uuid
    from unittest.mock import patch

    from src.models.dataset import Dataset, DatasetStatus
    from src.models.model import Model, ModelStatus, QuantizationFormat
    from src.schemas.training import TrainingCreate, TrainingHyperparameters
    from src.services.training_service import TrainingService

    model = Model(id="m_lossconv", name="tiny", repo_id="org/tiny", status=ModelStatus.READY.value,
                  quantization=QuantizationFormat.FP16.value, architecture="llama", params_count=1_000)
    dataset = Dataset(id=uuid.uuid4(), name="corpus", source="HuggingFace", status=DatasetStatus.READY)
    async_session.add_all([model, dataset])
    await async_session.commit()
    request = TrainingCreate(model_id="m_lossconv", dataset_ids=[str(dataset.id)], hyperparameters=(
        TrainingHyperparameters(hidden_dim=64, latent_dim=256, architecture_type="standard_anthropic",
                                learning_rate=4e-4, batch_size=8, total_steps=10)))
    with patch("src.services.training_service._emit_training_event_sync"):
        created = await TrainingService.create_training(async_session, request)
    hp = created.hyperparameters
    assert hp["loss_convention"] == "l1_elementmean_mse"
    assert hp["l1_alpha"] == pytest.approx(5 / 64)


def test_the_jlens_fit_records_its_position_aggregation():
    from tests.unit.test_jlens_fitter import _written_config

    assert "position_aggregation: sum_tprime_mean_t" in _written_config()
