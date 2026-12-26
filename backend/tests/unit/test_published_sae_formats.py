"""Published SAE formats: dictionary_learning trainer directories and Goodfire .pth files.

Each is converted on import to the community JumpReLU layout (``src/ml/published_sae_formats.py``) and then read
by the same loader every consumer uses (``load_sae_auto_detect`` -> ``create_sae`` -> ``load_state_dict``). The
parity tests hold that path to a faithful copy of each reference's own encode/decode:

* dictionary_learning ``BatchTopKSAE.encode(x, use_threshold=True)`` /``decode`` and
  ``JumpReluAutoEncoder.encode``/``decode`` (saprmarks/dictionary_learning@0c9c1346);
* Goodfire's ``SparseAutoEncoder`` (``relu(encoder_linear(x))``, ``decoder_linear(f)``), as in their Colab.

Only the Hub, the WebSocket emitter and the task's sync session are stood in for.
"""
from __future__ import annotations

import ast
import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch

from src.core.config import settings
from src.ml import published_sae_formats as published
from src.ml.community_format import load_sae_auto_detect
from src.ml.sparse_autoencoder import create_sae, resolve_loaded_sae_normalization
from src.models.external_sae import ExternalSAE

D_IN, D_SAE, K = 16, 64, 4
ATOL = 1e-5


# ── reference formulas, copied from the sources ─────────────────────────────


def ref_batchtopk_encode(s, x):
    post = torch.relu((x - s["b_dec"]) @ s["encoder.weight"].T + s["encoder.bias"])
    return post * (post > s["threshold"])


def ref_batchtopk_decode(s, f):
    return f @ s["decoder.weight"].T + s["b_dec"]


def ref_jumprelu_encode(s, x):
    pre = x @ s["W_enc"] + s["b_enc"]
    return torch.relu(pre * (pre > s["threshold"]))


def ref_jumprelu_decode(s, f):
    return f @ s["W_dec"] + s["b_dec"]


def ref_goodfire_encode(s, x):
    return torch.relu(x @ s["encoder_linear.weight"].T + s["encoder_linear.bias"])


def ref_goodfire_decode(s, f):
    return f @ s["decoder_linear.weight"].T + s["decoder_linear.bias"]


# ── fixtures in each reference's layout ─────────────────────────────────────


def _trainer_config(dict_class="BatchTopKSAE", layer=19, submodule=None, lm="meta-llama/Llama-3.1-8B-Instruct"):
    return {
        "trainer": {
            "trainer_class": "BatchTopKTrainer", "dict_class": dict_class, "activation_dim": D_IN,
            "dict_size": D_SAE, "k": K, "layer": layer, "lm_name": lm,
            "submodule_name": submodule or f"resid_post_layer_{layer}",
        },
        "buffer": {"d_submodule": D_IN, "io": "out", "ctx_len": 1024},
    }


def _batchtopk_state(threshold=0.3, seed=0):
    g = torch.Generator().manual_seed(seed)
    dec = torch.randn(D_IN, D_SAE, generator=g)
    dec = dec / dec.norm(dim=0, keepdim=True)  # unit-norm columns, as set_decoder_norm_to_unit_norm leaves them
    return {
        "k": torch.tensor(K, dtype=torch.int),
        "threshold": torch.tensor(threshold, dtype=torch.float32),
        "decoder.weight": dec,
        "encoder.weight": torch.randn(D_SAE, D_IN, generator=g) * 0.5,
        "encoder.bias": torch.randn(D_SAE, generator=g) * 0.1,
        "b_dec": torch.randn(D_IN, generator=g) * 0.2,
    }


def _jumprelu_state(seed=1):
    g = torch.Generator().manual_seed(seed)
    return {
        "W_enc": torch.randn(D_IN, D_SAE, generator=g) * 0.5,
        "b_enc": torch.randn(D_SAE, generator=g) * 0.1,
        "W_dec": torch.randn(D_SAE, D_IN, generator=g),
        "b_dec": torch.randn(D_IN, generator=g) * 0.2,
        "threshold": torch.rand(D_SAE, generator=g) * 0.5,
    }


def _goodfire_state(seed=2):
    g = torch.Generator().manual_seed(seed)
    return {
        "encoder_linear.weight": torch.randn(D_SAE, D_IN, generator=g) * 0.5,
        "encoder_linear.bias": torch.randn(D_SAE, generator=g) * 0.1 - 0.2,
        "decoder_linear.weight": torch.randn(D_IN, D_SAE, generator=g),
        "decoder_linear.bias": torch.randn(D_IN, generator=g) * 0.2,
    }


def _dl_dir(directory: Path, state, config) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(state, directory / "ae.pt")
    (directory / "config.json").write_text(json.dumps(config))
    return directory


def _goodfire_dir(directory: Path, state, name="Llama-3.1-8B-Instruct-SAE-l19.pth") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(state, directory / name)
    return directory


def _load_like_consumers(directory: Path):
    """What steering and extraction do: auto-detect, build by the recorded architecture, load the weights."""
    state, config, fmt = load_sae_auto_detect(directory, device="cpu")
    assert fmt == "community_standard"
    sae = create_sae(
        architecture_type=config.architecture, hidden_dim=config.d_in, latent_dim=config.d_sae,
        normalize_activations=resolve_loaded_sae_normalization(config),
    )
    sae.load_state_dict(state)
    return sae.eval(), config


def _batch(seed=7):
    return torch.randn(32, D_IN, generator=torch.Generator().manual_seed(seed))


# ── parity ──────────────────────────────────────────────────────────────────


def test_batchtopk_encode_and_decode_match_the_reference_threshold_encode(tmp_path):
    state = _batchtopk_state()
    d = _dl_dir(tmp_path / "resid_post_layer_19" / "trainer_1", state, _trainer_config())
    assert published.detect_published(d) == published.DICTIONARY_LEARNING
    published.convert_published(d, published.DICTIONARY_LEARNING, repo_id="r/x", filepath="resid_post_layer_19/trainer_1")
    sae, config = _load_like_consumers(d)
    x = _batch()
    with torch.no_grad():
        f = sae.encode(x)
        ref_f = ref_batchtopk_encode(state, x)
        assert 0 < int((ref_f > 0).sum()) < ref_f.numel()  # the threshold actually gates
        torch.testing.assert_close(f, ref_f, atol=ATOL, rtol=0)
        torch.testing.assert_close(sae.decode(f), ref_batchtopk_decode(state, ref_f), atol=ATOL, rtol=0)
    assert (config.hook_point, config.hook_point_layer, config.model_name) == (
        "blocks.19.hook_resid_post", 19, "meta-llama/Llama-3.1-8B-Instruct")
    assert config.normalize_activations == "none"
    assert config.extra_metadata[published.THRESHOLDS_EXACT] is True


def test_jumprelu_autoencoder_parity_folds_its_unsubtracted_b_dec(tmp_path):
    state = _jumprelu_state()
    d = _dl_dir(tmp_path / "t" / "trainer_0", state, _trainer_config("JumpReluAutoEncoder", layer=3))
    published.convert_published(d, published.DICTIONARY_LEARNING)
    sae, _ = _load_like_consumers(d)
    x = _batch()
    with torch.no_grad():
        f = sae.encode(x)
        ref_f = ref_jumprelu_encode(state, x)
        torch.testing.assert_close(f, ref_f, atol=ATOL, rtol=0)
        torch.testing.assert_close(sae.decode(f), ref_jumprelu_decode(state, ref_f), atol=ATOL, rtol=0)


def test_goodfire_parity_and_its_provenance(tmp_path):
    state = _goodfire_state()
    d = _goodfire_dir(tmp_path / "gf", state)
    assert published.detect_published(d) == published.GOODFIRE
    prov = published.convert_published(d, published.GOODFIRE, repo_id="someone/small-goodfire-sae")
    sae, config = _load_like_consumers(d)
    x = _batch()
    with torch.no_grad():
        f = sae.encode(x)
        ref_f = ref_goodfire_encode(state, x)
        assert int((ref_f == 0).sum()) > 0
        torch.testing.assert_close(f, ref_f, atol=ATOL, rtol=0)
        torch.testing.assert_close(sae.decode(f), ref_goodfire_decode(state, ref_f), atol=ATOL, rtol=0)
    assert config.hook_point == "blocks.19.hook_resid_post"
    assert config.model_name == "Llama-3.1-8B-Instruct"  # an unlisted release: the file name's model
    assert prov["license"] == "llama3.1" and "model.layers" in prov["hook_evidence"]
    assert prov["decoder_renormalised"] is False


# ── refusals ────────────────────────────────────────────────────────────────


def test_an_unsupported_dict_class_is_refused_naming_it(tmp_path):
    d = _dl_dir(tmp_path / "trainer_0", _batchtopk_state(), _trainer_config("AutoEncoderTopK"))
    with pytest.raises(published.PublishedFormatRefused, match="AutoEncoderTopK") as e:
        published.convert_published(d, published.DICTIONARY_LEARNING)
    assert e.value.code == "sae_format_unsupported"
    assert not (d / "cfg.json").exists()


def test_an_unlearned_threshold_and_an_unknown_submodule_are_refused(tmp_path):
    d = _dl_dir(tmp_path / "a" / "trainer_0", _batchtopk_state(threshold=-1.0), _trainer_config())
    with pytest.raises(published.PublishedFormatRefused, match="never learned"):
        published.convert_published(d, published.DICTIONARY_LEARNING)
    info = published.dictionary_learning_info(_trainer_config(submodule="mlp_out_layer_3", layer=3))
    assert info.blocker and "mlp_out_layer_3" in info.blocker and info.hook_point is None


@pytest.mark.parametrize("lm, repo, ok", [
    ("meta-llama/Llama-3.1-8B-Instruct", "meta-llama/llama-3.1-8b-instruct", True),
    ("meta-llama/Llama-3.1-8B-Instruct", "meta-llama/Llama-3.1-8B", False),
    ("Llama-3.1-8B-Instruct", "meta-llama/Llama-3.1-8B-Instruct", True),
    ("Llama-3.1-8B-Instruct", "Qwen/Qwen2.5-7B", False),
    ("meta-llama/Llama-3.1-8B-Instruct", None, True),
])
def test_the_declared_model_is_compared_with_the_chosen_models_repo(lm, repo, ok):
    assert published.declared_model_matches(lm, repo) is ok


# ── extraction leaves exact thresholds alone ────────────────────────────────


def test_extraction_never_rescales_exact_thresholds(tmp_path):
    from src.services import extraction_service as es

    d = _dl_dir(tmp_path / "trainer_1", _batchtopk_state(), _trainer_config())
    published.convert_published(d, published.DICTIONARY_LEARNING)
    sae, config = _load_like_consumers(d)
    assert es.learned_threshold_reason(config) == "thresholds_exact"
    config.extra_metadata = {}
    assert es.learned_threshold_reason(config) is None

    # Wiring: the one rescale branch is gated by the learned-threshold rule (test_batchtopk_sae pins the
    # assignment `learned_threshold = learned_threshold_reason(sae_config)` too).
    tree = ast.parse(Path(es.__file__).read_text())
    gates = [n for n in ast.walk(tree) if isinstance(n, ast.If) and "pass_rate < 0.001" in ast.unparse(n.test)]
    assert [ast.unparse(g.test) for g in gates] == ["pass_rate < 0.001 and (not learned_threshold)"]
    assigns = [
        ast.unparse(n.value) for n in ast.walk(tree)
        if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "learned_threshold" for t in n.targets)
    ]
    assert assigns == ["learned_threshold_reason(sae_config)"]


# ── preview ─────────────────────────────────────────────────────────────────


def _preview(monkeypatch, files, configs, repo_id="andyrdt/saes-llama-3.1-8b-instruct"):
    import asyncio

    from src.services import huggingface_sae_service as hs

    monkeypatch.setattr(hs, "list_repo_files", lambda **kw: files)
    monkeypatch.setattr(hs.HfApi, "repo_info", lambda self, **kw: object())
    fetched = []

    def fetch(repo_id, filename, token):
        fetched.append(filename)
        return configs[filename]

    monkeypatch.setattr(hs.HuggingFaceSAEService, "_fetch_json", staticmethod(fetch))
    return asyncio.run(hs.HuggingFaceSAEService.preview_repository(repo_id)), fetched


def test_preview_marks_dictionary_learning_trainer_dirs(monkeypatch):
    files = [
        "README.md",
        "resid_post_layer_19/trainer_1/ae.pt", "resid_post_layer_19/trainer_1/config.json",
        "resid_post_layer_19/trainer_1/eval_results.json",
        "resid_post_layer_19/trainer_2/ae.pt", "resid_post_layer_19/trainer_2/config.json",
    ]
    big = _trainer_config()
    big["trainer"].update(activation_dim=4096, dict_size=131072, k=64)
    configs = {
        "resid_post_layer_19/trainer_1/config.json": big,
        "resid_post_layer_19/trainer_2/config.json": _trainer_config("GatedAutoEncoder"),
    }
    preview, fetched = _preview(monkeypatch, files, configs)
    assert sorted(fetched) == sorted(configs)
    marked = {f.filepath: f for f in preview.sae_files}
    assert set(marked) == {f for f in files if f.endswith(("ae.pt", "config.json"))}
    t1 = marked["resid_post_layer_19/trainer_1/ae.pt"]
    assert (t1.is_sae, t1.layer, t1.n_features, t1.d_in, t1.k, t1.architecture, t1.sae_format, t1.hook_point,
            t1.model_name, t1.import_blocker) == (
        True, 19, 131072, 4096, 64, "BatchTopKSAE", "dictionary_learning", "blocks.19.hook_resid_post",
        "meta-llama/Llama-3.1-8B-Instruct", None)
    assert "GatedAutoEncoder" in marked["resid_post_layer_19/trainer_2/ae.pt"].import_blocker
    assert {"resid_post_layer_19/trainer_1", "resid_post_layer_19/trainer_2"} <= set(preview.sae_paths)


def test_preview_marks_a_goodfire_file(monkeypatch):
    preview, fetched = _preview(monkeypatch, ["README.md", "config.yaml", "Llama-3.1-8B-Instruct-SAE-l19.pth"], {},
                               repo_id="Goodfire/Llama-3.1-8B-Instruct-SAE-l19")
    (gf,) = preview.sae_files
    assert (gf.filepath, gf.sae_format, gf.layer, gf.hook_point, gf.n_features) == (
        "Llama-3.1-8B-Instruct-SAE-l19.pth", "goodfire", 19, "blocks.19.hook_resid_post", 65536)
    assert fetched == []


# ── download: a directory takes only its own files ──────────────────────────


def test_a_trainer_directory_download_does_not_take_its_longer_named_sibling(monkeypatch, tmp_path):
    import asyncio

    from src.services import huggingface_sae_service as hs

    files = ["l/trainer_1/ae.pt", "l/trainer_1/config.json", "l/trainer_10/ae.pt"]
    monkeypatch.setattr(hs, "list_repo_files", lambda **kw: files)
    seen = {}

    def snapshot(**kw):
        seen.update(kw)
        for f in files:
            if f.startswith("l/trainer_1/"):
                (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
                (tmp_path / f).write_text("x")
        return str(tmp_path)

    monkeypatch.setattr(hs, "snapshot_download", snapshot)
    out = asyncio.run(hs.HuggingFaceSAEService.download_sae("r/x", "l/trainer_1", tmp_path))
    assert seen["allow_patterns"] == ["l/trainer_1/*"]
    assert out["files_downloaded"] == ["l/trainer_1/ae.pt", "l/trainer_1/config.json"]


# ── the download task ───────────────────────────────────────────────────────


class _Query:
    def __init__(self, row):
        self.row = row

    def filter(self, *a, **k):
        return self

    def first(self):
        return self.row


class _Session:
    def __init__(self, row):
        self.row = row

    def query(self, model):
        return _Query(self.row)

    def commit(self):
        pass


def _run_task(monkeypatch, tmp_path, row, filepath, lay_out, model_repo=None):
    from src.services.huggingface_sae_service import HuggingFaceSAEService
    from src.workers import sae_tasks

    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")

    @contextmanager
    def get_sync_db():
        yield _Session(row)

    async def download_sae(repo_id, filepath, local_dir, **kwargs):
        target = Path(local_dir) / filepath
        lay_out(target)
        return {"local_path": str(target)}

    monkeypatch.setattr(sae_tasks, "get_sync_db", get_sync_db)
    monkeypatch.setattr(sae_tasks, "emit_sae_download_progress", lambda **kw: None)
    monkeypatch.setattr(sae_tasks, "linked_model_repo", lambda sae_id: model_repo)
    monkeypatch.setattr(HuggingFaceSAEService, "download_sae", staticmethod(download_sae))
    return sae_tasks.download_sae_task.run(sae_id=row.id, repo_id="andyrdt/saes", filepath=filepath)


def _row():
    return ExternalSAE(id="sae_pub", name="p", source="huggingface", status="pending", progress=0.0,
                       sae_metadata={}, format="custom")


def test_the_task_converts_a_trainer_dir_and_records_its_provenance(monkeypatch, tmp_path):
    row = _row()
    result = _run_task(monkeypatch, tmp_path, row, "resid_post_layer_19/trainer_1",
                       lambda t: _dl_dir(t, _batchtopk_state(), _trainer_config()),
                       model_repo="meta-llama/Llama-3.1-8B-Instruct")
    assert result["status"] == "success"
    assert (row.status, row.format, row.hook_type, row.layer, row.d_model, row.n_features, row.architecture) == (
        "ready", "community_standard", "blocks.19.hook_resid_post", 19, D_IN, D_SAE, "jumprelu")
    prov = row.sae_metadata["published_format"]
    assert prov["source_format"] == "dictionary_learning"
    assert prov["repo_id"] == "andyrdt/saes" and prov["filepath"] == "resid_post_layer_19/trainer_1"
    assert prov["trainer_config"]["dict_class"] == "BatchTopKSAE" and prov["hook_point"] == "blocks.19.hook_resid_post"


def test_the_task_refuses_once_without_retrying(monkeypatch, tmp_path):
    row = _row()
    result = _run_task(monkeypatch, tmp_path, row, "resid_post_layer_19/trainer_1",
                       lambda t: _dl_dir(t, _batchtopk_state(), _trainer_config()),
                       model_repo="Qwen/Qwen2.5-7B-Instruct")
    assert (result["status"], result["refusal"]) == ("refused", "sae_model_mismatch")
    assert row.status == "error" and row.error_message.startswith("sae_model_mismatch:")
    # A refusal keeps nothing: the downloaded weights are removed (review 2026-12-14).
    from src.services.huggingface_sae_service import HuggingFaceSAEService

    assert not HuggingFaceSAEService.get_sae_storage_path(row.id).exists()


class _Pickled:
    """Any non-tensor class: weights_only must refuse to unpickle it."""


def test_a_pickled_payload_is_refused_not_executed(tmp_path):
    """weights_only=True: a .pth carrying arbitrary pickled objects is refused as unreadable."""
    d = tmp_path / "gf"
    d.mkdir()
    torch.save({"encoder_linear.weight": _Pickled()}, d / "Llama-3.1-8B-Instruct-SAE-l19.pth")
    with pytest.raises(published.PublishedFormatRefused, match="not a readable state dict") as e:
        published.convert_published(d, published.GOODFIRE)
    assert e.value.code == "sae_format_unsupported"


# ── the download route refuses before a row exists ──────────────────────────


@pytest.mark.asyncio
async def test_the_download_route_refuses_an_unsupported_class_and_a_mismatched_model(client, async_session, monkeypatch):
    from src.api.v1.endpoints import saes as endpoint
    from src.models.model import Model, ModelStatus, QuantizationFormat
    from src.services.huggingface_sae_service import HuggingFaceSAEService

    async_session.add(Model(id="m_qwen", name="qwen", repo_id="Qwen/Qwen2.5-7B-Instruct", architecture="qwen2",
                            params_count=1_000, quantization=QuantizationFormat.FP16, status=ModelStatus.READY))
    await async_session.commit()
    task = MagicMock()
    monkeypatch.setattr(endpoint, "download_sae_task", task)
    reads = []

    def fetch_config(cfg):
        def fake_download(repo_id, filename, revision=None, token=None):
            reads.append(filename)
            path = Path(settings.data_dir) / "cfg_for_test.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(cfg))
            return str(path)
        return fake_download

    from src.services import huggingface_sae_service as hs

    monkeypatch.setattr(hs, "hf_hub_download", fetch_config(_trainer_config("AutoEncoderTopK")))
    r = await client.post("/api/v1/saes/download", json=dict(repo_id="andyrdt/saes", filepath="resid_post_layer_19/trainer_0"))
    assert r.status_code == 422 and r.json()["detail"]["code"] == "sae_format_unsupported"
    assert "AutoEncoderTopK" in r.json()["detail"]["message"]
    assert reads == ["resid_post_layer_19/trainer_0/config.json"]

    monkeypatch.setattr(hs, "hf_hub_download", fetch_config(_trainer_config()))
    r = await client.post("/api/v1/saes/download", json=dict(
        repo_id="andyrdt/saes", filepath="resid_post_layer_19/trainer_1", model_id="m_qwen"))
    assert r.status_code == 422 and r.json()["detail"]["code"] == "sae_model_mismatch"

    r = await client.post("/api/v1/saes/download", json=dict(
        repo_id="Goodfire/Llama-3.1-8B-Instruct-SAE-l19", filepath="Llama-3.1-8B-Instruct-SAE-l19.pth", model_id="m_qwen"))
    assert r.status_code == 422 and r.json()["detail"]["code"] == "sae_model_mismatch"
    assert task.delay.call_count == 0
    # Refusals file nothing: no SAE row exists before the accepted request below.
    from sqlalchemy import func, select

    assert (await async_session.execute(select(func.count()).select_from(ExternalSAE))).scalar_one() == 0

    r = await client.post("/api/v1/saes/download", json=dict(repo_id="andyrdt/saes", filepath="resid_post_layer_19/trainer_1"))
    assert r.status_code == 200, r.text
    assert task.delay.call_count == 1
    assert task.delay.call_args.kwargs["filepath"] == "resid_post_layer_19/trainer_1"


# ── local import ────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_local_trainer_dir_import_is_converted(async_session, monkeypatch, tmp_path):
    from src.schemas.sae import SAEImportFromFileRequest
    from src.services.sae_manager_service import SAEManagerService

    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    _dl_dir(tmp_path / "data" / "imports" / "trainer_1", _batchtopk_state(), _trainer_config(layer=7))
    row = await SAEManagerService.import_from_file(
        async_session, SAEImportFromFileRequest(file_path="imports/trainer_1", name="dl"))
    assert (row.format, row.hook_type, row.layer) == ("community_standard", "blocks.7.hook_resid_post", 7)
    assert row.sae_metadata["published_format"]["source_architecture"] == "BatchTopKSAE"
    sae, _ = _load_like_consumers(Path(row.local_path))
    x = _batch()
    with torch.no_grad():
        torch.testing.assert_close(sae.encode(x), ref_batchtopk_encode(_batchtopk_state(), x), atol=ATOL, rtol=0)


def test_a_listed_goodfire_release_is_held_to_its_published_sizes(tmp_path):
    d = _goodfire_dir(tmp_path / "gf", _goodfire_state())
    with pytest.raises(published.PublishedFormatRefused, match="d_in=4096"):
        published.convert_published(d, published.GOODFIRE, repo_id="Goodfire/Llama-3.1-8B-Instruct-SAE-l19")


def test_a_single_file_download_is_not_mistaken_for_a_directory_by_a_longer_name(monkeypatch, tmp_path):
    """``startswith(filepath)`` made ``x.pth`` match ``x.pth.md5`` too, so a single file read as a directory
    and ``snapshot_download(allow_patterns=["x.pth/*"])`` fetched nothing."""
    import asyncio

    from src.services import huggingface_sae_service as hs

    name = "Llama-3.1-8B-Instruct-SAE-l19.pth"
    monkeypatch.setattr(hs, "list_repo_files", lambda **kw: [name, name + ".md5"])
    single = []

    def hub_download(**kw):
        single.append(kw["filename"])
        (tmp_path / name).write_text("x")
        return str(tmp_path / name)

    monkeypatch.setattr(hs, "hf_hub_download", hub_download)
    monkeypatch.setattr(hs, "snapshot_download", lambda **kw: pytest.fail("a single file went to snapshot_download"))
    out = asyncio.run(hs.HuggingFaceSAEService.download_sae("Goodfire/x", name, tmp_path))
    assert single == [name] and out["is_directory"] is False


# ── review 2026-12-14: wiring the mutation round found unpinned ─────────────


def test_the_task_reads_the_linked_models_repo(monkeypatch):
    """`linked_model_repo` follows the row's model_id to that Model's repo_id (the mismatch check's input)."""
    from types import SimpleNamespace

    from src.models.model import Model
    from src.workers import sae_tasks

    rows = {ExternalSAE: SimpleNamespace(model_id="m_1"), Model: SimpleNamespace(repo_id="Qwen/Qwen2.5-7B-Instruct")}

    class _S:
        def query(self, model):
            return _Query(rows[model])

    @contextmanager
    def get_sync_db():
        yield _S()

    monkeypatch.setattr(sae_tasks, "get_sync_db", get_sync_db)
    assert sae_tasks.linked_model_repo("sae_x") == "Qwen/Qwen2.5-7B-Instruct"
    rows[ExternalSAE] = SimpleNamespace(model_id=None)
    assert sae_tasks.linked_model_repo("sae_x") is None


@pytest.mark.asyncio
async def test_a_blocked_local_import_copies_nothing(async_session, monkeypatch, tmp_path):
    from src.schemas.sae import SAEImportFromFileRequest
    from src.services.sae_manager_service import SAEManagerService

    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    _dl_dir(tmp_path / "data" / "imports" / "trainer_2", _batchtopk_state(), _trainer_config("AutoEncoderTopK"))
    before = {p for p in (tmp_path / "data").rglob("*")}
    with pytest.raises(ValueError, match="sae_format_unsupported.*AutoEncoderTopK"):
        await SAEManagerService.import_from_file(
            async_session, SAEImportFromFileRequest(file_path="imports/trainer_2", name="dl"))
    assert {p for p in (tmp_path / "data").rglob("*")} == before
