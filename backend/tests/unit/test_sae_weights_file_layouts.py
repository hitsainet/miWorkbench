"""An exported definition hashes the SAE's weights file in every layout an SAE row can have (train W-5, 2026-11-29).

The live check 3.3 (2026-11-29, 9:16–9:20 AM ET) exported cluster `clp_c9f6e1fbb02e` with no `sae.weights_sha256`:
`definition exported without weights_sha256 for SAE sae_1f37223dcac5: no SAE weights file found under
/data/saes/sae_1f37223dcac5`. That SAE was trained here and then published: `_import_single_sae` copied its
community-format files FLAT to `/data/saes/<id>/`, and the publish route set `hf_filepath` to its folder on the Hub
(`layer_13`). `_sae_weights_sha256` looked only under `<local_path>/<hf_filepath>`, which the local copy never had.
With no hash, miServer cannot compare weights (the S-3 late-bind rule), and the probe export refused every k-sparse
probe over such an SAE. The same lookup also missed a CURRENT Hub download (the download task sets `local_path` to
`<root>/<hf_filepath>`, so the lookup doubled the folder), a single-file download, a Gemma Scope `params.npz`, and
refused as ambiguous a SAELens folder holding `sae_weights.safetensors` beside `sparsity.safetensors`.

1. `_sae_weights_sha256` on each layout, with the file's own bytes (each fixture holds a decoy, so a lookup that
   reads the wrong file is red);
2. the real exports, through their routes: a cluster export, a circuit export and a probe definition's `sae` block
   for the trained-then-published SAE, and the cluster export for a current download;
3. cross-repo: miServer's own loader picks the same file and hashes it to the same value, and miServer's late-bind
   rule (`cluster_late_bind_mismatch`), run on the exported document, refuses a swap to another SAE.

Controls: record `0xcc/reviews/train_w5_2026-11-29.md`.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.services.probe_definition_builder import (
    ProbeExportRefused,
    _sae_weights_sha256,
    sae_reference,
)
from tests.support.cross_repo import require_cross_repo
from tests.support.sibling_repos import miserver_package, miserver_python, miserver_repo


def _write(path: Path, payload: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def _row(local_path, hf_filepath=None, sae_id="sae_w5"):
    return SimpleNamespace(id=sae_id, local_path=local_path, hf_filepath=hf_filepath)


@pytest.fixture
def data(tmp_path, monkeypatch):
    """`data_dir` patched, not `resolve_data_path`: the resolution production performs is the one tested."""
    from src.core.config import settings

    monkeypatch.setattr(settings, "data_dir", tmp_path)
    return tmp_path


def _flat_published(data: Path, sae_id: str, payload: bytes) -> str:
    """A trained SAE as `_import_single_sae` leaves it, then published (the live check's SAE X)."""
    root = data / "saes" / sae_id
    (root / "cfg.json").parent.mkdir(parents=True, exist_ok=True)
    (root / "cfg.json").write_text(json.dumps({"d_in": 8, "d_sae": 64, "hook_name": "blocks.13.hook_resid_post"}))
    return _write(root / "sae_weights.safetensors", payload)


# ── 1. every layout ──────────────────────────────────────────────────────────


def test_a_trained_then_published_sae_is_hashed_from_its_flat_copy(data):
    """The live check's case: `hf_filepath` names the Hub folder, the local copy is flat."""
    digest = _flat_published(data, "sae_x", b"X" * 4096)
    assert not (data / "saes" / "sae_x" / "layer_13").exists()
    assert _sae_weights_sha256(_row("saes/sae_x", "layer_13")) == digest


def test_a_trained_sae_never_published_is_hashed_from_its_flat_copy(data):
    digest = _flat_published(data, "sae_t", b"T" * 4096)
    assert _sae_weights_sha256(_row("saes/sae_t", None)) == digest


def test_saelens_sparsity_beside_the_weights_is_not_a_second_sae(data):
    digest = _write(data / "saes" / "sae_s" / "sae_weights.safetensors", b"W" * 4096)
    _write(data / "saes" / "sae_s" / "sparsity.safetensors", b"S" * 4096)
    assert _sae_weights_sha256(_row("saes/sae_s", "layer_12")) == digest
    assert _sae_weights_sha256(_row("saes/sae_s", None)) == digest


def test_sparsity_is_never_taken_for_the_weights_when_the_weights_have_another_name(data):
    """No well-known name to find first: the statistics file is still not a second candidate (control w2)."""
    digest = _write(data / "saes" / "sae_n" / "l12_w16k.safetensors", b"N" * 4096)
    _write(data / "saes" / "sae_n" / "sparsity.safetensors", b"S" * 4096)
    assert _sae_weights_sha256(_row("saes/sae_n", None)) == digest


def test_the_name_miservers_loader_reads_first_wins_over_another_weights_file(data):
    """A trained SAE's community file beside a raw `checkpoint.safetensors`: miServer's `SAELoader` reads
    `sae_weights.safetensors` by name, so that is the file whose hash it compares (control w3)."""
    digest = _write(data / "saes" / "sae_c" / "sae_weights.safetensors", b"C" * 4096)
    _write(data / "saes" / "sae_c" / "checkpoint.safetensors", b"raw" * 1365)
    assert _sae_weights_sha256(_row("saes/sae_c", None)) == digest


def test_a_current_hub_download_is_hashed_where_the_download_put_it(data):
    """The download task sets `local_path` to `<root>/<hf_filepath>`; the folder is not doubled."""
    sub = "layer_12/width_16k/canonical"
    digest = _write(data / "saes" / "sae_d" / sub / "sae_weights.safetensors", b"D" * 4096)
    _write(data / "saes" / "sae_d" / "layer_13" / "sae_weights.safetensors", b"decoy" * 800)
    assert _sae_weights_sha256(_row(f"saes/sae_d/{sub}", sub)) == digest


def test_an_older_download_rooted_at_the_repository_is_scoped_by_hf_filepath(data):
    nine = _write(data / "saes" / "sae_r" / "layer_9" / "sae_weights.safetensors", b"9" * 4096)
    _write(data / "saes" / "sae_r" / "layer_10" / "sae_weights.safetensors", b"10" * 2048)
    assert _sae_weights_sha256(_row("saes/sae_r", "layer_9")) == nine


def test_a_single_file_download_is_the_file_hf_filepath_names(data):
    """`local_path` is the downloaded file's directory; another safetensors file there is a decoy."""
    digest = _write(data / "saes" / "sae_f" / "layer_12" / "l12_w16k.safetensors", b"F" * 4096)
    _write(data / "saes" / "sae_f" / "layer_12" / "l12_w65k.safetensors", b"decoy" * 800)
    assert _sae_weights_sha256(_row("saes/sae_f/layer_12", "layer_12/l12_w16k.safetensors")) == digest


def test_a_gemma_scope_sae_is_hashed_from_its_params_npz(data):
    """miServer's loader reads `params.npz` when a folder holds no safetensors file, and hashes that file."""
    sub = "layer_20/width_16k/average_l0_71"
    digest = _write(data / "saes" / "sae_g" / sub / "params.npz", b"NPZ" * 2048)
    assert _sae_weights_sha256(_row(f"saes/sae_g/{sub}", sub)) == digest


def test_a_local_file_import_is_hashed_directly(data):
    digest = _write(data / "saes" / "sae_l" / "w.safetensors", b"L" * 4096)
    assert _sae_weights_sha256(_row("saes/sae_l/w.safetensors")) == digest


def test_two_weights_files_with_nothing_to_choose_between_them_are_refused(data):
    _write(data / "saes" / "sae_a" / "a.safetensors", b"A" * 64)
    _write(data / "saes" / "sae_a" / "b.safetensors", b"B" * 64)
    with pytest.raises(ProbeExportRefused, match="holds 2 weights files"):
        _sae_weights_sha256(_row("saes/sae_a", "layer_12"))


def test_no_weights_file_is_refused_naming_what_was_looked_for(data):
    (data / "saes" / "sae_e").mkdir(parents=True)
    (data / "saes" / "sae_e" / "cfg.json").write_text("{}")
    with pytest.raises(ProbeExportRefused) as refused:
        _sae_weights_sha256(_row("saes/sae_e", "layer_13"))
    text = str(refused.value)
    assert "sae_weights.safetensors" in text and "params.npz" in text and "layer_13" in text, text


def test_a_missing_local_copy_is_refused(data):
    with pytest.raises(ProbeExportRefused, match="does not exist"):
        _sae_weights_sha256(_row("saes/never_downloaded", "layer_13"))
    with pytest.raises(ProbeExportRefused, match="no local copy"):
        _sae_weights_sha256(_row(None, "layer_13"))


# ── 2. the real exports, through their routes ────────────────────────────────


async def _seed_flat_published(session, data: Path) -> tuple[str, str]:
    from src.models.cluster_profile import ClusterProfile
    from src.models.external_sae import ExternalSAE

    digest = _flat_published(data, "sae_w5x", b"X" * 4096)
    session.add(ExternalSAE(
        id="sae_w5x", name="w5 trained then published", source="trained", status="ready",
        hf_repo_id="fixture-org/w5-saes", hf_filepath="layer_13", local_path="saes/sae_w5x",
        model_name="fixture-org/fixture-model", layer=13, hook_type="residual", n_features=64, d_model=8,
        sae_metadata={"training_hyperparameters": {"normalize_activations": "constant_norm_rescale"}}))
    await session.flush()
    profile = ClusterProfile(name="w5 profile", sae_id="sae_w5x", schema_version="1",
                             members=[{"feature_idx": 3, "strength": 1.0}])
    session.add(profile)
    await session.commit()
    return profile.id, digest


async def test_the_cluster_export_of_a_published_trained_sae_carries_its_hash(client, async_session, data):
    profile_id, digest = await _seed_flat_published(async_session, data)
    response = await client.get(f"/api/v1/cluster-profiles/{profile_id}/export")
    assert response.status_code == 200, response.text[:300]
    assert response.json()["sae"].get("weights_sha256") == digest, response.json()["sae"]


async def test_the_circuit_export_of_a_published_trained_sae_carries_its_hash(client, async_session, data):
    from src.models.circuit import Circuit

    _, digest = await _seed_flat_published(async_session, data)
    async_session.add(Circuit(
        id="crc_w5", name="w5 circuit", saes=[{"layer": 13, "sae_id": "sae_w5x"}],
        members=[{"layer": 13, "member_kind": "feature_ref", "feature": {"feature_idx": 3, "strength": 1.0}}],
        edges=[], model_id="m_w5", model_hf_id="fixture-org/fixture-model"))
    await async_session.commit()
    response = await client.get("/api/v1/circuits/crc_w5/export")
    assert response.status_code == 200, response.text[:300]
    assert [s.get("weights_sha256") for s in response.json()["saes"]] == [digest], response.json()["saes"]


async def test_a_probe_definitions_sae_block_hashes_a_published_trained_sae(async_session, data):
    """The probe export refused such an SAE outright (`ProbeExportRefused`); now its `sae` block carries the hash."""
    from src.models.external_sae import ExternalSAE

    _, digest = await _seed_flat_published(async_session, data)
    row = await async_session.get(ExternalSAE, "sae_w5x")
    reference = sae_reference(row, [3, 7])
    assert reference.weights_sha256 == digest and reference.path == "layer_13"


async def test_the_cluster_export_of_a_current_download_carries_its_hash(client, async_session, data):
    from src.models.cluster_profile import ClusterProfile
    from src.models.external_sae import ExternalSAE

    sub = "layer_12/width_16k/canonical"
    digest = _write(data / "saes" / "sae_w5d" / sub / "sae_weights.safetensors", b"D" * 4096)
    _write(data / "saes" / "sae_w5d" / sub / "sparsity.safetensors", b"S" * 4096)
    async_session.add(ExternalSAE(
        id="sae_w5d", name="w5 download", source="huggingface", status="ready", hf_repo_id="fixture-org/w5-hub",
        hf_filepath=sub, local_path=f"saes/sae_w5d/{sub}", model_name="fixture-org/fixture-model", layer=12,
        hook_type="residual", n_features=64, d_model=8))
    await async_session.flush()
    profile = ClusterProfile(name="w5 download profile", sae_id="sae_w5d", schema_version="1",
                             members=[{"feature_idx": 3, "strength": 1.0}])
    async_session.add(profile)
    await async_session.commit()
    response = await client.get(f"/api/v1/cluster-profiles/{profile.id}/export")
    assert response.status_code == 200, response.text[:300]
    assert response.json()["sae"].get("weights_sha256") == digest, response.json()["sae"]


# ── 3. cross-repo: miServer's loader and its late-bind rule ──────────────────


_SCRIPT = r'''
import json, sys
from pathlib import Path
from types import SimpleNamespace
pkg = sys.argv[1]
args = json.load(open(sys.argv[2]))
loader = __import__(pkg + ".ml.sae_loader", fromlist=["SAELoader"])
cluster = __import__(pkg + ".api.schemas.cluster", fromlist=["ClusterDefinitionV1"])
profile_service = __import__(pkg + ".services.profile_service", fromlist=["cluster_late_bind_mismatch"])
definition = cluster.ClusterDefinitionV1.model_validate(args["document"])
def attached(directory):
    path = loader.SAELoader()._find_weights_file(Path(directory))
    return path.name, loader._file_sha256(path)
x_name, x_hash = attached(args["x_dir"])
y_name, y_hash = attached(args["y_dir"])
row = SimpleNamespace(sae_id=None, name="w5", cluster_meta={"sae": definition.sae.model_dump(exclude_none=True)})
def judged(sae_id, digest):
    return profile_service.cluster_late_bind_mismatch(row, SimpleNamespace(sae_id=sae_id, sae=SimpleNamespace(weights_sha256=digest)))
print("@@W5@@" + json.dumps({"declared": definition.sae.weights_sha256, "x": [x_name, x_hash], "y": [y_name, y_hash],
                              "bind_x": judged("sae_x", x_hash), "bind_y": judged("sae_y", y_hash)}))
'''


def _absent(reason: str) -> None:
    if require_cross_repo():
        pytest.fail("the cross-repo switch is set but miServer's late-bind check cannot run: " + reason)
    pytest.skip("CROSS-REPO, SKIPPED LOUDLY: " + reason)


async def test_miservers_loader_hashes_the_same_file_and_its_late_bind_rule_refuses_a_swap(client, async_session,
                                                                                          data, tmp_path):
    repo = miserver_repo()
    pkg = miserver_package(repo)
    if pkg is None:
        _absent(f"no miServer checkout at {repo} (set MISERVER_REPO)")
    python = miserver_python(repo)
    if not python.is_file():
        _absent(f"no miServer interpreter at {python} (set MISERVER_PYTHON)")
    profile_id, x_digest = await _seed_flat_published(async_session, data)
    _write(data / "saes" / "sae_w5x" / "sparsity.safetensors", b"S" * 4096)  # SAELens' statistics, not weights
    y_digest = _flat_published(data, "sae_w5y", b"Y" * 4096)  # same shape, another run
    document = (await client.get(f"/api/v1/cluster-profiles/{profile_id}/export")).json()
    assert document["sae"]["weights_sha256"] == x_digest

    path = tmp_path / "w5.json"
    path.write_text(json.dumps({"document": document, "x_dir": str(data / "saes" / "sae_w5x"),
                                "y_dir": str(data / "saes" / "sae_w5y")}))
    env = {k: v for k, v in os.environ.items() if not k.startswith(("DATABASE_URL", "PYTHONPATH"))}
    proc = subprocess.run([str(python), "-B", "-c", _SCRIPT, pkg, str(path)], cwd=repo, env=env,
                          capture_output=True, text=True, timeout=240)
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("@@W5@@")]
    if proc.returncode != 0 or not lines:
        pytest.fail(f"miServer's check did not run (rc={proc.returncode}):\n{proc.stderr[-2000:]}")
    out = json.loads(lines[0][len("@@W5@@"):])
    # miServer reads the same file and gets the same hash the export carries.
    assert out["x"] == ["sae_weights.safetensors", x_digest] and out["declared"] == x_digest, out
    assert out["y"] == ["sae_weights.safetensors", y_digest], out
    # Its late-bind rule: X binds, Y (another file of the same shape) is refused naming both hashes.
    assert out["bind_x"] is None, out
    assert out["bind_y"] == {"declared_weights_sha256": x_digest, "attached_weights_sha256": y_digest,
                             "attached_sae_id": "sae_y"}, out
