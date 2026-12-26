"""Artifact directories for the J-Lens gate tests (050): a lens file, a band report, replication reports and gates,
written the way production writes them, in a temporary registry root.

The fixtures differ where it matters: each lens file has its own bytes (so two lenses never share a digest by
construction), a band report carries a seed unless a test removes it, and a replication report names the lens digest
it was measured on, which a test can make disagree.
"""
from __future__ import annotations

import json
import secrets
from pathlib import Path
from typing import Any, Dict, Optional

from src.services.jlens_artifact_service import JLensArtifactService, slug_for


#: 052 FR-052.6: what a fixture lens was "fitted on" (stored hashes, as every fit after 052 writes them); unrelated to
#: every evaluation row, so the overlap check passes unless a test plants an overlap or passes `fit_rows=None`.
FIXTURE_FIT_ROWS = ("fixture fitting row one", "fixture fitting row two")


def make_artifact(root: Path, repo_id: str, *, lens_bytes: Optional[bytes] = None, seed: Any = 7,
                  band_report: bool = True, identity: Any = ..., fit_rows: Any = FIXTURE_FIT_ROWS) -> Any:
    """A located artifact for `repo_id` under `root`; returns its `ArtifactRef`. `seed=None` stores a band report
    WITHOUT `control_seed` (the pre-050 defect FR-050.5 refuses); `seed=...` omits the key entirely.

    `identity` is the weights identity the lens's `config.yaml` records, written the way a fit writes it: by default
    `hub_identity(repo_id=repo_id)` (what `loaded_weights` reports as current, so the two match); `None` writes no
    config (every lens fitted before 050). `fit_rows=None` writes no fitting-row hashes (every lens fitted before
    052: its overlap check reads `not_checked`)."""
    from src.services.jlens_identity import CONFIG_KEY

    directory = Path(root) / slug_for(repo_id)
    directory.mkdir(parents=True, exist_ok=True)
    if identity is ...:
        identity = hub_identity(repo_id=repo_id)
    if identity is not None:
        # 057 FR-057.26: a fit always records its target block; publish refuses a config without one.
        (directory / "config.yaml").write_text(f"{CONFIG_KEY}: {identity.model_dump_json()}\ntarget_layer: final\n")
    (directory / "lens_jacobian_lens.pt").write_bytes(lens_bytes if lens_bytes is not None else secrets.token_bytes(64))
    if fit_rows is not None:
        from src.services import jlens_overlap

        jlens_overlap.write_fit_hashes(directory, list(fit_rows))
    if band_report:
        report: dict[str, Any] = {"model_id": repo_id, "profiles": [], "boundaries": None, "derivation": "fixture"}
        if seed is not ...:
            report["control_seed"] = seed
        (directory / "band-report.json").write_text(json.dumps(report))
    ref = JLensArtifactService(Path(root)).find(repo_id)
    assert ref is not None, "fixture artifact not found by the service"
    return ref


def replace_lens(ref: Any) -> None:
    """A refit: new bytes, a new inode (written beside and renamed, as a commit does)."""
    tmp = ref.lens_path.with_name(".tmp_lens")
    tmp.write_bytes(secrets.token_bytes(64))
    tmp.replace(ref.lens_path)


def write_replication_report(ref: Any, *, lens_sha256: str, report_id: Optional[str] = None) -> str:
    from src.services.jlens_replication import REPLICATION_DIR, new_report_id

    from datetime import datetime, timezone

    from src.services.jlens_replication import EvalSetRecord, LensResult, ReplicationReport, stored_report

    report_id = report_id or new_report_id()
    directory = Path(ref.directory) / REPLICATION_DIR
    directory.mkdir(exist_ok=True)
    # The stored form the worker writes (`jlens_replication.stored_report`), not a hand-kept subset: a subset lacking
    # `model_id`, `notes` and `evaluation_sets` made the list route answer 500 and the read answer off its contract in
    # the covered-route world (050-2 review R-5).
    report = ReplicationReport(model_id=ref.slug, reference_commit="581d398613e5602a5af361e1c34d3a92ea82ba8e",
                               results=[LensResult(lens="logit", pass_at_k_auc={"multihop": 0.41}),
                                        LensResult(lens="jlens", pass_at_k_auc={"multihop": 0.57})])
    sets = [EvalSetRecord(name="multihop", source="dataset", commit="c" * 40, dataset_id="d-multihop", rows=93)]
    body = stored_report(report, report_id=report_id, slug=ref.slug, lens_sha256=lens_sha256, identity=None, sets=sets,
                         created_at=datetime(2026, 12, 9, 20, 0, tzinfo=timezone.utc))
    (directory / f"{report_id}.json").write_text(json.dumps(body))
    return report_id


def hub_identity(dtype: str = "bfloat16", revision: str = "a" * 40, repo_id: str = "org/model", **over: Any) -> Any:
    """A Hub load's `WeightsIdentity`, as a fit on a downloaded snapshot records it."""
    from src.services.jlens_identity import HUB_IDENTIFIED_BY_REVISION, WeightsIdentity

    fields = dict(repo_id=repo_id, revision=revision, quantization="FP16", dtype=dtype, origin="hub",
                  weights_sha256=None, base=None, commits_since_load=0,
                  unrecorded={"weights_sha256": HUB_IDENTIFIED_BY_REVISION})
    fields.update(over)
    return WeightsIdentity(**fields)


def loaded_weights(monkeypatch: Any, **over: Any) -> None:
    """Make `jlens_identity.current_identity(row)` answer as a downloaded Hub snapshot of `row.repo_id` would,
    without weights on disk: `hub_identity(repo_id=row.repo_id, **over)`. The comparison and the lens's own record
    stay real; only the read of the cache is replaced."""
    from src.services import jlens_identity

    monkeypatch.setattr(jlens_identity, "current_identity",
                        lambda row: hub_identity(repo_id=row.repo_id, **over))


def record_gate(ref: Any, decision: Any, *, model_id: str = "m1") -> Dict[str, Any]:
    """Record a schema-2 gate on `ref` the way `record_gate_task` does (through `bind_gate`), against the lens's own recorded
    identity (what `loaded_weights` reports for a lens made by `make_artifact`). GO and GO-AT-LARGER-SCALE cite a replication report written on this lens file.
    Returns the bound fields."""
    from src.services import jlens_identity
    from src.services.jlens_band_report import GateDecision, build_band_report, decide_gate
    from src.services.jlens_band_service import save_gate
    from src.services.jlens_gate import bind_gate

    decision = GateDecision(decision)
    report_id = None
    if decision is not GateDecision.NO_GO:
        report_id = write_replication_report(ref, lens_sha256=jlens_identity.file_digest(ref.lens_path))
    recorded = jlens_identity.lens_identity(ref)
    check = jlens_identity.compare(recorded, recorded)
    bound = bind_gate(ref, model_id=model_id, decision=decision, report_id=report_id, identity_check=check)
    claim, larger = {GateDecision.GO: (True, False), GateDecision.GO_AT_LARGER_SCALE: (False, True),
                     GateDecision.NO_GO: (False, False)}[decision]
    record = decide_gate(model_id, build_band_report(model_id, [], control_seed=7), claim, larger, "fixture",
                         replication_report_id=report_id)
    save_gate(ref.directory, record, bound=bound, decided_by="operator")
    return bound


def gated_request(block: Any = None) -> Any:
    """The `Request` a handler sees after `require_jlens_gate` ran, for tests that call a handler directly (they
    bypass the dependency, so they say what it left): `NO_LENS` unless a block is given."""
    from types import SimpleNamespace

    from src.services.jlens_gate import NO_LENS

    return SimpleNamespace(state=SimpleNamespace(jlens_gate=block or NO_LENS), headers={},
                           url=SimpleNamespace(path="/api/v1/jlens/(direct call)"))
