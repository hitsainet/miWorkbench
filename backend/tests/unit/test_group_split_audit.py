"""057 FR-057.33 (X38): group-disjoint splits — the audit, its refusal, its storage and its privacy.

Red first (X38): before 057 a calibration view sharing a `pair_id` with the training split was accepted by
`POST /probe-monitors/runs` without complaint (202) — the run then placed its threshold on rows the probe memorised.

The route tests drive the real `POST /runs` over real datasets saved to disk; the MCP test drives the real tool
against a stubbed backend and asserts no approval was filed for a leaking run.
"""
from __future__ import annotations

import json
import uuid
from types import SimpleNamespace

import pytest

from src.services.probe_monitor_inputs import Example
from src.services.probe_split_audit import (
    GroupLeak,
    group_split_audit,
    require_disjoint,
    text_digest,
)

datasets = pytest.importorskip("datasets")


def _ex(i, text, label=0, pair=None, group=None):
    e = Example(index=i, messages=[{"role": "user", "content": text}], label=label, pair_id=pair)
    if group is not None:
        e.group = group
    return e


TRAIN = [_ex(i, f"training row number {i}", i % 2, pair=f"p{i // 2}") for i in range(10)]


class TestTheAudit:
    def test_a_calibration_view_sharing_one_pair_refuses(self):
        cal = [_ex(0, "a different text", pair="p3"), _ex(1, "another text", pair="zz")]
        audit = group_split_audit(TRAIN, {"cal": cal}, group_column=None, roles={"cal": "calibration"})
        assert audit["group_key_source"] == "pair_id"
        assert audit["views"]["cal"] == {"name": None, "role": "calibration", "rows": 2, "overlap_groups": 1,
                                         "overlap_digests": 0, "passed": False}
        assert audit["passed"] is False
        with pytest.raises(GroupLeak) as leak:
            require_disjoint(audit)
        assert leak.value.views == ["cal"] and leak.value.as_detail()["code"] == "group_leak"

    def test_a_clean_view_passes(self):
        clean = [_ex(0, "unseen text", pair="q1"), _ex(1, "unseen text two", pair="q2")]
        audit = group_split_audit(TRAIN, {"ev": clean}, group_column=None)
        assert audit["passed"] is True and require_disjoint(audit) is audit
        assert audit["train_rows"] == 10 and audit["train_groups"] == 5

    def test_an_exact_text_leaks_even_without_a_group(self):
        """Whitespace runs and Unicode normal form do not hide a copy."""
        copy = [_ex(0, "  training   row\tnumber 4 ")]
        audit = group_split_audit(TRAIN, {"ev": copy}, group_column=None)
        assert audit["views"]["ev"]["overlap_digests"] == 1 and audit["passed"] is False
        assert text_digest("e\u0301") == text_digest("\u00e9")

    def test_no_group_key_falls_back_to_text_digests(self):
        train = [_ex(i, f"row {i}") for i in range(4)]
        audit = group_split_audit(train, {"ev": [_ex(0, "row 9")]}, group_column=None)
        assert audit["group_key_source"] == "text_digest" and audit["train_groups"] == 0 and audit["passed"]

    def test_the_group_column_wins_over_the_pair(self):
        train = [_ex(0, "a", pair="p", group="g1")]
        audit = group_split_audit(train, {"ev": [_ex(1, "b", pair="p", group="g2")]}, group_column="topic")
        assert audit["group_key_source"] == "group_column" and audit["group_column"] == "topic"
        assert audit["passed"] is True, "the shared pair is not the key when a group column is declared"

    def test_PRIVACY_no_string_field_of_an_audit_equals_any_row_text(self):
        """FPRD section 8: counts and digests only. A row's text (or its group value) in the stored audit would carry
        user data into the run record and every MCP answer."""
        texts = {e.messages[0]["content"] for e in TRAIN} | {"secret evaluation text", "p3"}
        view = [_ex(0, "secret evaluation text", pair="p3")]
        audit = group_split_audit(TRAIN, {"ev": view}, group_column=None, names={"ev": "my view"})
        strings = []

        def walk(node):
            if isinstance(node, dict):
                for key, value in node.items():
                    strings.append(key)
                    walk(value)
            elif isinstance(node, list):
                for value in node:
                    walk(value)
            elif isinstance(node, str):
                strings.append(node)

        walk(audit)
        walk(GroupLeak(audit).as_detail())
        assert not set(strings) & texts
        assert not any(t in s for s in strings for t in ("secret evaluation", "training row"))


# ── The route, over real datasets on disk ─────────────────────────────────────

def _save(tmp_path, name, rows):
    path = tmp_path / name
    datasets.Dataset.from_list(rows).save_to_disk(str(path))
    return str(path)


def _rows(tag, n, pair_prefix):
    return [{"text": f"{tag} sentence {i}", "label": "pos" if i % 2 else "neg", "pair": f"{pair_prefix}{i // 2}"}
            for i in range(n)]


async def _world(session, tmp_path, cal_rows):
    from src.models.dataset import Dataset, DatasetStatus
    from src.models.model import Model, ModelStatus
    from src.models.probe_monitor import ProbeMonitorDataset

    model = Model(id=f"m_{uuid.uuid4().hex[:12]}", name="tiny-x38", status=ModelStatus.READY, file_path="/x",
                  architecture="LlamaForCausalLM", params_count=1)
    train_ds = Dataset(id=uuid.uuid4(), name="t", source="local", status=DatasetStatus.READY,
                       raw_path=_save(tmp_path, "train", _rows("train", 120, "p")), extra_metadata={})
    cal_ds = Dataset(id=uuid.uuid4(), name="c", source="local", status=DatasetStatus.READY,
                     raw_path=_save(tmp_path, "cal", cal_rows), extra_metadata={})
    session.add_all([model, train_ds, cal_ds])
    await session.flush()
    common = {"input_column": "text", "label_column": "label", "pair_column": "pair"}
    train = ProbeMonitorDataset(name="train view", dataset_id=train_ds.id, role="train",
                                label_mapping={"pos": "positive", "neg": "negative"},
                                counts={"positive": 60, "negative": 60}, **common)
    cal = ProbeMonitorDataset(name="cal view", dataset_id=cal_ds.id, role="calibration",
                              label_mapping={"neg": "negative"}, counts={"negative": 60}, **common)
    session.add_all([train, cal])
    await session.commit()
    return model.id, train.id, cal.id


def _calibration(pair_prefix):
    return [{"text": f"calibration sentence {i}", "label": "neg", "pair": f"{pair_prefix}{i}"} for i in range(60)]


async def _submit(client, monkeypatch, model_id, train_id, cal_id):
    from src.api.v1.endpoints import probe_monitors as endpoint

    monkeypatch.setattr(endpoint, "gpu_delay", lambda *a, **k: (lambda **kw: SimpleNamespace(id="task-x38")))
    return await client.post("/api/v1/probe-monitors/runs", json={
        "model_id": model_id, "train_dataset_id": train_id, "calibration_dataset_id": cal_id,
        "config": {"rules": ["mean"]}})


@pytest.mark.asyncio
async def test_X38_a_calibration_view_sharing_a_pair_with_training_is_refused_409(client, async_session, tmp_path,
                                                                                    monkeypatch):
    """Every training pair id `p0..p59` lands on one side of the split; a calibration set reusing all of them must
    share at least one with the training side."""
    model_id, train_id, cal_id = await _world(async_session, tmp_path, _calibration("p"))
    response = await _submit(client, monkeypatch, model_id, train_id, cal_id)
    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    assert detail["code"] == "group_leak" and detail["views"] == [cal_id]
    entry = detail["split_audit"]["views"][cal_id]
    assert entry["role"] == "calibration" and entry["overlap_groups"] > 0 and entry["passed"] is False
    from sqlalchemy import func, select

    from src.models.probe_monitor import ProbeMonitorRun

    assert (await async_session.scalar(select(func.count()).select_from(ProbeMonitorRun))) == 0


@pytest.mark.asyncio
async def test_a_clean_calibration_view_passes_and_the_audit_is_stored(client, async_session, tmp_path, monkeypatch):
    from sqlalchemy import select

    from src.models.probe_monitor import ProbeMonitorRun

    model_id, train_id, cal_id = await _world(async_session, tmp_path, _calibration("other-"))
    response = await _submit(client, monkeypatch, model_id, train_id, cal_id)
    assert response.status_code == 202, response.text
    async_session.expire_all()
    row = (await async_session.execute(select(ProbeMonitorRun).where(
        ProbeMonitorRun.id == response.json()["id"]))).scalar_one()
    assert row.split_audit["passed"] is True and row.split_audit["group_key_source"] == "pair_id"
    assert row.split_audit["views"][cal_id]["rows"] == 60
    assert json.dumps(row.split_audit).find("calibration sentence") == -1
    read = await client.get(f"/api/v1/probe-monitors/runs/{row.id}")
    assert read.json()["split_audit"]["views"][cal_id]["passed"] is True


# ── The MCP tool refuses before an approval is spent ──────────────────────────

def test_start_probe_training_run_refuses_group_leak_before_filing_an_approval():
    from tests.unit.test_mcp_probe_gpu_approval import _call, _Client

    audit = group_split_audit(TRAIN, {"pmd_cal": [_ex(0, "x", pair="p1")]}, group_column=None,
                              roles={"pmd_cal": "calibration"})

    class Leaking(_Client):
        async def _do(self, method, path, body):
            if path == "/probe-monitors/runs/forecast":
                self.calls.append((method, path, body))
                return {"checked": False, "fits": None, "time_forecast": {"forecast": False}, "split_audit": audit}
            return await super()._do(method, path, body)

    answer, calls = _call("start_probe_training_run",
                          {"model_id": "m", "train_dataset_id": "v", "calibration_dataset_id": "pmd_cal"},
                          client=Leaking())
    assert answer["refused"] == "group_leak" and answer["views"] == ["pmd_cal"]
    assert calls == [], "nothing past the forecast: no approval filed, no run queued"
