"""051 FR-051.16a (R4): miServer's load and mount refusals answer one way in either casing.

miServer's management routes answer `{"code": "MODEL_NOT_RESIDENT", ...}` (and `JLENS_NOT_MOUNTED`); its `/v1` routes
answer `{"error": {"code": "model_not_resident", ...}}`. `refusal()` must give the agent ONE answer per code, naming the
tool that fixes it: `miserver_load_model` for the two load codes, `miserver_mount_jlens_lens` for an unmounted lens.

Controls (0xcc/reviews/051_implementation_controls_2026-12-10.md, M24): remove `.lower()` in `_code_and_message` →
`test_uppercase_*` red; remove the `jlens_not_mounted` entry from `LOAD_REFUSALS` → `test_jlens_not_mounted` red.
"""
from __future__ import annotations

import pytest

from src.mcp_server.client import BackendError
from src.mcp_server.miserver_send import refusal


def _answer(exc: BackendError) -> tuple:
    got = refusal(exc)
    assert got is not None, exc
    return got["refused"], got["next"], [s["tool"] for s in got["next_steps"]], got["status_code"]


@pytest.mark.parametrize("code", ["model_not_resident", "model_leased"])
def test_uppercase_management_and_lowercase_v1_forms_answer_alike(code):
    management = BackendError(409, {"code": code.upper(), "message": "m", "details": {}})
    v1 = BackendError(409, {"error": {"code": code, "message": "m"}})
    assert _answer(management) == _answer(v1) == (code, "miserver_load_model", ["miserver_load_model"], 409)


def test_jlens_not_mounted():
    exc = BackendError(409, {"code": "JLENS_NOT_MOUNTED", "message": "mount it", "details": {}})
    got = refusal(exc)
    assert got["refused"] == "jlens_not_mounted"
    assert got["next"] == "miserver_mount_jlens_lens"
    assert [s["tool"] for s in got["next_steps"]] == ["miserver_mount_jlens_lens"]
    assert got["message"] == "mount it"


def test_a_non_409_is_not_a_load_refusal():
    assert refusal(BackendError(404, {"code": "JLENS_NOT_MOUNTED", "message": "m"})) is None
