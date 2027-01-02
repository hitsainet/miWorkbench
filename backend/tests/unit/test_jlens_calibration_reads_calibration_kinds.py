"""054 debt (054_implementation_controls_2026-12-14): the calibration route's `set_kinds=CALIBRATION_KINDS` was pinned
by no control, in neither the pre-approval check nor the handler. A calibration could then read a `minimal_pairs` or
`annotation_labels` split as its held-apart set.

Both call sites are exercised directly (the approval gate is a route dependency, not part of either function): the
reader is replaced by a spy that records the marks it was asked for and refuses, so nothing else runs.

Controls (0xcc/reviews/enh016_review_2026-12-14.md): R1 handler passes `PAIR_KINDS` -> red; R2 pre-approval check
passes `PAIR_KINDS` -> red.
"""
from __future__ import annotations

import json

import pytest
from fastapi import HTTPException
from starlette.requests import Request

SOURCE = {"kind": "midataworks", "version_id": "dwv_1", "split": "calibration"}


@pytest.fixture
def spy(monkeypatch):
    from src.services import jlens_row_sources
    from src.services.jlens_row_sources import SourceRefused

    calls = []

    def read_rows(source, *, set_kinds=()):
        calls.append((dict(source), tuple(set_kinds)))
        raise SourceRefused("jlens_source_set_kind_wrong", "spy", status=422)

    monkeypatch.setattr(jlens_row_sources, "read_rows", read_rows)
    return calls


def _request(body):
    raw = json.dumps(body).encode()

    async def receive():
        return {"type": "http.request", "body": raw, "more_body": False}

    return Request({"type": "http", "method": "POST", "path": "/", "headers": [], "query_string": b""}, receive)


@pytest.mark.asyncio
async def test_the_handler_reads_only_watchlist_calibration_splits(spy):
    from src.api.v1.endpoints.jlens_records import CalibrationRequest, calibrate_watchlist

    body = {"source": SOURCE, "target_fpr": 0.05}
    with pytest.raises(HTTPException):
        await calibrate_watchlist("wl_1", CalibrationRequest(**body), _request(body), db=None)
    assert spy == [(SOURCE, ("watchlist_calibration",))]


@pytest.mark.asyncio
async def test_the_pre_approval_check_reads_only_watchlist_calibration_splits(spy):
    from src.api.v1.endpoints.jlens_records import _refuse_bad_calibration_rows_before_approval

    await _refuse_bad_calibration_rows_before_approval("wl_1", _request({"source": SOURCE, "target_fpr": 0.05}))
    assert spy == [(SOURCE, ("watchlist_calibration",))]
