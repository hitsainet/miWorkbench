"""Part C gap 9 (2026-12-13): an accepted J-Lens answer carried `lens_id: null`: the band report on the
`@neuronpedia` slot (and the publish) answered `BandTaskAccepted` without the lens id, though the request named one.

The route is called as FastAPI calls it, only the Celery dispatch and the Active Operations row replaced; the registry
is real. Control: drop `lens_id=` from the band-report route's answer -> red.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from tests.unit.test_jlens_mcp_gaps_readout_gate import REPO, _Db, _dispatch, two_lenses  # noqa: F401


@pytest.mark.parametrize("lens, use_artifact, expected", [
    ("variant", True, "variant"),
    (None, True, "default"),
    ("variant", False, None),
])
def test_the_band_report_answer_names_the_lens_it_profiles(two_lenses, monkeypatch, lens, use_artifact,  # noqa: F811
                                                           expected):
    from src.api.v1.endpoints import jlens as routes

    default, variant = two_lenses
    calls = _dispatch(monkeypatch, routes)
    db = _Db(SimpleNamespace(id="m_1", repo_id=REPO, name=REPO))
    req = routes.BandReportRequest(model_id="m_1", prompts=["p"], control_seed=1, use_artifact=use_artifact,
                                   lens_id=variant.slug if lens == "variant" else None)
    answer = asyncio.run(routes.compute_band_report(req, db))
    assert len(calls) == 1
    want = {"variant": variant.slug, "default": default.slug, None: None}[expected]
    assert answer.lens_id == want
