"""The J-Lens scorer keeps the probe scorer's deadline and disconnect promise, and reads out in buckets (2026-12-23).

Observed live 2026-12-22: a `jlens_layers` call ran past 12 minutes in the API threadpool while miForge gave up at 660 s;
the scorer checked only `stop`, only between sets. Now `wsp_score.checkpoint` runs before every bucket of positions (and
before every set, every watchlist head and the record), so a call ends within one bucket of `wsp_score_timeout_seconds`
or a disconnect, and records nothing.
"""
from __future__ import annotations

import base64
import threading
import types

import pytest
import torch

from src.schemas.wsp_scoring import JlensScoreRequest
from src.services import jlens_wsp_score as js
from src.services import wsp_score
from src.services.wsp_score import ScoreAbandoned, ScoreRefused
from tests.unit.test_jlens_wsp_baseline import watch_world  # noqa: F401 - the fixture
from tests.unit.test_jlens_wsp_reachability import _request, _residuals, lens_world  # noqa: F401 - the fixture


def _scorable(w):
    from tests.support.wsp_candidate import bundle_heads, sparse_patch

    w.tasks.build_run(w.task, db=w.db, loaded=w.loaded, bundle=w.bundle, layers=[1, 2], residuals=_residuals())
    w.tasks.capture_heldout_run(w.task, db=w.db, loaded=w.loaded, bundle=w.bundle, residuals=_residuals())
    js.store_refit(w.bundle, {l: w.matrices[l] for l in (1, 2)}, prompts_seen=100, corpus_name="wiki")
    w.bundle.bundle_sha256 = w.bundle.manifest["bundle_sha256"]
    base = bundle_heads(w.bundle)
    cand, cand_npz, _ = sparse_patch(w.bundle, base, entries=[0, 9], tensor="lens_layer.1")
    ctrl, ctrl_npz, _ = sparse_patch(w.bundle, base, entries=[3, 4], delta=-0.25, tensor="lens_layer.1")
    request = _request(w.bundle, ("parent", "baseline:refit", "baseline:logit_lens", "candidate", "control:0"))
    request["heads"] = [{"label": "parent"}, {"label": "baseline:refit"}, {"label": "baseline:logit_lens"},
                        {"label": "candidate", "patch": {"manifest": cand,
                                                         "edit_npz_b64": base64.b64encode(cand_npz).decode()}},
                        {"label": "control:0", "patch": {"manifest": ctrl,
                                                         "edit_npz_b64": base64.b64encode(ctrl_npz).decode()}}]
    added = []
    db = types.SimpleNamespace(
        query=lambda model: types.SimpleNamespace(filter=lambda *a: types.SimpleNamespace(first=lambda: w.bundle)),
        add=added.append, commit=lambda: None)
    return db, JlensScoreRequest.model_validate(request), added


class _Clock:
    """`wsp_score._NOW` that jumps two hours once `trip` buckets have been read out (counted through `_bucket_figures`)."""

    def __init__(self, monkeypatch, trip):
        self.t, self.buckets, self.trip = 1000.0, 0, trip
        real = js._bucket_figures

        def counted(*a, **k):
            self.buckets += 1
            if self.buckets >= self.trip:
                self.t += 7200.0
            return real(*a, **k)

        monkeypatch.setattr(js, "_bucket_figures", counted)
        monkeypatch.setattr(wsp_score, "_NOW", lambda: self.t)


def test_a_call_past_the_deadline_mid_set_is_refused_before_the_next_bucket(lens_world, monkeypatch):
    db, body, added = _scorable(lens_world)
    monkeypatch.setattr(js.layer_figures, "__kwdefaults__", {**js.layer_figures.__kwdefaults__, "bucket": 2})
    clock = _Clock(monkeypatch, trip=1)
    with pytest.raises(ScoreRefused) as refused:
        js.score_request(db, body)
    assert refused.value.code == "score_timeout"
    assert "positions" in str(refused.value.detail())        # stopped between buckets, inside the first set
    assert clock.buckets == 1                                 # one bucket after the clock moved, no more
    assert added == []                                        # nothing recorded


def test_a_disconnect_mid_set_stops_before_the_next_bucket(lens_world, monkeypatch):
    db, body, added = _scorable(lens_world)
    monkeypatch.setattr(js.layer_figures, "__kwdefaults__", {**js.layer_figures.__kwdefaults__, "bucket": 2})
    stop = threading.Event()
    seen = []
    real = js._bucket_figures

    def hang_up(*a, **k):
        seen.append(1)
        stop.set()
        return real(*a, **k)

    monkeypatch.setattr(js, "_bucket_figures", hang_up)
    with pytest.raises(ScoreAbandoned) as gone:
        js.score_request(db, body, stop=stop)
    assert "positions" in str(gone.value)
    assert len(seen) == 1 and added == []


def test_a_call_inside_the_deadline_scores_and_records_once(lens_world, monkeypatch):
    db, body, added = _scorable(lens_world)
    monkeypatch.setattr(js.layer_figures, "__kwdefaults__", {**js.layer_figures.__kwdefaults__, "bucket": 2})
    answer = js.score_request(db, body)
    assert [s["name"] for s in answer["sets"]] == ["jlens-multihop", "jlens-multilingual", "jlens-poetry_heldout"]
    assert len(added) == 1


def test_the_record_is_refused_when_the_last_bucket_ran_late(lens_world, monkeypatch):
    db, body, added = _scorable(lens_world)
    clock = _Clock(monkeypatch, trip=10 ** 9)
    real = js.score_layers
    calls = []

    def late(*a, **k):
        out = real(*a, **k)
        calls.append(1)
        if len(calls) == 3:                                   # after the last set: only the record check is left
            clock.t += 7200.0
        return out

    monkeypatch.setattr(js, "score_layers", late)
    with pytest.raises(ScoreRefused) as refused:
        js.score_request(db, body)
    assert refused.value.code == "score_timeout" and "the record" in str(refused.value.detail())
    assert added == []


# ── batching and dtype ───────────────────────────────────────────────────────────────────────────────────────────


def _row_by_row_float64(layer, head, rows, w_u, norm, top_k):
    """The scorer's arithmetic as it was before 2026-12-23: one float64 product per row (the reference)."""
    from src.ml.jlens_metrics import excess_kurtosis

    kl_rows, top1_rows, kurt, overlaps, top1 = [], [], [], [], []
    for row in rows:
        logits = js.readout_logits(row.residuals, head, w_u, norm)
        ids = logits.argmax(-1)
        top1.extend(ids.tolist())
        kurt.extend(excess_kurtosis(r) for r in logits)
        kl_rows.append(float(js.kl_topk_tail(row.model_topk_ids, row.model_topk_probs, logits).mean()))
        top1_rows.append(float((ids == row.model_topk_ids[:, 0].long()).double().mean()))
        k = min(top_k, int(row.model_topk_ids.shape[-1]))
        ours = torch.topk(logits, k, -1).indices
        overlaps.extend(len(set(a.tolist()) & set(b.tolist())) / k for a, b in zip(ours, row.model_topk_ids[:, :k]))
    return {"kl": kl_rows, "top1": top1_rows, "kurt": sum(kurt) / len(kurt), "overlap": sum(overlaps) / len(overlaps),
            "ids": top1}


def _world(d=64, v=3000, rows=7, k=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    w_u = torch.randn(v, d, generator=g) * 0.3
    norm = js._rms_norm(torch.linspace(0.5, 1.5, d), 1e-5)
    out = []
    for i in range(rows):
        p = 1 + (i * 5) % 11
        probs = torch.softmax(torch.randn(p, v, generator=g, dtype=torch.float64) * 4, -1)
        top = torch.topk(probs, k, -1)
        out.append(js.CapturedRow(residuals=torch.randn(p, d, generator=g) * 3, model_topk_ids=top.indices,
                                  model_topk_probs=top.values.float()))
    head = js.LensHead(matrix=(torch.eye(d) + 0.1 * torch.randn(d, d, generator=g)).half(), scale=1.5)
    return head, out, w_u, norm


@pytest.mark.parametrize("bucket", [1, 4, 256])
def test_the_float32_product_stays_within_tolerance_of_float64(bucket):
    """Bucketed across rows with the float32 product, every figure matches the row-by-row float64 reference: KL and
    kurtosis to 1e-5 relative, top-1 ids, agreement and top-k overlap exactly (on data without near-ties)."""
    head, rows, w_u, norm = _world()
    ref = _row_by_row_float64(3, head, rows, w_u, norm, top_k=5)
    got = js.layer_figures(3, head, rows, w_u, norm, top_k=5, control_seed=0, bucket=bucket)
    assert got["rows"]["kl_to_model"] == pytest.approx(ref["kl"], rel=1e-5)
    assert got["rows"]["top1_agreement"] == ref["top1"]
    assert got["band"]["kurtosis"] == pytest.approx(ref["kurt"], rel=1e-5)
    assert got["diagnostics"]["topk_overlap"] == pytest.approx(ref["overlap"], rel=1e-12)


def test_the_logit_lens_matches_the_reference_too():
    _, rows, w_u, norm = _world(seed=3)
    head = js.LensHead(matrix=None)
    ref = _row_by_row_float64(3, head, rows, w_u, norm, top_k=5)
    got = js.layer_figures(3, head, rows, w_u, norm, top_k=5, control_seed=0, bucket=3)
    assert got["rows"]["kl_to_model"] == pytest.approx(ref["kl"], rel=1e-5)
    assert got["rows"]["top1_agreement"] == ref["top1"]


def test_positions_are_read_out_in_buckets_across_rows(monkeypatch):
    """The wiring: one product per bucket of positions across rows, not one per row (7 rows, 41 positions, bucket 16
    → 3 products), each bucket on the device the caller chose."""
    head, rows, w_u, norm = _world()
    seen = []
    real = js._bucket_figures

    def spy(h, *a, **k):
        seen.append((int(h.shape[0]), h.device.type, h.dtype))
        return real(h, *a, **k)

    monkeypatch.setattr(js, "_bucket_figures", spy)
    js.layer_figures(3, head, rows, w_u, norm, top_k=5, control_seed=0, bucket=16, device=torch.device("cpu"))
    total = sum(int(r.residuals.shape[0]) for r in rows)
    assert [n for n, _, _ in seen] == [16, 16, total - 32]
    assert {(d, t) for _, d, t in seen} == {("cpu", torch.float64)}


def test_the_score_request_reads_out_on_the_chosen_device(lens_world, monkeypatch):
    """`score_request` asks `score_device` once and every head's every bucket runs there."""
    db, body, _ = _scorable(lens_world)
    asked, devices = [], set()
    monkeypatch.setattr(js, "score_device", lambda v, d, **k: asked.append((v, d)) or torch.device("cpu"))
    real = js.layer_figures

    def spy(*a, **k):
        devices.add(k.get("device"))
        return real(*a, **k)

    monkeypatch.setattr(js, "layer_figures", spy)
    js.score_request(db, body)
    assert asked == [(16, 8)] and devices == {torch.device("cpu")}


def test_score_device_falls_back_to_the_cpu_without_a_card(monkeypatch):
    from src.services import gpu_placement

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(gpu_placement, "list_cards", lambda: [])
    assert js.score_device(128256, 4096) == torch.device("cpu")
    small = gpu_placement.GpuCard(index=0, uuid="GPU-a", name="x", total_mb=24000, free_mb=2000)
    big = gpu_placement.GpuCard(index=1, uuid="GPU-b", name="x", total_mb=24000, free_mb=7000)
    monkeypatch.setattr(gpu_placement, "list_cards", lambda: [small, big])
    picked = []
    monkeypatch.setattr(gpu_placement, "torch_device", lambda card: picked.append(card.uuid) or torch.device("cpu"))
    js.score_device(128256, 4096)
    assert picked == ["GPU-b"]                                # the card with room, by UUID, at ~7 GB free
    picked.clear()
    monkeypatch.setattr(gpu_placement, "list_cards", lambda: [small])
    assert js.score_device(128256, 4096) == torch.device("cpu") and picked == []   # 2 GB free holds no 128k W_U
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(gpu_placement, "list_cards", lambda: [big])
    assert js.score_device(128256, 4096) == torch.device("cpu") and picked == []


def test_the_band_cache_reproduces_jlens_metrics():
    """`BandCache` is `jlens_metrics.excess_fve` / `effective_dimensionality` with each SVD taken once: equal figures,
    and a second set on the same head takes no new SVD (rank-deficient directions included, MIS-E2E-088)."""
    from src.ml.jlens_metrics import effective_dimensionality, excess_fve

    g = torch.Generator().manual_seed(5)
    full = torch.eye(12) + 0.3 * torch.randn(12, 12, generator=g)
    deficient = torch.cat([torch.randn(3, 12, generator=g)] * 4)          # rank 3
    cache = js.BandCache()
    for matrix in (full, deficient):
        for seed_rows in (1, 2):
            x = torch.randn(30 + seed_rows, 12, generator=g)
            assert cache.excess_fve(x, matrix, control_seed=7) == pytest.approx(excess_fve(x, matrix, control_seed=7),
                                                                                 rel=1e-12, abs=1e-12)
        assert cache.effective_dimensionality(matrix) == effective_dimensionality(matrix)
    assert cache.svds == 8 + 2                                 # eight shared controls, one per head
    rows = [object()]
    x = torch.randn(25, 12, generator=g)
    for matrix in (full, deficient):                            # the controls' FVE shared per set: same figures
        assert cache.excess_fve(x, matrix, control_seed=7, rows_owner=rows) == pytest.approx(
            excess_fve(x, matrix, control_seed=7), rel=1e-12, abs=1e-12)
    assert len(cache._control_fve) == 1


def test_a_call_takes_each_heads_svd_once_across_sets(lens_world, monkeypatch):
    """The wiring: `score_request` hands ONE cache to every set, so a head's SVD is not repeated per set."""
    db, body, _ = _scorable(lens_world)
    made = []
    real = js.BandCache

    class Spy(real):
        def __init__(self, **kw):
            super().__init__(**kw)
            made.append(self)

    monkeypatch.setattr(js, "BandCache", Spy)
    js.score_request(db, body)
    assert len(made) == 1
    assert made[0].svds == 8 + 4                               # 8 controls + parent, refit, candidate, control:0
    assert len(made[0]._control_fve) == 3                     # the controls' FVE once per set, not once per head


def test_a_call_past_the_deadline_during_the_band_svds_is_refused(lens_world, monkeypatch):
    """The SVDs behind the band figures are checked one by one (each is ~13 s at Llama size): a clock that moves on
    the first SVD refuses the call before the second."""
    db, body, added = _scorable(lens_world)
    clock = _Clock(monkeypatch, trip=10 ** 9)
    real = torch.linalg.svd
    seen = []

    def svd(*a, **k):
        seen.append(1)
        clock.t += 7200.0
        return real(*a, **k)

    monkeypatch.setattr(torch.linalg, "svd", svd)
    with pytest.raises(ScoreRefused) as refused:
        js.score_request(db, body)
    assert refused.value.code == "score_timeout" and "SVD" in str(refused.value.detail())
    assert len(seen) == 1 and added == []


def test_a_watchlist_call_past_the_deadline_mid_set_is_refused_before_the_next_head(watch_world, monkeypatch):
    """`score_watchlist_request` checks before every head of every set: the clock moves on the first set's first head
    (the recut and the diff-of-means baseline are calls 1 and 2), and the call is refused before the second head, recording nothing."""
    from src.services import jlens_wsp_export as ex
    from tests.unit.test_jlens_wsp_baseline import _calibration_rows, _wl_request

    w = watch_world
    w.tasks.build_run(w.task, db=w.db, loaded=w.loaded, bundle=w.bundle, layers=[1, 2], residuals=_residuals(),
                      calibration_rows=_calibration_rows())
    w.tasks.capture_heldout_run(w.task, db=w.db, loaded=w.loaded, bundle=w.bundle, residuals=_residuals())
    clock = _Clock(monkeypatch, trip=10 ** 9)
    real = ex.watchlist_dot_scores
    calls = []

    def scored(*a, **k):
        calls.append(1)
        if len(calls) == 3:
            clock.t += 7200.0
        return real(*a, **k)

    monkeypatch.setattr(ex, "watchlist_dot_scores", scored)
    added = []
    db = types.SimpleNamespace(
        query=lambda model: types.SimpleNamespace(filter=lambda *a: types.SimpleNamespace(first=lambda: w.bundle)),
        add=added.append, commit=lambda: None)
    heads = [{"label": "parent"}, {"label": "baseline:threshold_recut"}, {"label": "baseline:diff_of_means"}]
    with pytest.raises(ScoreRefused) as refused:
        js.score_request(db, JlensScoreRequest.model_validate(_wl_request(w.bundle, heads)))
    assert refused.value.code == "score_timeout" and "head" in str(refused.value.detail())
    assert len(calls) == 3 and added == []


def test_a_disconnect_before_a_set_stops_at_the_set(lens_world, monkeypatch):
    """The per-set check: a caller gone before the first set stops the call there, before any bucket or SVD."""
    db, body, added = _scorable(lens_world)
    stop = threading.Event()
    stop.set()
    with pytest.raises(ScoreAbandoned) as gone:
        js.score_request(db, body, stop=stop)
    assert str(gone.value).endswith("stopped before set jlens-multihop, nothing recorded") and added == []


def test_a_jlens_score_call_runs_under_the_scorer_thread_bound(monkeypatch):
    """The J-Lens scorer runs inside the API process: it must take `wsp_score_torch_threads`, as the probe scorer
    does, and put the count back after (2026-12-22)."""
    import torch

    from src.services import jlens_wsp_score, wsp_score

    seen = {}
    monkeypatch.setattr(wsp_score, "effective", lambda: type("E", (), {"wsp_score_torch_threads": 3})())
    monkeypatch.setattr(wsp_score, "_usable_cpus", lambda: 32)

    def fake(db, request, *, caller=None, stop=None):
        seen["threads"] = torch.get_num_threads()
        return {"ok": True}

    monkeypatch.setattr(jlens_wsp_score, "_score_request", fake)
    before = torch.get_num_threads()
    assert jlens_wsp_score.score_request(None, None) == {"ok": True}
    assert seen["threads"] == 3
    assert torch.get_num_threads() == before


def _timed(monkeypatch, card_s, cpu_s, calls=None):
    """Inject the float64 probe: `card_s` on a card, `cpu_s` on the CPU (a callable raises); fresh cache."""
    monkeypatch.setattr(js, "_FP64_TIMINGS", {})

    def seconds(device, n=js.FP64_PROBE_SIZE):
        if calls is not None:
            calls.append(str(device))
        value = card_s if device.type == "cuda" else cpu_s
        return value() if callable(value) else value

    monkeypatch.setattr(js, "_fp64_seconds", seconds)


def test_the_band_svds_go_to_the_readout_card_when_it_holds_them(monkeypatch):
    """`band_device`: the readout's card when its free memory holds the SVD working set AND it runs float64 faster than
    the CPU; else the CPU; the CPU readout always bands on the CPU. No GPU here: the card and the timing are mocked."""
    card = torch.device("cuda", 0)
    _timed(monkeypatch, 0.01, 0.05)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (64 * 1024**3, 80 * 1024**3))
    assert js.band_device(4096, card) is card
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (1 * 1024**3, 80 * 1024**3))   # 2 GB working set
    assert js.band_device(4096, card) == torch.device("cpu")

    def broken(d):
        raise RuntimeError("no driver")

    monkeypatch.setattr(torch.cuda, "mem_get_info", broken)
    assert js.band_device(4096, card) == torch.device("cpu")
    assert js.band_device(4096, torch.device("cpu")) == torch.device("cpu")


def test_a_card_slower_at_float64_bands_on_the_cpu(monkeypatch):
    """2026-12-26: a 3090 ran the d_model-4096 band figures ~4x slower than the CPU (float64 at a fraction of float32).
    A card with room but slower float64 than the CPU is not chosen."""
    card = torch.device("cuda", 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (64 * 1024**3, 80 * 1024**3))
    _timed(monkeypatch, 0.20, 0.05)
    assert js.band_device(4096, card) == torch.device("cpu")
    _timed(monkeypatch, 0.05, 0.05)   # a tie is not faster
    assert js.band_device(4096, card) == torch.device("cpu")


def test_a_failed_timing_bands_on_the_cpu(monkeypatch):
    card = torch.device("cuda", 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (64 * 1024**3, 80 * 1024**3))

    def boom():
        raise RuntimeError("cusolver failed")

    _timed(monkeypatch, boom, 0.05)
    assert js.band_device(4096, card) == torch.device("cpu")


def test_a_short_card_is_never_timed(monkeypatch):
    card = torch.device("cuda", 0)
    calls = []
    _timed(monkeypatch, 0.01, 0.05, calls)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (1 * 1024**3, 80 * 1024**3))
    assert js.band_device(4096, card) == torch.device("cpu")
    assert calls == []


def test_the_float64_timing_runs_once_per_device(monkeypatch):
    """Measured once per process and card: repeated calls reuse it; a second card is measured on its own."""
    calls = []
    _timed(monkeypatch, 0.01, 0.05, calls)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (64 * 1024**3, 80 * 1024**3))
    for _ in range(3):
        assert js.band_device(4096, torch.device("cuda", 0)) == torch.device("cuda", 0)
    assert calls == ["cuda:0", "cpu"]
    assert js.band_device(4096, torch.device("cuda", 1)) == torch.device("cuda", 1)
    assert calls == ["cuda:0", "cpu", "cuda:1", "cpu"]


def test_the_float64_probe_times_a_real_svd_quickly():
    """The real probe on the CPU: a positive time, well under a second (it runs inside a scoring call)."""
    seconds = js._fp64_seconds(torch.device("cpu"))
    assert 0 < seconds < 1.0


def test_a_call_hands_the_band_cache_the_band_device(lens_world, monkeypatch):
    """The wiring: `score_request` asks `band_device` with the readout's device and gives its answer to the cache."""
    db, body, _ = _scorable(lens_world)
    chosen = torch.device("cpu")
    asked, made = [], []
    monkeypatch.setattr(js, "score_device", lambda *a, **k: chosen)
    monkeypatch.setattr(js, "band_device", lambda d_model, preferred: asked.append((d_model, preferred)) or chosen)
    real = js.BandCache

    class Spy(real):
        def __init__(self, **kw):
            super().__init__(**kw)
            made.append(kw.get("device"))

    monkeypatch.setattr(js, "BandCache", Spy)
    js.score_request(db, body)
    assert len(asked) == 1 and asked[0][1] is chosen and made == [chosen]


def test_the_band_cache_runs_its_svds_on_its_device(monkeypatch):
    """Every SVD input sits on the cache's device (the CPU here, the only device on this machine)."""
    seen = []
    real = torch.linalg.svd
    monkeypatch.setattr(torch.linalg, "svd", lambda a, *r, **k: seen.append(a.device) or real(a, *r, **k))
    cache = js.BandCache(device=torch.device("cpu"))
    cache.excess_fve(torch.randn(20, 6, dtype=torch.float64), torch.randn(3, 6), control_seed=1)
    assert seen and all(d == cache.device for d in seen)


def test_a_watchlist_candidate_patch_by_reference_is_fetched_through_patch_arrays(watch_world, monkeypatch):
    """The watchlist path resolves a candidate's patch through `patch_arrays`, so a `patch_ref` head is fetched from
    miForge there exactly as on the lens path (reverting the call site to the inline bytes turns this red)."""
    from tests.unit.test_jlens_wsp_baseline import _calibration_rows, _wl_request

    w = watch_world
    w.tasks.build_run(w.task, db=w.db, loaded=w.loaded, bundle=w.bundle, layers=[1, 2], residuals=_residuals(),
                      calibration_rows=_calibration_rows())
    w.tasks.capture_heldout_run(w.task, db=w.db, loaded=w.loaded, bundle=w.bundle, residuals=_residuals())
    seen = []

    def fetched(label, patch):
        seen.append((label, patch.patch_ref.candidate_id if patch.patch_ref else None))
        raise ScoreRefused("patch_ref_unavailable", "stop here")

    monkeypatch.setattr(js, "patch_arrays", fetched)
    db = types.SimpleNamespace(
        query=lambda model: types.SimpleNamespace(filter=lambda *a: types.SimpleNamespace(first=lambda: w.bundle)),
        add=lambda *_: None, commit=lambda: None)
    ref = {"candidate_id": "wspc_0123456789ab", "patch_sha256": "0" * 64}
    heads = [{"label": "parent"},
             {"label": "candidate", "patch": {"manifest": {"tensors": [{"name": "watchlist_directions"}]},
                                              "patch_ref": ref}}]
    with pytest.raises(ScoreRefused) as refused:
        js.score_request(db, JlensScoreRequest.model_validate(_wl_request(w.bundle, heads)))
    assert refused.value.code == "patch_ref_unavailable"
    assert seen == [("candidate", "wspc_0123456789ab")]
