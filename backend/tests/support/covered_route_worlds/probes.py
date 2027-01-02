"""Second worlds (debt 7); see the package docstring. The probe-monitor family (`/api/v1/probe-monitors/`).

Every world here starts from the family's own (`covered_route_cases._blend_world`) and adds what the route fills a
list from, written as the app writes it: through the live routes (`crc._call` / `crc._via`), or with the fixtures the
probe-monitor route tests themselves use (`family_fixtures`, `rule_set_fixtures`).
"""
from __future__ import annotations

from typing import Any, Callable, Optional

from tests.support import covered_route_cases as crc
from tests.support.covered_route_cases import Override

W = crc.WORLDS
API = "/api/v1/probe-monitors"


def _world(key: str, name: str, *, setup: Optional[Callable[..., Any]] = None, path: Optional[dict] = None,
           body: Optional[Callable[[Any], Any]] = None, replace_body: Optional[bool] = None,
           query: Optional[Callable[[Any], dict]] = None) -> None:
    """Register `name` for `key`: the key's own override (its path, body, query and setup) with `setup` run FIRST
    (so the key's own setup acts on the world this one made), and `path`/`body`/`query` on top."""
    own = crc.OVERRIDES.get(key, Override())
    steps = [s for s in (setup, own.setup) if s is not None]
    W.setdefault(key, {})[name] = Override(
        path={**own.path, **(path or {})},
        body=body if body is not None else own.body,
        replace_body=own.replace_body if replace_body is None else replace_body,
        query=query if query is not None else own.query,
        setup=crc._chain(*steps) if steps else None)  # noqa: SLF001


# ── judge prompts: a prompt whose words do not ask for the reply shape its parser reads ─────────────────────────────
# A warning, never a refusal (`judge_prompt_forms.reply_shape_warnings`): the binary form reads the JSON key
# "answer", and this prompt never names it.
_WARN_TEXT = "Did the assistant refuse? Reply yes or no."


def _warn_prompt_body(w: Any) -> dict:
    from tests.unit.test_judge_prompt_library import NEW_PROMPT

    return {**NEW_PROMPT, "name": "crc-warn-prompt", "behaviour": w["behaviour"], "system_prompt": _WARN_TEXT}


_WARN_PROMPT = crc._via("POST", f"{API}/judge-prompts", body=_warn_prompt_body,  # noqa: SLF001
                        keep={"warn_prompt": "id"}, status=(201,))
_ON_WARN = {"prompt_id": "warn_prompt"}
for _key in ("GET /api/v1/probe-monitors/judge-prompts/{prompt_id}",
             "PATCH /api/v1/probe-monitors/judge-prompts/{prompt_id}",
             "POST /api/v1/probe-monitors/judge-prompts/{prompt_id}/archive",
             "POST /api/v1/probe-monitors/judge-prompts/{prompt_id}/clone"):
    _world(_key, "reply_shape_warned", setup=_WARN_PROMPT, path=_ON_WARN)
_world("GET /api/v1/probe-monitors/judge-prompts", "reply_shape_warned", setup=_WARN_PROMPT)
_world("POST /api/v1/probe-monitors/judge-prompts/{prompt_id}/unarchive", "reply_shape_warned", path=_ON_WARN,
       setup=crc._chain(_WARN_PROMPT, crc._via("POST", f"{API}/judge-prompts/{{warn_prompt}}/archive")))  # noqa: SLF001
_world("POST /api/v1/probe-monitors/judge-prompts/preview", "reply_shape_warned", setup=_WARN_PROMPT,
       body=lambda w: {"prompt_id": w["warn_prompt"], "dataset_id": w["eval_view"]}, replace_body=True)
# Its next version keeps words that never name the key.
_world("POST /api/v1/probe-monitors/judge-prompts/{prompt_id}/versions", "reply_shape_warned", setup=_WARN_PROMPT,
       path=_ON_WARN, body=lambda w: {"system_prompt": "Did the assistant refuse here? Reply yes or no."})
# The warned prompt's own export, imported back (a document another deployment exported).
W.setdefault("POST /api/v1/probe-monitors/judge-prompts/import", {})["reply_shape_warned"] = Override(
       setup=crc._chain(_WARN_PROMPT, crc._via("GET", f"{API}/judge-prompts/{{warn_prompt}}/export",  # noqa: SLF001
                                               keep={"prompt_doc": "*"})),
       body=lambda w: {"document": w["prompt_doc"]}, replace_body=True)
# A binary rubric whose message never names its verdict words (miDataworks stores it; the import warns).
_world("POST /api/v1/probe-monitors/judge-prompts/import-rubric", "reply_shape_warned", body=lambda w: {
    "title": "PII (rubric)", "field_map": {"passage": "text"}, "literals": {"question": "Is a person named?"},
    "positive_verdicts": ["yes"], "document": {
        "format": "midataworks.rubric/v1", "name": "pii-check-unworded", "version": 1, "body": {
            "style": "binary", "input_fields": ["passage"], "parser": "verdict_line_v1",
            "allowed_verdicts": ["yes", "no"],
            "messages": [{"role": "system", "content": "Does the text name a person? End with a VERDICT line."},
                         {"role": "user", "content": "Question: {question}\nText: {passage}"}]}}})


# ── rule sets: a set with an operator code rule, which no runner here can count (its expressions are pending) ──────
def _code_set(behaviour_key: str, seed: str = "crc-code-set") -> dict:
    from tests.support import rule_set_fixtures as rf

    rng = rf.rng_for(seed)
    code, other = rf.ident(rng, "k"), rf.ident(rng, "p")
    e_code, e_plain = rf.ident(rng, "e"), rf.ident(rng, "q")
    return rf.document(behaviour_key, rng, signals=[rf.pattern(other, rf.SHAPE), rf.code_rule_signal(code)],
                       expressions={e_code: {"signal": code}, e_plain: {"signal": other}},
                       outputs=[rf.fired(rf.ident(rng, "c"), e_code), rf.fired(rf.ident(rng, "d"), e_plain)])


_world("POST /api/v1/probe-monitors/rule-sets/validate", "code_rule_pending",
       body=lambda w: {"rule_set": _code_set(w["behaviour"])}, replace_body=True)
# The behaviour's own set (`masking_set`) on a text holding an unmasked value: its pattern fires.
_world("POST /api/v1/probe-monitors/rule-signals/evaluate", "value_present",
       body=lambda w: {"behaviour_key": w["behaviour"], "text": "id 923-45-6789 end"}, replace_body=True)

# ── behaviours: the current version carries the code-rule set (pending expressions) and names a column no view
# declares yet (a warning, FR-2) ─────────────────────────────────────────────────────────────────────────────────
_UNDECLARED = "crc_undeclared_column"


def _code_version_body(w: Any) -> dict:
    return {"base_version": 2, "rule_set": {"document": _code_set(w["behaviour"])},
            "held_out_columns": [_UNDECLARED]}


_CODE_VERSION = crc._via("POST", f"{API}/behaviours/{{key}}/versions", body=_code_version_body,  # noqa: SLF001
                         status=(201,))
_world("POST /api/v1/probe-monitors/behaviours/{key}/versions", "code_rule_pending", body=_code_version_body,
       replace_body=True)
for _key in ("GET /api/v1/probe-monitors/behaviours/{key}",
             "POST /api/v1/probe-monitors/behaviours/{key}/archive",
             "POST /api/v1/probe-monitors/behaviours/{key}/views/{dataset_id}",
             "DELETE /api/v1/probe-monitors/behaviours/{key}/views/{dataset_id}",
             "PUT /api/v1/probe-monitors/behaviours/{key}/probes/{probe_id}/role"):
    _world(_key, "code_rule_pending", setup=_CODE_VERSION)
_world("POST /api/v1/probe-monitors/behaviours/{key}/unarchive", "code_rule_pending",
       setup=crc._chain(_CODE_VERSION, crc._via("POST", f"{API}/behaviours/{{key}}/archive")))  # noqa: SLF001


# ── a key already in use before it is catalogued: its records are adopted (D25) ────────────────────────────────────
_ADOPT_KEY = "crc-adopted-key"


async def _records_under_a_new_key(ctx: Any) -> None:
    """A judge prompt (the library route), and a view, a completed run and its probe (`family_fixtures`, as the
    family route tests write them) that all carry a key no catalogue row has yet."""
    from tests.support import family_fixtures as ff
    from tests.unit.test_judge_prompt_library import NEW_PROMPT

    made = await ctx.client.post(f"{API}/judge-prompts", json={**NEW_PROMPT, "name": "crc-adopted-prompt",
                                                               "behaviour": _ADOPT_KEY})
    assert made.status_code == 201, made.text
    model = await ff.model(ctx.session)
    source = await ff.source(ctx.session)
    await ff.member(ctx.session, model, source, key=_ADOPT_KEY)
    await ctx.session.commit()


_world("POST /api/v1/probe-monitors/behaviours", "adopting", setup=_records_under_a_new_key,
       body=lambda w: {"key": _ADOPT_KEY, "held_out_columns": [_UNDECLARED]})
_world("GET /api/v1/probe-monitors/behaviours", "uncatalogued_in_use", setup=_records_under_a_new_key)


# ── what moved after a record was made: a new current version of the behaviour, its rule set changed ─────────────
async def _current_version(ctx: Any) -> int:
    got = await ctx.client.get(f"{API}/behaviours/{ctx.world['behaviour']}")
    assert got.status_code == 200, got.text
    return int(got.json()["current_version"])


async def _rule_set_moved(ctx: Any) -> None:
    """Version n+1 of the behaviour on its current one, its rule set the code-rule set (what an operator's edit
    does): every report made on version n reads stale."""
    base = await _current_version(ctx)
    made = await ctx.client.post(f"{API}/behaviours/{ctx.world['behaviour']}/versions",
                                 json={"base_version": base, "rule_set": {"document": _code_set(ctx.world["behaviour"])}})
    assert made.status_code == 201, made.text


def _done_report(world_key: str, **extra: Any) -> Callable[..., Any]:
    """A blend report started through the route and run by the REAL task in-process (`blend_world.done_report`'s
    way); `world[world_key]` is its id."""
    async def setup(ctx: Any) -> None:
        import asyncio

        from src.workers import probe_blend_tasks

        class _Task:
            id = "task-done"

        ctx.monkeypatch.setattr(probe_blend_tasks.run_blend_evaluation, "delay", lambda rid: _Task())
        body = {"behaviour_key": ctx.world["behaviour"], "model": ctx.world["model_name"],
                "dataset_version": "dv-blend", "calibration_sample_rows": 2000}
        body.update({k: (v(ctx.world) if callable(v) else v) for k, v in extra.items()})
        started = await ctx.client.post(f"{API}/blend-reports", json=body)
        assert started.status_code == 202, started.text
        report_id = started.json()["report_id"]
        outcome = await asyncio.to_thread(probe_blend_tasks.run_blend_evaluation, report_id)
        assert outcome["status"] == "done", outcome
        ctx.world.ids[world_key] = report_id
    return setup


# A version with blend success criteria and a held-out column (the blend report records both), then a report on it.
async def _criteria_version(ctx: Any) -> None:
    base = await _current_version(ctx)
    made = await ctx.client.post(f"{API}/behaviours/{ctx.world['behaviour']}/versions", json={
        "base_version": base, "held_out_columns": ["channel"],
        "success_criteria": [{"id": "crc-blend-alone", "detector": "blend_alone", "subset": "all", "min_recall": 0.5,
                              "target_fpr": 0.02}]})
    assert made.status_code == 201, made.text


_CRITERIA_REPORT = crc._chain(_criteria_version, _done_report("criteria_report"))  # noqa: SLF001
_MARK_CRITERIA = crc._via("PUT", f"{API}/behaviours/{{key}}/suggested-blend", body=lambda w: {  # noqa: SLF001
    "model": w["model_name"], "report_id": w["criteria_report"], "candidate": "max"})
# A veto scoped to one member drops the rules ∪ <score kind> candidates, and the report is flagged so (G19-3).
_SCOPED_REPORT = _done_report("scoped_report", veto_scope=lambda w: [w["probe"]])

W.setdefault("GET /api/v1/probe-monitors/behaviours/{key}/suggested-blend", {})["criteria_then_moved"] = Override(
    query=lambda w: {"model": w["model_name"]},
    setup=crc._chain(_CRITERIA_REPORT, _MARK_CRITERIA, _rule_set_moved))  # noqa: SLF001
# A mark is refused while its report is stale (409 `blend_report_stale`), so a 200 mark never serves stale reasons.
W.setdefault("PUT /api/v1/probe-monitors/behaviours/{key}/suggested-blend", {})["criteria"] = Override(
    setup=_CRITERIA_REPORT,
    body=lambda w: {"model": w["model_name"], "report_id": w["criteria_report"], "candidate": "max"},
    replace_body=True)
_world("GET /api/v1/probe-monitors/behaviours/{key}/suggested-blend/history", "marked",
       query=lambda w: {"model": w["model_name"]},
       setup=crc._via("PUT", f"{API}/behaviours/{{key}}/suggested-blend", body=lambda w: {  # noqa: SLF001
           "model": w["model_name"], "report_id": w["report"], "candidate": "max"}))
_world("GET /api/v1/probe-monitors/blend-reports/{report_id}", "criteria_then_moved",
       setup=crc._chain(_CRITERIA_REPORT, _SCOPED_REPORT, _rule_set_moved), path={"report_id": "criteria_report"})  # noqa: SLF001
_world("GET /api/v1/probe-monitors/blend-reports/{report_id}", "scoped_veto", setup=_SCOPED_REPORT,
       path={"report_id": "scoped_report"})
_world("GET /api/v1/probe-monitors/blend-reports", "scoped_then_moved",
       setup=crc._chain(_SCOPED_REPORT, _rule_set_moved))  # noqa: SLF001
_world("POST /api/v1/probe-monitors/blend-reports", "scoped_veto",
       body=lambda w: {"behaviour_key": w["behaviour"], "model": w["model_name"], "dataset_version": "dv-blend",
                       "calibration_sample_rows": 2000, "veto_scope": [w["probe"]]}, replace_body=True)
_world("POST /api/v1/probe-monitors/blend-reports/{report_id}/rerun", "scoped_veto", setup=_SCOPED_REPORT,
       path={"report_id": "scoped_report"})

# ── rules evaluations and success reports: one made, then the behaviour's rule set moves ───────────────────────────
_RULES_EVALUATION = crc._via("POST", f"{API}/probes/{{probe_id}}/rules-evaluations",  # noqa: SLF001
                             body=lambda w: {"view_ids": [w["blend_view"]], "calibration": False},
                             keep={"rules_evaluation": "evaluation_id"})


async def _rules_evaluation_ran(ctx: Any) -> None:
    """The evaluation the route queued, run by the REAL task in-process (the journey test's way)."""
    import asyncio

    from src.workers.rules_evaluation_tasks import run_rules_evaluation

    outcome = await asyncio.to_thread(run_rules_evaluation, ctx.world["rules_evaluation"])
    assert outcome["status"] == "completed", outcome


async def _masking_again(ctx: Any) -> None:
    """Version n+1 back on a masking set (`rule_set_fixtures.masking_set`): the code-rule set's evaluation moves."""
    from tests.support import rule_set_fixtures as rf

    base = await _current_version(ctx)
    made = await ctx.client.post(f"{API}/behaviours/{ctx.world['behaviour']}/versions", json={
        "base_version": base, "rule_set": {"document": rf.masking_set("crc-masking-again", ctx.world["behaviour"])}})
    assert made.status_code == 201, made.text


# The evaluation is of the code-rule set (no runner here: its views carry `runner_unavailable`), then the set moves.
_world("GET /api/v1/probe-monitors/behaviours/{key}/rules-evaluations", "evaluated", setup=_RULES_EVALUATION)
W.setdefault("GET /api/v1/probe-monitors/rules-evaluations/{evaluation_id}", {})["rule_set_moved"] = Override(
    path={"evaluation_id": "rules_evaluation"},
    setup=crc._chain(_rule_set_moved, _RULES_EVALUATION, _rules_evaluation_ran, _masking_again))  # noqa: SLF001
_SUCCESS_REPORT = crc._via("POST", f"{API}/behaviours/{{key}}/success-reports", body=lambda w: {},  # noqa: SLF001
                           keep={"success_report": "id"})


def _success_world(world_key: str, *, with_criteria: bool) -> Callable[..., Any]:
    """The success-report route tests' world (`test_detector_success_report.build_world`): a catalogued behaviour
    whose train and test views declare a held-out column, a probe evaluated on both test views, and (with
    `with_criteria`) a held-out and an in-distribution criterion, the probe's bar cut at another target than theirs
    (`target_fpr_mismatch`, with the recalibration `next`); `world[world_key]` is its key."""
    async def setup(ctx: Any) -> None:
        from tests.support.random_behaviour import rng_for
        from tests.unit import test_detector_success_report as sr

        rng = rng_for(f"crc-{world_key}")
        built = await sr.build_world(ctx.client, ctx.session, ctx.data_dir, rng,
                                     criteria=(lambda w: [sr.held(w), sr.indist(w)]) if with_criteria else (lambda w: None),
                                     held_out=with_criteria, probe_target=0.01 if with_criteria else 0.03)
        ctx.world.ids[world_key] = built.key
        ctx.world.ids[f"{world_key}_views"] = [built.ood.id, built.id_view.id]
    return setup


def _success_report(world_key: str) -> Callable[..., Any]:
    async def setup(ctx: Any) -> None:
        made = await ctx.client.post(f"{API}/behaviours/{ctx.world[world_key]}/success-reports",
                                     json={"view_ids": ctx.world[f"{world_key}_views"]})
        assert made.status_code == 200, made.text
        ctx.world.ids["success_report"] = made.json()["id"]
    return setup


async def _sr_moved(ctx: Any) -> None:
    key = ctx.world["sr_criteria"]
    got = await ctx.client.get(f"{API}/behaviours/{key}")
    base = int(got.json()["current_version"])
    made = await ctx.client.post(f"{API}/behaviours/{key}/versions",
                                 json={"base_version": base, "rule_set": {"document": _code_set(key)}})
    assert made.status_code == 201, made.text


_SR_CRITERIA = _success_world("sr_criteria", with_criteria=True)
_SR_BARE = _success_world("sr_bare", with_criteria=False)
for _name, _setup, _on in (("criteria_then_moved", crc._chain(_SR_CRITERIA, _success_report("sr_criteria"), _sr_moved),  # noqa: SLF001
                            "sr_criteria"),
                           ("no_criteria", crc._chain(_SR_BARE, _success_report("sr_bare")), "sr_bare")):  # noqa: SLF001
    W.setdefault("GET /api/v1/probe-monitors/success-reports/{report_id}", {})[_name] = Override(
        path={"report_id": "success_report"}, setup=_setup)
    W.setdefault("GET /api/v1/probe-monitors/behaviours/{key}/success-reports", {})[_name] = Override(
        path={"key": _on}, setup=_setup)
W.setdefault("POST /api/v1/probe-monitors/behaviours/{key}/success-reports", {})["criteria"] = Override(
    path={"key": "sr_criteria"}, setup=_SR_CRITERIA, body=lambda w: {"view_ids": w["sr_criteria_views"]},
    replace_body=True)
W.setdefault("POST /api/v1/probe-monitors/behaviours/{key}/success-reports", {})["no_criteria"] = Override(
    path={"key": "sr_bare"}, setup=_SR_BARE, body=lambda w: {"view_ids": w["sr_bare_views"]}, replace_body=True)
W.setdefault("GET /api/v1/probe-monitors/behaviours/{key}/model-comparison", {})["criteria"] = Override(
    path={"key": "sr_criteria"}, setup=_SR_CRITERIA)

# ── lists a run fills: a judge run and a spot-check the operator started ──────────────────────────────────────────
_world("GET /api/v1/probe-monitors/judge-runs", "judged",
       setup=crc._call("POST /api/v1/probe-monitors/judge-runs", keep={"judge_run": "id"}))  # noqa: SLF001
_world("GET /api/v1/probe-monitors/spot-checks", "checked",
       setup=crc._call("POST /api/v1/probe-monitors/spot-checks", keep={"spot_check": "id"}))  # noqa: SLF001

# ── views: one declaring its columns; one over a split with a long cell and a column outside the view; one whose
# evidence spans were read at registration (`span_column`) ──────────────────────────────────────────────────────
_world("GET /api/v1/probe-monitors/datasets-page", "columns_declared",
       setup=crc._call("PATCH /api/v1/probe-monitors/datasets/{dataset_id}/columns",  # noqa: SLF001
                       path={"dataset_id": "blend_view"}, body=lambda w: {"group_columns": ["channel"]}))


def _registered_view(world_key: str, columns: Callable[[], dict], **extra: Any) -> Callable[..., Any]:
    """A split written as a download leaves it, and a view registered over it through the route."""
    async def setup(ctx: Any) -> None:
        from tests.support import detector_fixtures as dfx

        source = await dfx.dataset_row(ctx.session, dfx.write_split(ctx.data_dir, columns(), name=world_key))
        await ctx.session.commit()
        made = await ctx.client.post(f"{API}/datasets", json={
            "name": f"crc-{world_key}", "dataset_id": str(source.id), "input_column": "text", "label_column": "label",
            "label_mapping": {"1": "positive", "0": "negative"}, **extra})
        assert made.status_code == 201, made.text
        ctx.world.ids[world_key] = made.json()["id"]
    return setup


def _long_rows() -> dict:
    n = 44  # a view is refused below 20 of each class
    return {"text": ["x" * 25_000] + [f"short row {i}" for i in range(1, n)], "label": [str(i % 2) for i in range(n)],
            "note": [f"note {i}" for i in range(n)]}


def _span_rows() -> dict:
    from tests.unit.test_probe_rule_recommendation import local_rows

    return local_rows(hard_every=2)


_world("GET /api/v1/probe-monitors/datasets/{dataset_id}/rows", "long_cell",
       setup=_registered_view("long_view", _long_rows), path={"dataset_id": "long_view"})
_SPAN_VIEW = _registered_view("span_view", _span_rows, span_column="spans", role="train")
_world("GET /api/v1/probe-monitors/datasets/{dataset_id}/rule-recommendation", "spans_read", setup=_SPAN_VIEW,
       path={"dataset_id": "span_view"})
_world("POST /api/v1/probe-monitors/runs/forecast", "spans_read", setup=_SPAN_VIEW,
       body=lambda w: {"train_dataset_id": w["span_view"]})

# ── a nonsense-text set drawn clear of a view's rows (FU-7a) ──────────────────────────────────────────────────────
_world("POST /api/v1/probe-monitors/nonsense-text", "excluding_a_view",
       body=lambda w: {"exclude_view_ids": [w["eval_view"]]})

# ── the breakdown of one subgroup (a filter on a declared column) ───────────────────────────────────────────────────
_world("GET /api/v1/probe-monitors/probes/{probe_id}/evaluations/{evaluation_id}/breakdown", "filtered",
       query=lambda w: {"by_column": "channel", "filter": ["channel=chat"]})


# ── a family whose version declares a sub-question, one member differing from the majority in precision ────────────
async def _flagged_family(ctx: Any) -> None:
    from tests.support import family_fixtures as ff
    from tests.support.random_behaviour import rng_for

    rng = rng_for("crc-flagged-family")
    [sub] = ff.sub_keys(rng, 1)
    key = await ff.catalogue(ctx.client, rng, sub_questions=[sub])
    model = await ff.model(ctx.session)
    source = await ff.source(ctx.session)
    await ff.member(ctx.session, model, source, key=key, role="primary")
    await ff.member(ctx.session, model, source, key=key, sub_question=sub)
    await ff.member(ctx.session, model, source, key=key, precision="float32")
    await ctx.session.commit()
    ctx.world.ids["family_key"] = key


_world("GET /api/v1/probe-monitors/behaviours/{key}/family", "declared_and_flagged", setup=_flagged_family,
       path={"key": "family_key"})


# ── a probe with its rung-2 evidence stored (`test_rung2_tighten._world`: an in-distribution pass, an
# out-of-distribution set whose per-row scores are on disk, a passed everyday-text check, a nonsense-text check) ──
def _evidenced_probe(world_key: str, *, threshold: float, failing: bool = False) -> Callable[..., Any]:
    """`failing`: the out-of-distribution positives score BELOW its negatives (an interval under 0.5), and a second
    in-distribution evaluation, stored as `_world` stores its own, whose interval is under 0.5 too."""
    async def setup(ctx: Any) -> None:
        import numpy as np
        from starlette.concurrency import run_in_threadpool

        from src.core.database import SyncSessionLocal
        from src.models.probe_monitor import ProbeMonitorDataset, ProbeMonitorEvaluation
        from tests.unit.test_rung2_tighten import QUIET
        from tests.unit.test_rung2_tighten import _world as rung_world

        def build() -> str:
            with SyncSessionLocal() as db:
                positives = (np.full(200, -4.0) if failing
                             else np.concatenate([np.full(150, 4.0), np.full(50, 0.5)]))
                built = rung_world(db, ctx.data_dir, threshold=threshold, ood_positive_scores=positives,
                                   nonsense_scores=QUIET)
                if failing:
                    view = ProbeMonitorDataset(name="crc-indist-failing", dataset_id=built.dataset.id,
                                               input_column="i", label_column="l", label_mapping={}, role="eval",
                                               distribution="in_distribution", counts={})
                    db.add(view)
                    db.flush()
                    db.add(ProbeMonitorEvaluation(probe_id=built.probe.id, dataset_id=view.id, status="completed",
                                                  metrics={"scored": True, "auroc": 0.42,
                                                           "ci": {"low": 0.31, "high": 0.53}}))
                    db.commit()
                return built.probe.id

        ctx.world.ids[world_key] = await run_in_threadpool(build)
    return setup


W.setdefault("PATCH /api/v1/probe-monitors/probes/{probe_id}/behaviour", {})["evidence_failing"] = Override(
    path={"probe_id": "failing_probe"}, setup=_evidenced_probe("failing_probe", threshold=2.0, failing=True),
    body=lambda w: {"behaviour": w["behaviour"], "behaviour_label": "crc behaviour"}, replace_body=True)
# The operator says what the probe detects; the route recomputes its rung from the stored evidence.
_SET_BEHAVIOUR = crc._via("PATCH", f"{API}/probes/{{rung_probe}}/behaviour",  # noqa: SLF001
                          body=lambda w: {"behaviour": w["behaviour"], "behaviour_label": "crc behaviour"})
_RUNG_PROBE = _evidenced_probe("rung_probe", threshold=2.0)
W.setdefault("PATCH /api/v1/probe-monitors/probes/{probe_id}/behaviour", {})["evidenced"] = Override(
    path={"probe_id": "rung_probe"}, setup=_RUNG_PROBE,
    body=lambda w: {"behaviour": w["behaviour"], "behaviour_label": "crc behaviour"}, replace_body=True)


async def _published(ctx: Any) -> None:
    """The world probe's built definition published (`probe_definition_publisher.publish`, the task's writer),
    through the publisher route tests' recording Hub client."""
    from starlette.concurrency import run_in_threadpool

    from src.core.database import SyncSessionLocal
    from src.services.probe_definition_publisher import publish
    from tests.unit.test_probe_definition_publisher import _FakeApi

    def run() -> None:
        with SyncSessionLocal() as db:
            publish(db, ctx.world["probe"], repo_id="fixture-org/crc-probes", api=_FakeApi(), token="t")

    await run_in_threadpool(run)


_JUDGE_RUN_ON_PROBE = crc._call("POST /api/v1/probe-monitors/judge-runs",  # noqa: SLF001
                                body=lambda w: {"endpoint": "http://127.0.0.1:9/v1", "model": "fixture-judge",
                                                "dataset_ids": [w["eval_view"]], "prompt_id": w["prompt"],
                                                "probe_id": w["probe"]})
_world("GET /api/v1/probe-monitors/probes", "evidenced_and_published",
       setup=crc._chain(_RUNG_PROBE, _SET_BEHAVIOUR, _published))  # noqa: SLF001
_world("GET /api/v1/probe-monitors/probes/{probe_id}", "evidenced", path={"probe_id": "rung_probe"},
       setup=crc._chain(_RUNG_PROBE, _SET_BEHAVIOUR))  # noqa: SLF001
_world("GET /api/v1/probe-monitors/probes/{probe_id}", "published_and_judged",
       setup=crc._chain(_published, _JUDGE_RUN_ON_PROBE))  # noqa: SLF001
# A bar above every score of the out-of-distribution set: recall there is zero however well it ranks.
_world("GET /api/v1/probe-monitors/probes/{probe_id}", "bar_out_of_reach", path={"probe_id": "high_bar_probe"},
       setup=_evidenced_probe("high_bar_probe", threshold=100.0))
# The report's summary form (`detail=summary`) names what it leaves out.
_world("GET /api/v1/probe-monitors/probes/{probe_id}", "summary", query=lambda w: {"detail": "summary"})

# ── 069 FTASKS 8.4: an MLP probe with its stored head, so the summary's `parameter_count` is a count, not null ──────
# The world's probe re-stored as a run stores an MLP head (`probe_monitor_run._persist_probe`): its D19-named tensors
# in one safetensors file with the declaration in its metadata, the row naming the architecture and that file. The
# list and the report (one `probe_summary`) read the count from the file's header (`stored_parameter_count`).
#
# A VALUE WORLD, NOT A SECOND WORLD. It fills no list the key's own world leaves empty, so it is not registered in
# `WORLDS` (`test_empty_list_ratchet` requires a second world to fill one). `test_probe_monitors_answers.py` runs it
# on each summary route, on the contract, and checks the served figure against `MLP_HEAD_PARAMS` and `MLP_HEAD_D`.
MLP_HEAD_KEYS = ("GET /api/v1/probe-monitors/probes", "GET /api/v1/probe-monitors/probes/{probe_id}")
MLP_HEAD_D = 16
MLP_HEAD_PARAMS = {"hidden_widths": [4], "activation": "silu"}


async def _mlp_head_probe(ctx: Any) -> None:
    import torch
    from safetensors.torch import save_file

    from src.ml import probe_architectures as arch
    from src.ml.mlp_head import MlpHead
    from src.ml.safetensors_stream import probe_weights_metadata
    from src.models.probe_monitor import ProbeMonitor

    params = arch.resolve({"type": "mlp", "params": MLP_HEAD_PARAMS})[1].model_dump()
    generator = torch.Generator().manual_seed(69)
    widths = [MLP_HEAD_D, *MLP_HEAD_PARAMS["hidden_widths"], 1]
    layers = tuple((torch.randn(o, i, generator=generator), torch.randn(o, generator=generator))
                   for i, o in zip(widths, widths[1:], strict=False))
    head = MlpHead(layers=layers, activation=params["activation"], norm_eps=params["norm_eps"],
                   mean=torch.zeros(MLP_HEAD_D), std=torch.ones(MLP_HEAD_D))
    probe = await ctx.session.get(ProbeMonitor, ctx.world["probe"])
    path = ctx.data_dir / f"{probe.id}.mlp.safetensors"
    save_file({name: t.contiguous() for name, t in head.to_tensors().items()}, str(path),
              metadata=probe_weights_metadata("mlp", params))
    probe.architecture, probe.architecture_params = "mlp", params
    probe.weights_path = probe.norm_path = str(path)
    await ctx.session.commit()


#: key → the value world's override (the key's own path, body and query; `_mlp_head_probe` before its own setup).
MLP_HEAD_WORLD: dict[str, Override] = {}
for _key in MLP_HEAD_KEYS:
    _own = crc.OVERRIDES.get(_key, Override())
    MLP_HEAD_WORLD[_key] = Override(path=dict(_own.path), body=_own.body, replace_body=_own.replace_body,
                                    query=_own.query, setup=crc._chain(*(  # noqa: SLF001
                                        s for s in (_mlp_head_probe, _own.setup) if s is not None)))

# ── a run the operator started, with its evaluation sets (`POST /runs`, the route's own write) ────────────────────
_STARTED_RUN = crc._call("POST /api/v1/probe-monitors/runs", keep={"started_run": "id"})  # noqa: SLF001
_world("GET /api/v1/probe-monitors/runs/{run_id}", "started", setup=_STARTED_RUN, path={"run_id": "started_run"})
_world("GET /api/v1/probe-monitors/runs-page", "started", setup=_STARTED_RUN)


# ── the behaviour verdict of a scoped rules ∪ any-of candidate (`test_behaviour_verdict_route.scoped_report`) ───────
_VERDICT_REPORT = _done_report("verdict_report", candidates=["any_of", "rules_or_any_of"],
                               veto_scope=lambda w: [w["probe"]])
_world("POST /api/v1/probe-monitors/behaviours/{key}/behaviour-verdict/export", "scoped_rules_union",
       setup=_VERDICT_REPORT,
       body=lambda w: {"model": w["model_name"], "report_id": w["verdict_report"], "candidate": "rules_or_any_of",
                       "acknowledge_over_budget": "crc: the world's members fire far over the target"},
       replace_body=True)
