"""The permanent UI/MCP parity guard for miWorkbench's write routes (ENH-014 PW0, miWorkbench's share; BRD BR-1 to BR-3,
BR-6; PW0 FPRD FR-1, FR-2, FR-4 to FR-9, FR-11 to FR-18, FR-20, FR-24; built in train PW3c, 2026-11-30).

Operator rule UI-MCP-PARITY (2026-11-29): every operator capability exists in BOTH the UI and the MCP server. For each
write route the live app serves, the guard requires a mounted UI call (the generated index
`frontend/parity/ui-call-index.json`) and a tool on the DEPLOYED server (W-7's `deployed_tools()`, D11a), or a
code-backed exemption (`tests/support/parity/exemptions.py`), or a baseline row (`tests/support/parity/baseline.json`),
which only shrinks. The inputs, the rule and the backings are in `tests/support/parity/`.

Regenerating, after a merge or a closed gap (the record `0xcc/reviews/train_pw3c_2026-11-30.md` has the order):

    cd frontend && node scripts/parity/ui-call-index.mjs
    cd backend  && python -m tests.support.parity.regenerate --write          # baseline.json
                   python -m tests.support.parity.regenerate --seal           # PW0 landing ONLY: origin + pins

Controls: the record's table (index call site removed, tool registration removed, dummy route, reason-only
exemption, refusal line removed, baseline row left behind, origin re-sealed without the pin, and more).
"""
from __future__ import annotations

import hashlib
import json
import subprocess

import pytest

from tests.support.parity import backings, guard as g
from tests.support.parity.exemptions import EXEMPTIONS

#: The sealed origin (PW0 FPRD Q-C1 (a)): `baseline_origin.json`'s sha256 and row count. Re-sealing is one visible
#: diff of the file AND these two lines (`python -m tests.support.parity.regenerate --seal`). Sealed at the PW3c head;
#: the integrator re-sealed ONCE at the merged head of PW1r, PW3a, PW3b and PW3c, when PW0 landed (20 rows, PW3b's ten
#: deprecated routes); the ENH-015 train removed those routes and sealed it EMPTY, which it stays (BR-3).
ORIGIN_SHA256 = "36d5eab9e3b7f0f66a1fe4ff1ce4aee8df6281f8f5c4f7162f24972dc55fa626"
ORIGIN_ROWS = 0


@pytest.fixture(scope="module")
def served() -> set[g.Route]:
    return g.served_routes()


@pytest.fixture(scope="module")
def writes(served) -> set[g.Route]:
    return g.write_routes(served)


@pytest.fixture(scope="module")
def index() -> dict:
    return g.load_index()


@pytest.fixture(scope="module")
def ui(index) -> dict:
    return g.ui_routes(index)


@pytest.fixture(scope="module")
def mcp() -> dict:
    mp = pytest.MonkeyPatch()
    try:
        return g.mcp_routes(mp)
    finally:
        mp.undo()


@pytest.fixture(scope="module")
def baseline() -> list[g.BaselineRow]:
    return g.load_baseline()


# ── FR-20: the guard can see ─────────────────────────────────────────────────────────────────────────────────────

class TestTheGuardCanSee:
    """A blind probe agrees with everything: each input must show known-true values before any comparison."""

    def test_the_route_table_holds_a_named_write_route(self, writes):
        assert len(writes) > 200, len(writes)
        assert ("POST", "/api/v1/circuits") in writes and ("DELETE", "/api/v1/steering/experiments/{}") in writes

    def test_the_index_holds_named_call_sites(self, index, ui):
        assert index["counts"]["entries"] > 300, index["counts"]
        assert any(s.startswith("src/api/circuits.ts:") for s in ui[("POST", "/api/v1/circuits")])
        assert any(s.startswith("src/api/jlens.ts:") for s in ui[("POST", "/api/v1/jlens/gate")])
        # A call through axios in a store, and through the store's selector in a component:
        assert ("PATCH", "/api/v1/features/{}") in ui

    def test_the_registry_holds_a_named_tool_on_its_route(self, mcp):
        assert len(mcp) > 150, len(mcp)
        assert "start_probe_training_run" in mcp[("POST", "/api/v1/probe-monitors/runs")]
        assert "create_circuit" in mcp[("POST", "/api/v1/circuits")]


# ── FR-1, FR-6, FR-8: the inputs agree with the app ──────────────────────────────────────────────────────────────

def test_the_served_routes_are_the_answers_contracts(served):
    """FR-1: the live route table equals the committed answers contract, both directions."""
    contract = g.answers_contract_routes()
    assert served - contract == set(), sorted(served - contract)
    assert contract - served == set(), sorted(contract - served)


def test_the_index_has_no_unresolved_call(index):
    """FR-6 / Q-A3 (a): every network primitive is a resolved call, a declared wrapper's body, or external."""
    assert index["unresolved"] == [], "\n".join(f"{u['site']}: {u['reason']}" for u in index["unresolved"])


def test_every_ui_call_reaches_a_served_route(index, served):
    """FR-8 / Q-A4 (a): a mounted call to a route the app does not serve (wrong method, doubled prefix) is a red.
    It found two at this head: the Storage tab's checkpoint sweep sent `/api/v1/api/v1/...` and TrainingCard's
    "Save Now" posted to a route that was never served (both fixed in this train)."""
    bad = sorted({(e["method"], e["path"], e["site"]) for e in index["entries"] if (e["method"], e["path"]) not in served})
    assert not bad, "UI calls to routes the app does not serve:\n  " + "\n  ".join(f"{m} {p} at {s}" for m, p, s in bad)


def test_external_calls_are_only_the_hub(index):
    assert {e["url"].split("/")[2] for e in index["external"]} <= {"huggingface.co", "datasets-server.huggingface.co"}


def test_the_index_is_the_generators(index):
    """The backend reads a committed file; the frontend test `src/test/uiCallIndex.test.ts` proves it current
    (FR-7). Here: the file is the generator's own kind and names its entry module and wrapper."""
    assert index["entry"] == "src/main.tsx" and index["wrappers"] == ["src/api/client.ts#fetchAPI"]


# ── FR-9: the two-side rule ──────────────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def findings(writes, ui, mcp, baseline):
    return g.evaluate(writes, ui, mcp, EXEMPTIONS, baseline)


class TestEveryWriteRouteHasBothSides:
    def test_no_gap(self, findings):
        assert not findings.gaps, findings.message("gaps")

    def test_no_contradiction(self, findings):
        assert not findings.contradictions, findings.message("contradictions")

    def test_no_stale_record(self, findings):
        assert not findings.stale, findings.message("stale")


# ── FR-11: the records ───────────────────────────────────────────────────────────────────────────────────────────

def test_every_exemption_record_is_complete():
    problems = [p for e in EXEMPTIONS for p in g.validate_exemption(e)]
    assert not problems, problems


def test_one_record_per_route_and_side():
    keys = [(e.route, e.side) for e in EXEMPTIONS]
    assert len(keys) == len(set(keys)), sorted(k for k in keys if keys.count(k) > 1)


@pytest.mark.parametrize("bad, why", [
    (dict(kind="BECAUSE"), "kind"),
    (dict(backing={}), "backing"),
    (dict(source=""), "source"),
    (dict(reason=""), "reason"),
    (dict(kind="OPERATOR_ONLY", backing={"reason": "the operator's"}), "backing"),
])
def test_a_record_that_is_only_a_reason_is_refused(bad, why):
    """BR-1's fourth control as a fixture: a reason never stands in for a backing."""
    base = dict(method="POST", path="/api/v1/x", side="mcp", kind="OPERATOR_ONLY",
                backing={"refusal_code": "x_only"}, reason="r", source="sweep miWorkbench A 1")
    base.update(bad)
    problems = g.validate_exemption(g.Exemption(**base))
    assert any(why in p for p in problems), problems


# ── FR-12 to FR-15: the backings bite ────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("e", [e for e in EXEMPTIONS if e.kind == "OPERATOR_ONLY"], ids=lambda e: f"{e.method} {e.path}")
def test_operator_only_is_driven(e):
    assert backings.check_operator_only(e) == []


@pytest.mark.parametrize("e", [e for e in EXEMPTIONS if e.kind == "INTERNAL"],
                         ids=lambda e: f"{e.method} {e.path} {e.side}")
def test_internal_names_its_caller(e):
    problems, skip = backings.check_internal(e)
    if skip:
        if g.require_cross_repo():
            pytest.fail(f"MIWORKBENCH_REQUIRE_CROSS_REPO_CHECKS=1 and the INTERNAL caller cannot be read: {skip}")
        pytest.skip(f"UNVERIFIED, not verified-clean: {skip}")
    assert problems == []


@pytest.mark.parametrize("e", [e for e in EXEMPTIONS if e.kind == "COVERED"], ids=lambda e: f"{e.method} {e.path}")
def test_covered_reaches_the_twins_service(e, monkeypatch):
    assert backings.check_covered(e, monkeypatch) == []


@pytest.mark.parametrize("e", [e for e in EXEMPTIONS if e.kind == "DECISION"],
                         ids=lambda e: f"{e.method} {e.path} {e.side}")
def test_decision_resolves_in_the_padr(e):
    path = backings.padr_path()
    if path is None:
        if g.require_cross_repo():
            pytest.fail("MIWORKBENCH_REQUIRE_CROSS_REPO_CHECKS=1 and 0xcc/adrs/000_PADR|*.md is absent")
        pytest.skip("UNVERIFIED, not verified-clean: 0xcc/ is stripped on the public mirror (DECISION backings)")
    assert backings.check_decision(e, path.read_text(encoding="utf-8")) == []


def test_a_decision_must_name_the_route():
    """FR-15's control as a fixture: a row that does not name the route, or has no date, is refused."""
    table = ("## Parity decisions\n\n| Id | Date (ET) | Routes | Decision |\n|---|---|---|---|\n"
             "| PD-9 | 2026-11-30 | `POST /api/v1/other` | x |\n| PD-8 | soon | `POST /api/v1/x` | x |\n")
    e9 = g.Exemption("POST", "/api/v1/x", "ui", "DECISION", {"decision": "PD-9"}, "r", "PW0-R1")
    e8 = g.Exemption("POST", "/api/v1/x", "ui", "DECISION", {"decision": "PD-8"}, "r", "PW0-R1")
    e7 = g.Exemption("POST", "/api/v1/x", "ui", "DECISION", {"decision": "PD-7"}, "r", "PW0-R1")
    assert any("does not name" in p for p in backings.check_decision(e9, table))
    assert any("no date" in p for p in backings.check_decision(e8, table))
    assert any("not in the PADR" in p for p in backings.check_decision(e7, table))


def test_an_internal_caller_that_does_not_call_the_route_is_refused():
    e = g.Exemption("POST", "/api/v1/system/legacy-names", "ui", "INTERNAL",
                    {"caller": "backend/src/mcp_server/legacy_names_push.py:as_dict"}, "r", "sweep miWorkbench B 118")
    problems, skip = backings.check_internal(e)
    assert skip is None and problems and "holds no .post" in problems[0]


# ── FR-16 to FR-18: the baseline only shrinks ────────────────────────────────────────────────────────────────────

def test_every_baseline_row_is_valid(baseline):
    problems = [p for r in baseline for p in g.validate_row(r)]
    assert not problems, problems
    keys = [r.key() for r in baseline]
    assert len(keys) == len(set(keys)), "a baseline row is listed twice"


def test_the_baseline_file_is_in_its_one_form(baseline):
    assert g.BASELINE_PATH.read_text(encoding="utf-8") == g.baseline_text(baseline), \
        "baseline.json is not in its sorted form: python -m tests.support.parity.regenerate --write"


def _origin() -> list[g.BaselineRow]:
    return g.load_baseline(g.ORIGIN_PATH)


def test_the_origin_is_sealed():
    """Q-C1 (a): a row added to the origin without re-pinning its digest and count is a red."""
    text = g.ORIGIN_PATH.read_text(encoding="utf-8")
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == ORIGIN_SHA256
    assert len(json.loads(text)["rows"]) == ORIGIN_ROWS


def test_the_baseline_is_a_subset_of_the_origin(baseline):
    """A new gap cannot be parked in the baseline: every row must be in the sealed origin."""
    origin = {r.key() for r in _origin()}
    extra = sorted(r.key() for r in baseline if r.key() not in origin)
    assert not extra, f"baseline rows not in the sealed origin (a new route cannot be baselined): {extra}"


def test_the_baseline_did_not_grow_against_the_merge_base(baseline):
    """Q-C1 (a), the third check: in private CI with history, no row is added against the merge base with main. The
    public mirror is one orphan commit, so this skips there; under the require switch a missing history is a red."""
    rel = g.BASELINE_PATH.relative_to(g.REPO_ROOT).as_posix()
    try:
        base = subprocess.run(["git", "-C", str(g.REPO_ROOT), "merge-base", "HEAD", "origin/main"],
                              capture_output=True, text=True, check=True).stdout.strip()
        old = subprocess.run(["git", "-C", str(g.REPO_ROOT), "show", f"{base}:{rel}"],
                             capture_output=True, text=True)
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        if g.require_cross_repo():
            pytest.fail(f"no git history to compare the baseline with ({exc})")
        pytest.skip(f"UNVERIFIED, not verified-clean: no merge base with origin/main ({exc})")
    if old.returncode != 0:
        pytest.skip("the baseline is new on this branch (it is not on the merge base yet): the origin seal applies")
    before = {(r["method"], r["path"], r.get("field"), r["side"]) for r in json.loads(old.stdout)["rows"]}
    grew = sorted(r.key() for r in baseline if (r.method, r.path, r.field, r.side) not in before)
    assert not grew, f"baseline rows added since the merge base: {grew}"


def test_the_baseline_is_empty(baseline):
    """BR-3 / FR-18: ENH-014 closes when the baseline is empty. It emptied in the ENH-015 train (PW3b's ten deprecated
    routes removed, PW3 Q-E3 (a)); the strict xfail that waited for this day is gone, so a row coming back is a red."""
    assert baseline == []


# ── FR-24 and FR-9's kinds, on fixtures ──────────────────────────────────────────────────────────────────────────

class TestTheRuleOnFixtures:
    ROUTE = ("POST", "/api/v1/__parity_dummy")

    def test_a_route_with_neither_side_is_two_gaps_naming_the_fixes(self):
        f = g.evaluate({self.ROUTE}, {}, {}, [], [])
        assert len(f.gaps) == 2 and all("__parity_dummy" in x for x in f.gaps)
        msg = f.message("gaps")
        assert "side ui" in msg and "side mcp" in msg and "exemptions.py" in msg and "regenerate" in msg

    def test_a_row_for_a_present_side_is_a_contradiction(self):
        row = g.BaselineRow("POST", "/api/v1/__parity_dummy", "ui", "PW3c", "sweep miWorkbench A 1")
        f = g.evaluate({self.ROUTE}, {self.ROUTE: ["src/x.ts:1"]}, {self.ROUTE: {"t"}}, [], [row])
        assert f.contradictions and "src/x.ts:1" in f.contradictions[0] and not f.gaps

    def test_a_row_for_an_unserved_route_is_stale(self):
        row = g.BaselineRow("POST", "/api/v1/__gone", "ui", "PW3c", "sweep miWorkbench A 1")
        f = g.evaluate(set(), {}, {}, [], [row])
        assert f.stale and "__gone" in f.stale[0]

    def test_an_unmounted_call_is_not_a_ui_side(self):
        index = {"entries": [], "unmounted": [{"method": "POST", "path": "/api/v1/__parity_dummy", "site": "x:1"}]}
        assert g.ui_routes(index) == {}


def test_no_input_is_miassists():
    """FR-5 / D15b: miAssist never counts. No input path of the guard is under a miAssist checkout."""
    inputs = [g.INDEX_PATH, g.ANSWERS_PATH, g.BASELINE_PATH, g.ORIGIN_PATH]
    assert not [p for p in inputs if "miassist" in str(p).lower()]
    assert all("miassist" not in (e.backing.get("repo") or "").lower() for e in EXEMPTIONS)
