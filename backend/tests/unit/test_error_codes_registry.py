"""`src/core/error_codes.py` holds every error code miWorkbench sends, and nothing else (train W-4, WB-ERROR-CODES-DOC).

Three views, each against the registry:

1. **Static** (`tests/support/error_code_sites.py`): an AST scan of every site in `src/` that sets a code, resolved
   through constants, exception attributes and the helpers that carry a code from their caller. Set equality both
   ways (memory `derive-from-the-registry-not-the-source`): a code sent that is not registered fails, and a registered
   code nothing sends fails unless it is `reserved`. The scan must find its sites (a scan that sees nothing fails) and
   must resolve every one (an unresolved site fails), and its exemption tables must have no stale entry.
2. **Live tables**: the WSP import's and scorer's refusal tables, read at run time, agree with the registry.
3. **Runtime** (`tests/support/error_code_check.py`, called by the answer middleware): every error answer a `src.`
   route gives during the session carries a registered code at a registered status. Its wiring is proved here through
   the real app and a real route.

Controls: `0xcc/reviews/train_w4_2026-11-29.md`.
"""
from __future__ import annotations

import textwrap

import pytest
from httpx import ASGITransport, AsyncClient

from src.core import error_codes
from tests.support import answer_middleware, error_code_check, error_code_sites


@pytest.fixture(scope="module")
def scanned() -> error_code_sites.Scan:
    return error_code_sites.scan()


# ── 1. static ──────────────────────────────────────────────────────────────────────────────────────


def test_the_scan_found_the_sites(scanned):
    """Fail closed: a scan that looked in the wrong place finds nothing, and nothing would then be checked."""
    assert scanned.origins >= error_code_sites.MIN_ORIGINS, scanned.origins
    assert len(scanned.codes) >= 200, len(scanned.codes)
    assert len(scanned.carriers) >= 10, sorted(scanned.carriers)


def test_every_site_resolves(scanned):
    """A site whose code the scan cannot follow (a subscript, a computed name, a carrier called by an alias) fails
    here, unless `UNRESOLVED_SITES` names it with the reason it is not one of miWorkbench's codes."""
    assert scanned.unresolved == [], "\n".join(scanned.unresolved)


def test_every_code_sent_is_registered(scanned):
    missing = {code: [str(s) for s in sites[:3]] for code, sites in scanned.codes.items()
               if code not in error_codes.CODES}
    assert not missing, f"codes sent that src/core/error_codes.py does not list: {missing}"


def test_every_registered_code_is_sent_or_reserved(scanned):
    unsent = sorted(code for code, entry in error_codes.CODES.items()
                    if code not in scanned.codes and not entry.reserved)
    assert not unsent, f"registered codes nothing sends (remove them, or mark them reserved with a reason): {unsent}"


def test_no_reserved_code_is_sent(scanned):
    sent = {code: [str(s) for s in scanned.codes[code][:3]] for code, entry in error_codes.CODES.items()
            if entry.reserved and code in scanned.codes}
    assert not sent, f"codes marked reserved that a site sends (unreserve them): {sent}"


def test_every_literal_status_beside_a_code_is_registered(scanned):
    wrong = {code: sorted(statuses - set(error_codes.CODES[code].statuses))
             for code, statuses in scanned.statuses.items()
             if code in error_codes.CODES and statuses - set(error_codes.CODES[code].statuses)}
    assert not wrong, f"statuses sent with a code that its entry does not list: {wrong}"


def test_the_exemption_tables_have_no_stale_entry(scanned):
    stale = sorted(set(error_code_sites.NOT_ERROR_ANSWERS) - scanned.used_not_error)
    assert not stale, f"NOT_ERROR_ANSWERS entries that exempt nothing: {stale}"
    stale_unresolved = sorted(set(error_code_sites.UNRESOLVED_SITES) - scanned.used_unresolved)
    assert not stale_unresolved, f"UNRESOLVED_SITES entries that match no site: {stale_unresolved}"


def test_the_five_codes_miassist_keys_are_found_where_they_are_sent(scanned):
    """The W-3 finding's five producer sites (miAssist's `app_errors.yaml`), pinned by place: each is found by the scan
    at its file, so a scan that lost a file or a carrier goes red here as well as in the set comparison."""
    where = {
        "unknown_body_field": "core/approval_gate.py",
        "unknown_query_field": "core/approval_gate.py",
        "approval_not_applicable": "core/approval_gate.py",
        "key_not_for_this_host": "services/provider_keys.py",  # a module constant, resolved by import
        "model_files_not_on_disk": "services/analysis_service.py",
    }
    for code, path in where.items():
        assert any(site.relpath == path for site in scanned.codes.get(code, ())), (code, scanned.codes.get(code))


def test_codes_reached_only_through_a_carrier_are_found(scanned):
    """Codes no `{"code": <literal>}` names: an exception class's argument (`BehaviourRefused`), a subclass's
    (`BlendRefused` of `DetectorRefused`), a class-level constant (`engine.Misaligned.code`), a module constant
    (`layer_meaning.CODE`), a closure's parameter (`wsp.refuse_agent_callers`) and a relay through another class's
    attribute (`RuleSetRefused` -> `DetectorRefused(422, exc.code)`)."""
    for code in ("behaviour_exists", "no_suggested_blend", "members_misaligned", "layer_meaning_changed",
                 "operator_or_service_only", "not_nfc"):
        assert code in scanned.codes, code
    assert 422 in scanned.statuses["not_nfc"]  # the relaying site's status reaches the relayed codes
    assert scanned.statuses["ambiguous_model"] == {409} and scanned.statuses["no_probe"] == {404}  # paired branches


# ── the scanner on planted sources: it fails closed ────────────────────────────────────────────────


def _plant(tmp_path, source: str) -> error_code_sites.Scan:
    root = tmp_path / "src"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "__init__.py").write_text("")
    (root / "pkg" / "mod.py").write_text(textwrap.dedent(source))
    return error_code_sites.scan(root)


def test_a_planted_literal_and_its_status_are_found(tmp_path):
    found = _plant(tmp_path, """
        from fastapi import HTTPException
        def route():
            raise HTTPException(409, {"code": "planted_code", "message": "m"})
    """)
    assert set(found.codes) == {"planted_code"} and found.statuses["planted_code"] == {409}


def test_a_planted_carrier_class_is_followed_to_its_raise_site(tmp_path):
    found = _plant(tmp_path, """
        class Refused(Exception):
            def __init__(self, status, code, message):
                self.status, self.code, self.message = status, code, message
            def detail(self):
                return {"code": self.code, "message": self.message}
        def route():
            raise Refused(404, "planted_missing", "m")
    """)
    assert set(found.codes) == {"planted_missing"} and found.statuses["planted_missing"] == {404}
    assert found.unresolved == []


def test_a_planted_imported_constant_is_read_from_its_module(tmp_path):
    """`from module import CONSTANT` is resolved by loading the module and reading the attribute (W-4 control M5: with
    that path cut, the code vanished silently while every real site still resolved)."""
    found = _plant(tmp_path, """
        from src.services.provider_keys import KEY_NOT_FOR_THIS_HOST
        from src.services import layer_meaning
        def route():
            return {"code": KEY_NOT_FOR_THIS_HOST}
        def other():
            return {"code": layer_meaning.CODE}
    """)
    assert set(found.codes) == {"key_not_for_this_host", "layer_meaning_changed"} and found.unresolved == [], (
        found.codes, found.unresolved)


@pytest.mark.parametrize("value", ["table['k']", "f'{x}'", "make_code()"])
def test_a_planted_code_it_cannot_follow_is_unresolved(tmp_path, value):
    found = _plant(tmp_path, f"""
        def route(x=1):
            return {{"code": {value}}}
    """)
    assert found.unresolved and not found.codes, (found.unresolved, found.codes)


def test_a_planted_carrier_called_with_a_computed_code_is_unresolved(tmp_path):
    found = _plant(tmp_path, """
        def refuse(code):
            return {"code": code}
        def route(table):
            return refuse(table["k"])
    """)
    assert found.unresolved and not found.codes, found.unresolved


def test_a_planted_carrier_passed_as_a_value_is_unresolved(tmp_path):
    """A carrier bound to another name can be called by that name, which no scan sees: refused."""
    found = _plant(tmp_path, """
        class Refused(Exception):
            def __init__(self, code):
                self.code = code
            def detail(self):
                return {"code": self.code}
        alias = Refused
        def route():
            raise alias("never_seen")
    """)
    assert any("used as a value" in u for u in found.unresolved), found.unresolved


# ── 2. the live refusal tables ─────────────────────────────────────────────────────────────────────


def _assert_table(table: dict[str, int], name: str) -> None:
    wrong = {code: status for code, status in table.items()
             if code not in error_codes.CODES or status not in error_codes.CODES[code].statuses}
    assert not wrong, f"{name} codes the registry lacks, or lists at another status: {wrong}"


def test_the_wsp_import_refusal_table_is_registered():
    from src.services import wsp_import

    assert wsp_import.REFUSALS
    _assert_table(dict(wsp_import.REFUSALS), "wsp_import.REFUSALS")


def test_the_scoring_contracts_refusal_table_is_registered():
    from src.schemas.wsp_scoring import REFUSALS

    assert REFUSALS
    _assert_table({code: status for code, (status, _why) in REFUSALS.items()}, "wsp_scoring.REFUSALS")


# ── the registry itself ────────────────────────────────────────────────────────────────────────────


def test_every_entry_is_complete():
    bad = []
    for code, entry in error_codes.CODES.items():
        if not code.strip() or code != code.strip():
            bad.append((code, "code"))
        if not entry.statuses or any(not 400 <= s <= 599 for s in entry.statuses):
            bad.append((code, entry.statuses))
        if not (entry.meaning or "").strip():
            bad.append((code, "meaning"))
        if not entry.families or set(entry.families) - set(error_codes.FAMILIES):
            bad.append((code, entry.families))
        if entry.reserved is not None and not entry.reserved.strip():
            bad.append((code, "reserved"))
    assert not bad, bad


def test_every_family_is_used_and_described():
    used = {f for e in error_codes.CODES.values() for f in e.families} | {
        f for r in error_codes.RELAYED.values() for f in r.families}
    assert used == set(error_codes.FAMILIES), (used ^ set(error_codes.FAMILIES))
    assert all(text.strip() for text in error_codes.FAMILIES.values())


def test_require_names_a_registered_code_and_refuses_another():
    assert error_codes.require("approval_required") == "approval_required"
    with pytest.raises(error_codes.UnregisteredErrorCode):
        error_codes.require("no_such_code_anywhere")


def test_invalid_body_is_not_a_miworkbench_code():
    """miAssist's `miworkbench.invalid_body` is miAssist's own name for FastAPI's 422 (no code): never registered."""
    assert "invalid_body" not in error_codes.CODES


# ── 3. the runtime check, through the real app and a real route ────────────────────────────────────


async def _post_unknown_reporter():
    from src.main import app

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        return await client.post("/api/v1/system/legacy-names",
                                 json={"reporter": "evil", "uses": [], "also_set": [], "conflicts": []})


def _drain() -> list:
    found = [f for f in answer_middleware.FAILURES if isinstance(f, error_code_check.ErrorCodeError)]
    answer_middleware.FAILURES[:] = [f for f in answer_middleware.FAILURES
                                     if not isinstance(f, error_code_check.ErrorCodeError)]
    return found


async def test_a_registered_code_passes_and_is_counted():
    before = error_code_check.OBSERVED.get("unknown_reporter", {}).get("422", 0)
    answer = await _post_unknown_reporter()
    assert answer.status_code == 422 and answer.json()["detail"] == {"code": "unknown_reporter"}
    assert _drain() == []
    assert error_code_check.OBSERVED["unknown_reporter"]["422"] == before + 1


async def test_an_unregistered_code_from_a_route_fails_its_test(monkeypatch):
    """The route sends a code the registry does not hold: the middleware records ONE failure naming the code and the
    route (charged to the test by the autouse fixture; drained here so this test can read it)."""
    monkeypatch.delitem(error_codes.CODES, "unknown_reporter")
    answer = await _post_unknown_reporter()
    assert answer.status_code == 422
    found = _drain()
    assert len(found) == 1, found
    assert found[0].code == "unknown_reporter" and found[0].status == 422
    assert found[0].key == "POST /api/v1/system/legacy-names" and "not registered" in found[0].message


async def test_an_unregistered_status_fails(monkeypatch):
    monkeypatch.setitem(error_codes.CODES, "unknown_reporter",
                        error_codes.ErrorCode((409,), ("system",), "planted"))
    await _post_unknown_reporter()
    found = _drain()
    assert len(found) == 1 and "status" in found[0].message, found


async def test_a_reserved_code_that_is_sent_fails(monkeypatch):
    monkeypatch.setitem(error_codes.CODES, "unknown_reporter",
                        error_codes.ErrorCode((422,), ("system",), "planted", reserved="planted"))
    await _post_unknown_reporter()
    found = _drain()
    assert len(found) == 1 and "reserved" in found[0].message, found


def test_the_check_reads_only_an_object_detail_with_a_code():
    assert error_code_check.check("K", 422, "application/json", b'{"detail": [{"loc": ["body"]}]}') == []
    assert error_code_check.check("K", 404, "application/json", b'{"detail": "Not Found"}') == []
    assert error_code_check.check("K", 500, "text/plain", b"boom") == []
    bad = error_code_check.check("K", 409, "application/json", b'{"detail": {"code": "no_such_code_anywhere"}}')
    assert len(bad) == 1
    error_code_check.OBSERVED.pop("no_such_code_anywhere", None)


def test_a_relayed_code_passes_by_its_marker():
    before = error_code_check.RELAYED.get("miforge", 0)
    body = b'{"detail": {"code": "miforges_own_code", "message": "m", "decide_in": "miforge"}}'
    assert error_code_check.check("K", 409, "application/json", body) == []
    assert error_code_check.RELAYED["miforge"] == before + 1
    assert "miforges_own_code" not in error_code_check.OBSERVED
