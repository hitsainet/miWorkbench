"""Regenerate miWorkbench's parity baseline (ENH-014 PW0 FPRD FR-16, FR-17, Q-C1 (a), Q-C2 (a)).

Run from `backend/` with the test environment (the guard builds the live app and the deployed registry):

    python -m tests.support.parity.regenerate            # print the computed gaps, change nothing
    python -m tests.support.parity.regenerate --write    # rewrite baseline.json from the computed gaps
    python -m tests.support.parity.regenerate --seal     # also re-seal baseline_origin.json and the pinned digest

Regenerate the UI call index first (`cd frontend && node scripts/parity/ui-call-index.mjs`).

Each computed gap (a write-route side with no UI caller or no deployed tool, and no exemption) becomes one row whose
`source` is the parity sweep row for that route and whose `wave` is the PW3 sub-wave (FPRD §3.1) or the PW1r relay
wave that closes it. A gap the sweep does not list needs a PW0 ruling in RULINGS (recorded in the train record); the
command refuses until it has one, so nothing is baselined silently (Q-C2 (a)).

`--seal` is for the PW0 landing only: the integrator runs it ONCE at the merged head of PW1r, PW3a, PW3b and PW3c.
After that the origin is fixed and the baseline may only shrink (`test_ui_mcp_parity.py`).
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

from tests.support.parity import guard as g

SWEEP_ROWS = g.HERE / "sweep_rows.json"
TEST_FILE = g.REPO_ROOT / "backend" / "tests" / "unit" / "test_ui_mcp_parity.py"


def _rows(spec: str) -> set[int]:
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        elif part:
            out.add(int(part))
    return out


#: PW3 FPRD §3.1 (Q-F1 (a)), by sweep slice and row; "Also" lines included (D3 A 27, D4 A 45, D11 A 65, D13's
#: COVERED rows). B 115's MCP half went with W-7 (D11); its UI half is PW3c.
WAVE_ROWS: dict[str, dict[str, set[int]]] = {
    "PW3a": {"A": _rows("3,5,10,56,65,66,67,70,71,77,102,114,115"),
             "B": _rows("3,5-15,17,74,76,84,86-93,108,116,120,122-124,131-138,140,141,143-145")},
    "PW3b": {"A": _rows("9,27,35-41,45,47-50,52-55,59-64,69,75,78,79,103-110"),
             "B": _rows("77-83,85,94,96-98,102,110,114,117,121,125-130")},
    "PW3c": {"A": _rows("17,18,20,21,24-26,29,32,72,74,84-86,88-91,93,95,98,99,113"),
             "B": _rows("19,21,28-30,32,39,56,60,65,70,75,106,115")},
}

#: Gaps the guard sees that the sweep did not list as a gap: each one a PW0 ruling, recorded with its reason in
#: `0xcc/reviews/train_pw3c_2026-11-30.md` §Reconciliation. `(METHOD, path, side) → (ruling, wave)`.
RULINGS: dict[tuple[str, str, str], tuple[str, str]] = {}


def sweep_rows() -> list[dict]:
    return json.loads(SWEEP_ROWS.read_text(encoding="utf-8"))


def wave_of(slice_: str, row: int) -> str | None:
    for wave, slices in WAVE_ROWS.items():
        if row in slices.get(slice_, set()):
            return wave
    return None


def computed_gaps(monkeypatch) -> tuple[list[g.BaselineRow], list[str]]:
    """`(rows, refusals)`: one row per gap side; a refusal for each gap with no sweep row or ruling."""
    from tests.support.parity.exemptions import EXEMPTIONS

    writes = g.write_routes(g.served_routes())
    ui = g.ui_routes(g.load_index())
    mcp = g.mcp_routes(monkeypatch)
    exempt = {(e.route, e.side) for e in EXEMPTIONS}
    sweep = sweep_rows()
    rows: list[g.BaselineRow] = []
    refusals: list[str] = []
    for route in sorted(writes, key=lambda r: (r[1], r[0])):
        for side in g.SIDES:
            present = route in (ui if side == "ui" else mcp)
            if present or (route, side) in exempt:
                continue
            ruling = RULINGS.get((route[0], route[1], side))
            if ruling:
                rows.append(g.BaselineRow(route[0], route[1], side, ruling[1], ruling[0]))
                continue
            hits = [s for s in sweep if s["method"] == route[0] and s["path"] == route[1]
                    and s["class"] not in ("OK", "INTERNAL", "OPERATOR-ONLY")]
            hits.sort(key=lambda s: (s["field"] is not None, s["slice"], s["row"]))
            placed = [(s, wave_of(s["slice"], s["row"])) for s in hits]
            placed = [(s, w) for s, w in placed if w]
            if not placed:
                refusals.append(f"{route[0]} {route[1]} side {side}: no sweep gap row with a wave, and no PW0 ruling")
                continue
            s, w = placed[0]
            rows.append(g.BaselineRow(route[0], route[1], side, w, f"sweep miWorkbench {s['slice']} {s['row']}"))
    return rows, refusals


def seal(text: str) -> tuple[str, int]:
    return hashlib.sha256(text.encode("utf-8")).hexdigest(), len(json.loads(text)["rows"])


def write_pins(digest: str, count: int, test_file: Path = TEST_FILE) -> None:
    src = test_file.read_text(encoding="utf-8")
    src, n1 = re.subn(r'^ORIGIN_SHA256 = "[0-9a-f]*"$', f'ORIGIN_SHA256 = "{digest}"', src, flags=re.M)
    src, n2 = re.subn(r"^ORIGIN_ROWS = \d+$", f"ORIGIN_ROWS = {count}", src, flags=re.M)
    if (n1, n2) != (1, 1):
        raise SystemExit(f"{test_file}: expected one ORIGIN_SHA256 and one ORIGIN_ROWS line")
    test_file.write_text(src, encoding="utf-8")


def main(argv: list[str]) -> int:
    import pytest

    mp = pytest.MonkeyPatch()
    try:
        rows, refusals = computed_gaps(mp)
    finally:
        mp.undo()
    for r in rows:
        print(f"{r.wave:5} {r.side:3} {r.method:6} {r.path}  ({r.source})")
    print(f"{len(rows)} gap sides")
    if refusals:
        print("REFUSED: add a PW0 ruling to RULINGS for each of these, or fix the guard:\n  " + "\n  ".join(refusals))
        return 1
    if "--write" in argv or "--seal" in argv:
        text = g.baseline_text(rows)
        g.BASELINE_PATH.write_text(text, encoding="utf-8")
        print(f"wrote {g.BASELINE_PATH}")
        if "--seal" in argv:
            g.ORIGIN_PATH.write_text(text, encoding="utf-8")
            digest, count = seal(text)
            write_pins(digest, count)
            print(f"sealed {g.ORIGIN_PATH}: {count} rows, sha256 {digest}; pins written to {TEST_FILE.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
