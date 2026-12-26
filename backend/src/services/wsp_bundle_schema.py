"""The vendored `miforge.wsp-bundle/v1` schema, read-only (ENH-010 044 task 5.2; FTDD §5.7.4, §5.7.5).

Its own module so the module that WRITES bundle files never names a vendored schema file
(`test_vendored_wsp_schemas.py::test_nothing_in_src_WRITES_any_copy`): vendored, never generated.
"""
from __future__ import annotations

import functools
import json
from importlib import resources
from typing import List

SCHEMA_PACKAGE = "src.schemas.vendored"
SCHEMA_FILE = "miforge-wsp-bundle-v1.json"


@functools.cache
def load_schema() -> dict:
    return json.loads(resources.files(SCHEMA_PACKAGE).joinpath(SCHEMA_FILE).read_text(encoding="utf-8"))


@functools.cache
def load_validator():
    from jsonschema.validators import validator_for

    schema = load_schema()
    cls = validator_for(schema)
    cls.check_schema(schema)
    return cls(schema)


def schema_errors(manifest: dict) -> List[str]:
    return [f"{'/'.join(str(p) for p in e.absolute_path) or '$'}: {e.message}"
            for e in load_validator().iter_errors(manifest)]




#: 057 (ENH-018) FR-057.46: miForge 028's shared tolerance cases, vendored byte-identical (package copy; the docs copy
#: is the contract). The pass rule, its absolute and its relative part are read from here, never typed in.
TOLERANCE_CASES_FILE = "wsp-scoring-tolerance-cases.json"


@functools.cache
def load_tolerance_cases() -> dict:
    return json.loads(resources.files(SCHEMA_PACKAGE).joinpath(TOLERANCE_CASES_FILE).read_text(encoding="utf-8"))


def parity_tolerances(relative_enabled: bool) -> dict:
    """A bundle `parity` object's tolerance keys, from an explicit field list (FTID 10a, T13).

    `tolerance` always; `relative_tolerance` only when `wsp_relative_tolerance_enabled` is on. Off, the key is ABSENT,
    never 0: miForge before 028 refuses an unknown `parity` key, and absent means the absolute-only rule."""
    cases = load_tolerance_cases()
    out = {"tolerance": float(cases["tolerance"])}
    if relative_enabled:
        out["relative_tolerance"] = float(cases["relative_tolerance"])
    return out

