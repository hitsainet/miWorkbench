"""Validate exported probe definitions as miServer's import does: miServer's OWN contract model
(`miserver.api.schemas.probe.ProbeDefinitionV1`), then the published contract `probe-definition-v1.json` itself.

Executed by miWorkbench's test in miServer's venv, cwd = the miServer checkout, as a subprocess: nothing of miServer is
imported into miWorkbench. argv[1] is miServer's package name, `miserver` (the only one accepted since 2026-11-27; the
pre-P8 name is refused); argv[2] is miWorkbench's `docs/schemas/probe-definition-v1.json`; the rest are definition
file paths. Prints {path: "ok" | the refusal}. Run without the package and schema arguments it exits 2 and never
guesses.

The schema half (train W1, 2026-11-28, after miServer S-1 `ece9e17d`, DEBT-044-a): miServer's import refuses a
definition that fails the vendored contract (`miserver.services.probe_definition_schema.schema_errors`, run after the
mirror), because the mirror is looser (`extra="allow"` at the top level: an undeclared field imports). This driver
checked the mirror only, so an export the import now refuses read "ok" here. It runs miServer's `schema_errors` when
the checkout has it, and otherwise validates against argv[2] with jsonschema (an older miServer), so the check never
silently drops out.
"""
import importlib
import json
import sys

if len(sys.argv) < 3 or sys.argv[1] != "miserver" or not sys.argv[2].endswith("probe-definition-v1.json"):
    sys.stderr.write("usage: miserver_definition_driver miserver <probe-definition-v1.json> <definition file>... "
                     "(042 FR-042.36)\n")
    raise SystemExit(2)
PACKAGE, SCHEMA = sys.argv[1], sys.argv[2]
ProbeDefinitionV1 = importlib.import_module(f"{PACKAGE}.api.schemas.probe").ProbeDefinitionV1

try:
    schema_errors = importlib.import_module(f"{PACKAGE}.services.probe_definition_schema").schema_errors
    SCHEMA_SOURCE = "miserver"
except ImportError:
    from jsonschema import Draft202012Validator

    _validator = Draft202012Validator(json.loads(open(SCHEMA, "rb").read()))

    def schema_errors(payload):
        return [{"loc": "/" + "/".join(str(p) for p in e.absolute_path), "rule": str(e.validator)}
                for e in _validator.iter_errors(payload)]

    SCHEMA_SOURCE = "vendored"

out = {}
for path in sys.argv[3:]:
    try:
        payload = json.loads(open(path, "rb").read())
        ProbeDefinitionV1.model_validate(payload)
        off_schema = schema_errors(payload)
        out[path] = "ok" if not off_schema else f"schema ({SCHEMA_SOURCE}): {json.dumps(off_schema)}"[:500]
    except Exception as exc:  # noqa: BLE001 - reported per file
        out[path] = f"{type(exc).__name__}: {exc}"[:500]
print(json.dumps({"schema_source": SCHEMA_SOURCE, "verdicts": out}))
