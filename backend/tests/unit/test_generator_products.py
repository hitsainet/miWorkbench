"""The output-schema generator's product rules (046-3 and MF6 §5.3): product-qualified keys, reached-only external
documents, references into a document, namespaced definitions and `ContractRef`, on made-up sources.

Controls (0xcc/reviews/train_w1_2026-11-28.md, part 2):
  `Source.resolved_defs` embeds every external eagerly (strict)       → test_an_unreached_absent_document_does_not_stop_the_build red
  `_split` ignores the product qualifier                              → test_a_qualified_key_names_its_product red
  `contract_ref` stops prefixing another product's definitions        → test_two_products_definitions_of_one_name_coexist red
"""
from __future__ import annotations

import pytest


def _source(product, defs, entries=None, external=None, namespace=None):
    from scripts.generate_output_schemas import Source

    return Source(product, entries or {}, defs, set(), external or {}, namespace=namespace)


RUN_ID = "https://hitsai.net/schemas/miforge-wsp-run-v1.json"


def test_a_qualified_key_names_its_product():
    from scripts.generate_output_schemas import _key, _split

    assert _split("dataworks:GET /api/v1/datasets") == ("dataworks", "GET", "/api/v1/datasets")
    assert _split("miforge:GET /api/v1/runs") == ("miforge", "GET", "/api/v1/runs")
    assert _split("GET /api/v1/models") == ("miworkbench", "GET", "/models")
    assert _split("GET /api/models") == ("miserver", "GET", "/api/models")
    for product, method, path in (("dataworks", "GET", "/api/v1/x"), ("miforge", "GET", "/api/v1/runs"),
                                  ("miworkbench", "GET", "/models"), ("miserver", "GET", "/api/models")):
        assert _split(_key(product, method, path)) == (product, method, path)


def test_an_unknown_qualifier_stops_the_build():
    from scripts.generate_output_schemas import GenerationError, _split

    with pytest.raises(GenerationError, match="unknown product"):
        _split("elsewhere:GET /api/v1/x")


def test_an_unreached_absent_document_does_not_stop_the_build():
    """miForge pins five documents miWorkbench does not hold; a definition no tool reaches may name one."""
    absent = "https://hitsai.net/schemas/not-held-here-v1.json"
    source = _source("miforge", {"Reached": {"type": "object", "properties": {"x": {"type": "string"}}},
                                 "Unreached": {"$ref": absent}}, external={absent: {"sha256": "0" * 64}})
    resolved = source.resolved_defs()
    assert resolved["Unreached"] == {"$ref": absent}  # left as it is; `_external_refs` stops it if reached


def test_a_reached_absent_document_stops_the_build():
    from scripts.generate_output_schemas import GenerationError, _embed_externals

    absent = "https://hitsai.net/schemas/not-held-here-v1.json"
    source = _source("miforge", {}, external={absent: {"sha256": "0" * 64}})
    with pytest.raises(GenerationError, match="no copy in this repo"):
        _embed_externals({"$ref": absent}, source, {})


def test_a_reference_into_a_document_resolves_at_its_pin():
    """miForge's run snapshot refers to `miforge-wsp-run-v1.json#/properties/approval`: embedded at the pinned bytes
    and rewritten to a pointer into the embedded copy."""
    import hashlib
    import json

    import jsonschema
    from referencing import Registry

    from scripts.generate_output_schemas import DEFS, _documents, _embed_externals

    path = _documents()[RUN_ID]
    pin = {RUN_ID: {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}}
    source = _source("miforge", {}, external=pin)
    embedded: dict = {}
    node = _embed_externals({"$ref": RUN_ID + "#/properties/approval"}, source, embedded)
    assert node == {"$ref": DEFS + "miforge-wsp-run-v1.json/properties/approval"}
    schema = {"$defs": embedded, **node}
    document = json.loads(path.read_text())
    sample = None if "null" in json.dumps(document["properties"]["approval"]) else {}
    errors = list(jsonschema.Draft202012Validator(schema, registry=Registry()).iter_errors(sample))
    assert not errors, errors[0].message


def test_two_products_definitions_of_one_name_coexist():
    """F3: miForge and miServer both define `ApprovalPending`, differently; namespaced, one schema holds both."""
    from scripts.generate_output_schemas import contract_ref

    forge = _source("miforge", {"ApprovalPending": {"type": "object", "properties": {"a": {"type": "string"}}},
                                "Row": {"type": "object", "properties": {"p": {"$ref": "#/$defs/ApprovalPending"}}}},
                    namespace="miforge")
    server = _source("miserver", {"ApprovalPending": {"type": "object", "properties": {"b": {"type": "integer"}}}})
    into: dict = {}
    sources = {"miforge": forge, "miserver": server}
    assert contract_ref("miforge:Row", sources, into, "t") == {"$ref": "#/$defs/miforge.Row"}
    assert contract_ref("miserver:ApprovalPending", sources, into, "t") == {"$ref": "#/$defs/miserver.ApprovalPending"}
    assert into["miforge.Row"]["properties"]["p"] == {"$ref": "#/$defs/miforge.ApprovalPending"}
    assert into["miforge.ApprovalPending"] != into["miserver.ApprovalPending"]


def test_a_contract_ref_to_a_missing_name_or_property_stops_the_build():
    from scripts.generate_output_schemas import GenerationError, contract_ref

    sources = {"miforge": _source("miforge", {"Row": {"type": "object", "properties": {"x": {"type": "string"}}}},
                                  namespace="miforge")}
    assert contract_ref("miforge:Row/x", sources, {}, "t") == {"type": "string"}
    for spec in ("miforge:Gone", "miforge:Row/y", "nowhere:Row"):
        with pytest.raises(GenerationError):
            contract_ref(spec, sources, {}, "t")
