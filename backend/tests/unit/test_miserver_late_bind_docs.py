"""The activate tools say how miServer's late-bind refusal reads since train S-3 (miServer `62d48bb8`, MCP contract
v1.33; suite decisions LATE-BIND-SWAP and LATE-BIND-SWAP-READING, `0xcc/decisions_2026-11-28.md`).

A circuit layer or a cluster whose bound SAE has been replaced is judged against the DEFINITION's weights hash, like
any late bind, and the refusal (`422 VALIDATION_ERROR`) names the import's SAE (`import_sae_id`,
`import_weights_sha256`). For a cluster bound by an edit of its `sae_id`, `import_sae_id` is `null`. An agent reads
this in the tool's description (the LIVE registry's `list_tools()`, what it is sent) and in `miworkbench_howto`'s
troubleshooting topic, so both are asserted through the built server, not by reading this repository's source.

The cross-repo half runs miServer's OWN late-bind functions (its interpreter, `MISERVER_PYTHON`) and holds each
`details` key the descriptions name to what the refusal really carries, so a key miServer renames goes red here instead
of leaving a description that names a field the refusal no longer carries. It also checks the reading itself: a swapped
SAE that matches the definition serves.

Controls (record `0xcc/reviews/train_w3_2026-11-29.md`, item 3): the cluster description's `null` sentence removed;
the circuit description's late-bind paragraph removed; the howto entry removed.
"""
from __future__ import annotations

import re

import pytest

from tests.support import mcp_drive
from tests.support.cross_repo import require_cross_repo
from tests.support.sibling_repos import miserver_repo

#: The `details` keys the two descriptions name, by tool.
NAMED_KEYS = {
    "miserver_activate_circuit": ("late_bind_weights_mismatch", "import_sae_id", "import_weights_sha256"),
    "miserver_activate_cluster": ("declared_weights_sha256", "attached_weights_sha256", "attached_sae_id",
                                  "import_sae_id", "import_weights_sha256"),
}


@pytest.fixture(scope="module")
def descriptions() -> dict[str, str]:
    from src.mcp_server.config import MCPSettings
    from src.mcp_server.server import build_server
    from src.mcp_server.tools import all_categories

    mp = pytest.MonkeyPatch()
    try:
        from src.mcp_server.products import PRODUCTS

        for spec in PRODUCTS:
            mp.setenv(spec.url_env, f"http://{spec.name}.test")
        mcp, _ = build_server(MCPSettings(tool_categories=",".join(sorted(all_categories())), allow_anonymous=True,
                                          _env_file=None, **mcp_drive.placeholder_overrides()), stdio=True)
        tools = {t.name: t.description or "" for t in mcp_drive.wire_tools(mcp)}
        howto = mcp_drive.call(mcp, "miworkbench_howto", {"topic": "troubleshooting"})
        assert not howto.is_error
        tools["miworkbench_howto:troubleshooting"] = howto.structured_content["guidance"]
        return tools
    finally:
        mp.undo()


def _flat(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def test_the_circuit_description_says_a_replaced_sae_is_judged_against_the_definition(descriptions):
    text = _flat(descriptions["miserver_activate_circuit"])
    assert "`VALIDATION_ERROR` with `details.late_bind_weights_mismatch`" in text
    assert "the SAE its import compared has since been replaced" in text
    assert "judged against the DEFINITION's hash (miServer decision LATE-BIND-SWAP-READING)" in text
    assert "`import_sae_id`" in text and "`import_weights_sha256`" in text
    assert "Three refusals." in text  # the count the description opens with stays true


def test_the_cluster_description_says_import_sae_id_can_be_null(descriptions):
    text = _flat(descriptions["miserver_activate_cluster"])
    assert "`VALIDATION_ERROR`" in text
    assert "judged against the DEFINITION's hash (miServer decision LATE-BIND-SWAP-READING)" in text
    assert "the SAE its bind compared has since been replaced" in text
    assert "`import_sae_id` is `null` when the row was bound by an edit" in text


def test_the_troubleshooting_topic_names_the_refusal(descriptions):
    text = _flat(descriptions["miworkbench_howto:troubleshooting"])
    assert "Activation was refused with VALIDATION_ERROR naming two weights hashes." in text
    assert "`details.late_bind_weights_mismatch`" in text and "`import_sae_id` (null for a cluster bound by an edit)" in text
    assert "LATE-BIND-SWAP-READING" in text


def test_every_named_key_is_one_the_descriptions_carry(descriptions):
    for tool, keys in NAMED_KEYS.items():
        text = descriptions[tool]
        for key in keys:
            assert f"`{key}`" in text or f"details.{key}" in text, (tool, key)


#: Runs miServer's OWN late-bind functions (`cluster_late_bind_mismatch`, `late_bind_weight_mismatches`) on plain
#: objects and prints what each refusal's `details` would carry. Hashes: the definition's `A`; the SAE served now `B`.
_PROBE = """
import importlib, json, sys
from types import SimpleNamespace as N
sys.path.insert(0, sys.argv[1])
cluster_late_bind_mismatch = importlib.import_module(sys.argv[2]).cluster_late_bind_mismatch
cs = importlib.import_module(sys.argv[3])
A, B, C = "a" * 64, "b" * 64, "c" * 64
now = N(sae_id="sae-new", sae=N(weights_sha256=B))
def cluster(sae_id, bound):
    return N(sae_id=sae_id, cluster_meta={"sae": {"weights_sha256": A}, "bound_sae": bound})
out = {
    # bound at import to sae-old (hash A), now served through sae-new (hash B): a late bind
    "cluster_swapped": cluster_late_bind_mismatch(cluster("sae-old", {"sae_id": "sae-old", "weights_sha256": A}), now),
    # bound by an edit of its sae_id (review S3R-1's record): `import_sae_id` null
    "cluster_edited": cluster_late_bind_mismatch(cluster("sae-new", {"sae_id": None, "weights_sha256": None}), now),
    # the import compared C, the SAE served now matches the DEFINITION (A): it serves (LATE-BIND-SWAP-READING)
    "cluster_swapped_to_definition": cluster_late_bind_mismatch(
        cluster("sae-old", {"sae_id": "sae-old", "weights_sha256": C}), N(sae_id="sae-new", sae=N(weights_sha256=A))),
}
circuit = N(provenance={cs.BOUND_AT_IMPORT: [3], cs.SAES_AT_IMPORT: [{"layer": 3, "sae_id": "sae-old",
                                                                      "weights_sha256": A}]}, id="circ_x")
definition = N(sae_for_layer=lambda layer: N(weights_sha256=A))
out["circuit_swapped"] = cs.late_bind_weight_mismatches(circuit, definition, [N(layer=3, sae_id="sae-new", sae=now.sae)])
print(json.dumps(out))
"""


@pytest.fixture(scope="module")
def miserver_details(tmp_path_factory) -> dict:
    import json
    import subprocess

    from tests.support.sibling_repos import miserver_import, miserver_path_or_none, miserver_python

    repo = miserver_repo()
    python = miserver_python(repo)
    # Review W-3: the package is located by the helpers (test_miserver_package_is_located_by_helper), never by name.
    profile = miserver_path_or_none(repo, "services", "profile_service.py")
    if profile is None or not profile.is_file() or not python.is_file():
        message = f"miServer (or its interpreter {python}) is not available beside this repository ({repo})"
        if require_cross_repo():
            pytest.fail(message)
        pytest.skip(message)
    modules = [miserver_import("services.profile_service", repo), miserver_import("services.circuit_service", repo)]
    done = subprocess.run([str(python), "-I", "-c", _PROBE, str(repo), *modules], cwd=tmp_path_factory.mktemp("lb"),
                          capture_output=True, text=True, timeout=180, check=False)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_each_named_key_is_what_miservers_refusal_carries(miserver_details):
    """Cross-repo: the `details` keys the descriptions name are the ones miServer's own functions put in the refusal,
    `import_sae_id` is `null` for a cluster bound by an edit, and a swapped SAE matching the definition serves."""
    swapped, edited = miserver_details["cluster_swapped"], miserver_details["cluster_edited"]
    assert set(swapped) == set(NAMED_KEYS["miserver_activate_cluster"]), sorted(swapped)
    assert swapped["import_sae_id"] == "sae-old"
    assert edited["import_sae_id"] is None and set(edited) == set(swapped)
    assert miserver_details["cluster_swapped_to_definition"] is None  # judged against the definition, not the import
    (entry,) = miserver_details["circuit_swapped"]
    circuit_keys = set(NAMED_KEYS["miserver_activate_circuit"]) - {"late_bind_weights_mismatch"}
    assert circuit_keys <= set(entry) and entry["import_sae_id"] == "sae-old", entry
