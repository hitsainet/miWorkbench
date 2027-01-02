"""ENH-014 PW3b's twelve MCP tools (PW3 FPRD §3.3, FR-3b.1 to FR-3b.12; common rules FR-3.0.1 to FR-3.0.4).

Every assertion goes through the LIVE registry: the built server's `tools/list` as an agent reads it, and each call
through the SDK client (which validates the structured answer against the tool's advertised output schema) over the
REAL `MiWorkbenchClient` and a per-route fake answering each route's own contract body (`mcp_drive.ContractBackend`;
the fake check judges it). Each action's case asserts the method, the path, the exact JSON body, the query and that
it is the ONE backend call (FR-3.0.1).

Controls (train PW3b record, `0xcc/reviews/train_pw3b_2026-11-30.md`): each `@mcp.tool()` line removed, one action
re-pointed at its neighbour's route, the argument check removed, the acknowledgement check removed, a FAMILY_ACTIONS
row removed or made `write`, one category dropped from the manifest, the approval header dropped: each red here.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from tests.support import mcp_drive

API = "/api/v1"
MANIFEST = Path(__file__).resolve().parents[3] / "k8s" / "base" / "mcp.yaml"

#: Each new tool and the category it is registered in (FPRD §3.5).
TOOLS = {
    "manage_extraction_template": "presets",
    "manage_prompt_template": "presets",
    "manage_training_template": "presets",
    "manage_labeling_prompt_template": "presets",
    "list_presets": "presets",
    "manage_setting": "settings",
    "manage_cluster_profile": "profiles",
    "manage_dataset": "probe_monitors",
    "manage_tokenization": "probe_monitors",
    "set_feature_star": "labeling",
    "list_judge_endpoint_models": "labeling",
    "refine_cluster_edge": "circuits",
}

TID = "00000000-0000-4000-8000-000000000001"  # a UUID template id (the three UUID-keyed families)
DOC = {"version": "1.0", "templates": [{"name": "t"}]}

#: (tool, arguments, METHOD, path under /api/v1, JSON body sent, query sent). The body is exactly what is sent.
CASES: list[tuple[str, dict, str, str, Any, dict]] = [
    # extraction templates
    ("manage_extraction_template", {"action": "create", "template": {"name": "a"}},
     "POST", "/extraction-templates", {"name": "a"}, {}),
    ("manage_extraction_template", {"action": "update", "template_id": TID, "template": {"name": "b"}},
     "PATCH", f"/extraction-templates/{TID}", {"name": "b"}, {}),
    ("manage_extraction_template", {"action": "delete", "template_id": TID, "acknowledge_permanent": True},
     "DELETE", f"/extraction-templates/{TID}", None, {}),
    ("manage_extraction_template", {"action": "favorite", "template_id": TID},
     "POST", f"/extraction-templates/{TID}/favorite", None, {}),
    ("manage_extraction_template", {"action": "import", "import_document": DOC, "overwrite_duplicates": True},
     "POST", "/extraction-templates/import", {**DOC, "overwrite_duplicates": True}, {}),
    ("manage_extraction_template", {"action": "export", "template_ids": [TID]},
     "POST", "/extraction-templates/export", [TID], {}),
    # prompt templates
    ("manage_prompt_template", {"action": "create", "template": {"name": "a"}},
     "POST", "/prompt-templates", {"name": "a"}, {}),
    ("manage_prompt_template", {"action": "update", "template_id": TID, "template": {"name": "b"}},
     "PATCH", f"/prompt-templates/{TID}", {"name": "b"}, {}),
    ("manage_prompt_template", {"action": "delete", "template_id": TID, "acknowledge_permanent": True},
     "DELETE", f"/prompt-templates/{TID}", None, {}),
    ("manage_prompt_template", {"action": "duplicate", "template_id": TID},
     "POST", f"/prompt-templates/{TID}/duplicate", None, {}),
    ("manage_prompt_template", {"action": "favorite", "template_id": TID},
     "POST", f"/prompt-templates/{TID}/favorite", None, {}),
    ("manage_prompt_template", {"action": "import", "import_document": DOC},
     "POST", "/prompt-templates/import", {**DOC, "overwrite_duplicates": False}, {}),
    ("manage_prompt_template", {"action": "export"},
     "POST", "/prompt-templates/export", None, {}),
    # training templates
    ("manage_training_template", {"action": "create", "template": {"name": "a"}},
     "POST", "/training-templates", {"name": "a"}, {}),
    ("manage_training_template", {"action": "update", "template_id": TID, "template": {"name": "b"}},
     "PATCH", f"/training-templates/{TID}", {"name": "b"}, {}),
    ("manage_training_template", {"action": "delete", "template_id": TID, "acknowledge_permanent": True},
     "DELETE", f"/training-templates/{TID}", None, {}),
    ("manage_training_template", {"action": "favorite", "template_id": TID},
     "POST", f"/training-templates/{TID}/favorite", None, {}),
    ("manage_training_template", {"action": "import", "import_document": DOC},
     "POST", "/training-templates/import", {**DOC, "overwrite_duplicates": False}, {}),
    ("manage_training_template", {"action": "export", "template_ids": [TID]},
     "POST", "/training-templates/export", [TID], {}),
    # labeling prompt templates
    ("manage_labeling_prompt_template", {"action": "create", "template": {"name": "a"}},
     "POST", "/labeling-prompt-templates", {"name": "a"}, {}),
    ("manage_labeling_prompt_template", {"action": "update", "template_id": "tmpl_1", "template": {"name": "b"}},
     "PATCH", "/labeling-prompt-templates/tmpl_1", {"name": "b"}, {}),
    ("manage_labeling_prompt_template", {"action": "delete", "template_id": "tmpl_1", "acknowledge_permanent": True},
     "DELETE", "/labeling-prompt-templates/tmpl_1", None, {}),
    ("manage_labeling_prompt_template", {"action": "clone", "template_id": "tmpl_1", "new_name": "copy"},
     "POST", "/labeling-prompt-templates/tmpl_1/clone", None, {"new_name": "copy"}),
    ("manage_labeling_prompt_template", {"action": "set_default", "template_id": "tmpl_1"},
     "POST", "/labeling-prompt-templates/tmpl_1/set-default", None, {}),
    ("manage_labeling_prompt_template", {"action": "import", "import_document": DOC},
     "POST", "/labeling-prompt-templates/import", {**DOC, "overwrite_duplicates": False}, {}),
    ("manage_labeling_prompt_template", {"action": "export", "template_ids": ["tmpl_1"]},
     "POST", "/labeling-prompt-templates/export", ["tmpl_1"], {}),
    # the preset read
    ("list_presets", {"kind": "extraction", "search": "s"}, "GET", "/extraction-templates", None,
     {"search": "s", "limit": "50"}),
    ("list_presets", {"kind": "prompt"}, "GET", "/prompt-templates", None, {"limit": "50"}),
    ("list_presets", {"kind": "training", "limit": 7}, "GET", "/training-templates", None, {"limit": "7"}),
    # settings
    ("manage_setting", {"action": "set", "key": "labeling_default_batch_size", "value": "8"},
     "PUT", "/settings", {"key": "labeling_default_batch_size", "value": "8", "is_sensitive": False,
                          "category": "labeling"}, {}),
    ("manage_setting", {"action": "set", "key": "openai_compatible_model", "value": "qwen"},
     "PUT", "/settings", {"key": "openai_compatible_model", "value": "qwen", "is_sensitive": False,
                          "category": "endpoints"}, {}),
    ("manage_setting", {"action": "set", "key": "endpoint:http://judge.lan:8000/v1", "value": "Judge"},
     "PUT", "/settings", {"key": "endpoint:http://judge.lan:8000/v1",
                          "value": '{"url": "http://judge.lan:8000/v1", "label": "Judge"}',
                          "is_sensitive": False, "category": "endpoints"}, {}),
    ("manage_setting", {"action": "set", "key": "checkpoint_prune_keep_last", "value": "3"},
     "PUT", "/settings", {"key": "checkpoint_prune_keep_last", "value": "3", "is_sensitive": False,
                          "category": "general"}, {}),
    ("manage_setting", {"action": "delete", "key": "enhanced_labeling_method"},
     "DELETE", "/settings/enhanced_labeling_method", None, {}),
    # cluster profiles
    ("manage_cluster_profile", {"action": "update", "profile_id": "cp_1", "name": "n", "sae_id": "sae_2"},
     "PATCH", "/cluster-profiles/cp_1", {"name": "n", "sae_id": "sae_2"}, {}),
    ("manage_cluster_profile", {"action": "update", "profile_id": "cp_1", "unbind_sae": True},
     "PATCH", "/cluster-profiles/cp_1", {"sae_id": None}, {}),
    ("manage_cluster_profile", {"action": "update", "profile_id": "cp_1", "narrative": "x",
                                "members": [{"feature_idx": 3, "strength": 1.5}], "budget": {"B": 1.0}},
     "PATCH", "/cluster-profiles/cp_1", {"narrative": "x", "members": [{"feature_idx": 3, "strength": 1.5}],
                                         "budget": {"B": 1.0}}, {}),
    ("manage_cluster_profile", {"action": "delete", "profile_id": "cp_1"},
     "DELETE", "/cluster-profiles/cp_1", None, {}),
    ("manage_cluster_profile", {"action": "import", "definition": {"kind": "k"}, "bind_sae_id": "sae_2"},
     "POST", "/cluster-profiles/import", {"payload": {"kind": "k"}, "bind_sae_id": "sae_2"}, {}),
    # datasets and tokenizations
    ("manage_dataset", {"action": "update", "dataset_id": "d1", "name": "corpus",
                        "tokenization_filter_enabled": True, "tokenization_filter_mode": "strict",
                        "tokenization_junk_ratio_threshold": 0.5},
     "PATCH", "/datasets/d1", {"name": "corpus", "tokenization_filter_enabled": True,
                               "tokenization_filter_mode": "strict", "tokenization_junk_ratio_threshold": 0.5}, {}),
    ("manage_dataset", {"action": "delete", "dataset_id": "d1", "acknowledge_permanent": True},
     "DELETE", "/datasets/d1", None, {}),
    ("manage_tokenization", {"action": "create", "dataset_id": "d1", "model_id": "m_1", "max_length": 512,
                             "enable_cleaning": False, "text_column": "Article", "chat_format": "plain",
                             "pack_sequences": True, "shuffle_seed": 0},
     "POST", "/datasets/d1/tokenize", {"model_id": "m_1", "max_length": 512, "enable_cleaning": False,
                                       "text_column": "Article", "chat_format": "plain", "pack_sequences": True,
                                       "shuffle_seed": 0}, {}),
    ("manage_tokenization", {"action": "preview", "tokenizer_name": "gpt2", "text": "hi", "padding": "longest"},
     "POST", "/datasets/tokenize-preview", {"tokenizer_name": "gpt2", "text": "hi", "padding": "longest"}, {}),
    ("manage_tokenization", {"action": "cancel", "dataset_id": "d1", "tokenization_id": "tok_1"},
     "POST", "/datasets/d1/tokenizations/tok_1/cancel", None, {}),
    ("manage_tokenization", {"action": "delete", "dataset_id": "d1", "tokenization_id": "tok_1",
                             "acknowledge_permanent": True},
     "DELETE", "/datasets/d1/tokenizations/tok_1", None, {}),
    # curation
    ("set_feature_star", {"feature_id": "f_1", "color": "yellow"}, "POST", "/features/f_1/star", None,
     {"star_color": "yellow"}),
    ("set_feature_star", {"feature_id": "f_1"}, "POST", "/features/f_1/star", None, {}),
    ("list_judge_endpoint_models", {"endpoint_url": "http://judge.lan:8000/v1"}, "POST", "/labeling/models/openai",
     {"endpoint_url": "http://judge.lan:8000/v1"}, {}),
    ("refine_cluster_edge", {"capture_run_id": "cap", "up_cluster_profile_id": "u", "up_layer": 1,
                             "down_cluster_profile_id": "d", "down_layer": 2, "s_min": 4},
     "POST", "/circuit-discovery/refine-cluster-edge",
     {"capture_run_id": "cap", "up_cluster_profile_id": "u", "up_layer": 1, "down_cluster_profile_id": "d",
      "down_layer": 2, "max_null_tested": 200, "seed": 0, "s_min": 4}, {}),
]

#: Routes that answer no body (204): the contract fake has no body to give them, so they are mapped here.
NO_CONTENT = {("DELETE", p) for p in ("/extraction-templates/{}", "/prompt-templates/{}", "/training-templates/{}",
                                      "/datasets/{}", "/datasets/{}/tokenizations/{}", "/settings/{}")}


@pytest.fixture(scope="module")
def world():
    """One contract-answering fake and one built server holding every PW3b category, for the module."""
    with pytest.MonkeyPatch.context() as mp:
        backend = mcp_drive.ContractBackend()
        with mcp_drive.patched_routes(mp, backend):
            mcp = mcp_drive.build_category(",".join(sorted(set(TOOLS.values()))))
            yield backend, mcp
            backend.unmapped.clear()


def _reset(backend) -> None:
    backend.routes.clear(), backend.calls.clear(), backend.requests.clear(), backend.unmapped.clear()
    for method, path in NO_CONTENT:
        backend.answer(method, API + path, None, status=204)


def _sent(backend) -> list:
    return [r for r in backend.requests if not r.url.path.endswith("/health")]


def _call(world, tool: str, args: dict):
    backend, mcp = world
    _reset(backend)
    result = mcp_drive.call(mcp, tool, args)
    assert not backend.unmapped, sorted(backend.unmapped)
    return result, _sent(backend)


def _body(request) -> Any:
    import json

    return json.loads(request.content) if request.content else None


# ── the live registry (FR-3.0.4) ─────────────────────────────────────────────────────────────────────────────


def test_each_tool_is_on_its_own_categorys_built_server():
    for tool, category in TOOLS.items():
        names = {t.name for t in mcp_drive.wire_tools(mcp_drive.build_category(category))}
        assert tool in names, (tool, category)


def _manifest_categories() -> str:
    text = MANIFEST.read_text(encoding="utf-8")
    found = re.search(r"- name: MCP_TOOL_CATEGORIES\n(?:\s*#.*\n)*\s*value: \"([^\"]+)\"", text)
    assert found, "MCP_TOOL_CATEGORIES not found in k8s/base/mcp.yaml"
    return found.group(1)


def test_every_new_tool_is_on_the_deployed_servers_tools_list():
    """FR-3.0.4: the server built from the MANIFEST's category list (the one ArgoCD deploys) lists all twelve. Dropping
    `presets` or `settings` from the manifest is red here (control M-cat)."""
    categories = _manifest_categories()
    assert {"presets", "settings"} <= set(categories.split(","))
    names = {t.name for t in mcp_drive.wire_tools(mcp_drive.build_category(categories))}
    assert set(TOOLS) <= names, sorted(set(TOOLS) - names)


def test_the_two_new_categories_are_on_by_default():
    from src.mcp_server.config import DEFAULT_CATEGORIES, VALID_CATEGORIES

    defaults = set(DEFAULT_CATEGORIES.split(","))
    assert {"presets", "settings"} <= defaults and {"presets", "settings"} <= VALID_CATEGORIES


def test_the_routes_are_written_by_exactly_these_tools():
    """The one route walker joined to the live registry: no other registered tool writes these routes."""
    # Coverage, so the deployed registry (W-7, D11a; `registered_tools` was split at W-7, integration train W-ENH014).
    from tests.support.live_registry import called_routes, deployed_tools

    mp = pytest.MonkeyPatch()
    try:
        covered = called_routes(deployed_tools(mp), "miworkbench", API)
    finally:
        mp.undo()
    from src.mcp_server.route_map import normalise

    concrete = re.compile(r"/(" + "|".join(re.escape(v) for v in (
        TID, "tmpl_1", "cp_1", "d1", "tok_1", "f_1", "enhanced_labeling_method", "checkpoint_prune_dry_run")) + r")(?=/|$)")
    for tool, _args, method, path, _body_sent, _query in CASES:
        template = normalise(API + concrete.sub("/{}", path))
        assert tool in covered.get((method, template), set()), (tool, method, template)


# ── each action: method, path, body, query, ONE call (FR-3.0.1) ───────────────────────────────────────────────


@pytest.mark.parametrize("tool,args,method,path,body,query", CASES,
                         ids=[f"{c[0]}-{c[1].get('action', c[1].get('kind', 'call'))}-{i}" for i, c in enumerate(CASES)])
def test_each_action_sends_its_one_call(world, tool, args, method, path, body, query):
    result, sent = _call(world, tool, args)
    assert not result.is_error, result.content[0].text[:400]
    assert len(sent) == 1, [f"{r.method} {r.url.path}" for r in sent]
    request = sent[0]
    assert (request.method, request.url.path) == (method, API + path)
    assert _body(request) == body
    assert dict(request.url.params) == query
    from src.core.approval_payload import APPROVAL_REQUEST_HEADER

    assert APPROVAL_REQUEST_HEADER not in request.headers  # only a re-call carries an approval id


def test_a_saved_endpoint_is_deleted_by_its_whole_key(world, monkeypatch):
    """PW3B-D2 (train W-ENH014b): `manage_setting(action="delete")` on `endpoint:<url>` sends ONE DELETE whose path
    segment is the whole key, percent-encoded as the Settings page encodes it (so `/`, `?` and `#` stay in the key),
    and no body, no query and no approval id."""
    key = "endpoint:http://judge.lan:8000/v1?x=1"
    backend, mcp = world
    _reset(backend)
    # The fake routes on the DECODED path, which holds the key's `/`: answer that literal path (the real route is
    # `{key:path}`, proven in test_pw3b_routes.py::test_a_saved_endpoint_can_be_deleted).
    backend.answer("DELETE", API + "/settings/" + key, None, status=204)
    # The fake answer check also reads the decoded path, so it cannot find the one-segment `{key}` template either; the
    # 204 is judged by the real-app test, and this one judges what the tool SENDS.
    from tests.support import contract_fakes

    monkeypatch.setitem(contract_fakes.NOT_CONTRACT_ROUTES, ("miworkbench", "DELETE", API + "/settings/" + key),
                        "PW3B-D2: the decoded path holds the key's `/`")
    result = mcp_drive.call(mcp, "manage_setting", {"action": "delete", "key": key})
    assert not backend.unmapped, sorted(backend.unmapped)
    sent = _sent(backend)
    assert not result.is_error, result.content[0].text[:400]
    assert len(sent) == 1, [f"{r.method} {r.url.raw_path!r}" for r in sent]
    request = sent[0]
    assert request.method == "DELETE"
    assert request.url.raw_path == (API + "/settings/endpoint%3Ahttp%3A%2F%2Fjudge.lan%3A8000%2Fv1%3Fx%3D1").encode()
    assert request.url.query == b"" and _body(request) is None
    from src.core.approval_payload import APPROVAL_REQUEST_HEADER

    assert APPROVAL_REQUEST_HEADER not in request.headers


# ── refusals before anything is sent ─────────────────────────────────────────────────────────────────────────


def _specs():
    from src.mcp_server.tools import datasets, presets, settings

    return {
        "manage_extraction_template": presets.EXTRACTION_SPECS, "manage_prompt_template": presets.PROMPT_SPECS,
        "manage_training_template": presets.TRAINING_SPECS, "manage_labeling_prompt_template": presets.LABELING_SPECS,
        "manage_setting": settings.SPECS, "manage_dataset": datasets.DATASET_SPECS,
        "manage_tokenization": datasets.TOKENIZATION_SPECS,
    }


def _foreign_cases():
    """For every family action, one argument it does not use, with a valid value of that argument's schema."""
    out = []
    values = {"template_id": TID, "template": {"name": "x"}, "template_ids": [TID], "import_document": DOC,
              "overwrite_duplicates": True, "acknowledge_permanent": True, "new_name": "n", "key": "openai_compatible_model",
              "value": "v", "approval_request_id": "apr_1", "dataset_id": "d1", "name": "n", "model_id": "m_1",
              "tokenization_id": "tok_1", "tokenizer_name": "gpt2", "text": "t", "max_length": 8, "stride": 1,
              "padding": "longest", "truncation": "longest_first", "add_special_tokens": True,
              "return_attention_mask": True, "enable_cleaning": True, "tokenization_filter_enabled": True,
              "tokenization_filter_mode": "strict", "tokenization_junk_ratio_threshold": 0.5,
              "remove_all_punctuation": True, "custom_filter_chars": "~", "text_column": "c", "chat_format": "plain",
              "pack_sequences": True, "shuffle": False, "shuffle_seed": 1}
    for tool, specs in _specs().items():
        everything = set().union(*(s.allowed for s in specs.values()))
        for action, spec in specs.items():
            foreign = sorted(everything - spec.allowed)
            if not foreign:
                continue
            args = {"action": action, **{a: values[a] for a in spec.required}, foreign[0]: values[foreign[0]]}
            out.append((tool, action, foreign[0], args))
    return out


@pytest.mark.parametrize("tool,action,argument,args", _foreign_cases(), ids=lambda v: str(v)[:40])
def test_an_argument_the_action_does_not_use_is_refused_with_nothing_sent(world, tool, action, argument, args):
    result, sent = _call(world, tool, args)
    assert sent == [], [f"{r.method} {r.url.path}" for r in sent]
    answer = result.structured_content
    assert (answer["refused"], answer["action"], answer["argument"]) == ("argument_not_for_action", action, argument)
    assert "Nothing was sent" in answer["message"]


def _missing_cases():
    out = []
    for tool, specs in _specs().items():
        for action, spec in specs.items():
            for name in spec.required:
                out.append((tool, action, name))
    return out


@pytest.mark.parametrize("tool,action,argument", _missing_cases())
def test_a_missing_argument_is_refused_with_nothing_sent(world, tool, action, argument):
    from src.mcp_server.tools import presets  # noqa: F401  (the specs live with their tools)

    spec = _specs()[tool][action]
    values = {"template_id": TID, "template": {"name": "x"}, "import_document": DOC, "key": "openai_compatible_model",
              "value": "v", "dataset_id": "d1", "model_id": "m_1", "tokenization_id": "tok_1",
              "tokenizer_name": "gpt2", "text": "t"}
    args = {"action": action, **{a: values[a] for a in spec.required if a != argument}}
    result, sent = _call(world, tool, args)
    assert sent == []
    answer = result.structured_content
    assert (answer["refused"], answer["argument"]) == ("argument_missing_for_action", argument)


@pytest.mark.parametrize("tool,args", [
    ("manage_extraction_template", {"action": "delete", "template_id": TID}),
    ("manage_prompt_template", {"action": "delete", "template_id": TID}),
    ("manage_training_template", {"action": "delete", "template_id": TID}),
    ("manage_labeling_prompt_template", {"action": "delete", "template_id": "tmpl_1"}),
    ("manage_dataset", {"action": "delete", "dataset_id": "d1"}),
    ("manage_tokenization", {"action": "delete", "dataset_id": "d1", "tokenization_id": "tok_1"}),
])
def test_a_class_3_delete_without_its_acknowledgement_sends_nothing(world, tool, args):
    result, sent = _call(world, tool, args)
    assert sent == []
    answer = result.structured_content
    assert (answer["refused"], answer["argument"]) == ("not_acknowledged", "acknowledge_permanent")


@pytest.mark.parametrize("tool,args,code", [
    ("manage_cluster_profile", {"action": "update", "profile_id": "cp_1"}, "nothing_to_change"),
    ("manage_cluster_profile", {"action": "update", "profile_id": "cp_1", "sae_id": "s", "unbind_sae": True},
     "argument_conflict"),
    ("manage_dataset", {"action": "update", "dataset_id": "d1"}, "nothing_to_change"),
])
def test_an_update_with_nothing_to_send_is_refused(world, tool, args, code):
    result, sent = _call(world, tool, args)
    assert sent == [] and result.structured_content["refused"] == code


# ── the class 2 actions: the route's pending answer relayed, the re-call carries the id (FR-3.0.3) ────────────


def _pending(action: str, method: str, route: str) -> dict:
    from src.core.approval_gate import PendingApproval, pending_approval_body

    return pending_approval_body(PendingApproval("apr_pw3b_1", action, {"_method": method, "_route": route}))


@pytest.mark.parametrize("tool,args,method,path,action", [
    ("manage_cluster_profile", {"action": "delete", "profile_id": "cp_1"}, "DELETE", "/cluster-profiles/cp_1",
     "delete_cluster_profile"),
    ("manage_setting", {"action": "set", "key": "checkpoint_prune_enabled", "value": "true"}, "PUT", "/settings",
     "set_checkpoint_prune_policy"),
    ("manage_setting", {"action": "delete", "key": "checkpoint_prune_dry_run"}, "DELETE",
     "/settings/checkpoint_prune_dry_run", "set_checkpoint_prune_policy"),
])
def test_a_gated_action_relays_the_pending_answer_and_names_the_recall(world, tool, args, method, path, action):
    backend, mcp = world
    _reset(backend)
    backend.answer(method, API + path, _pending(action, method, API + path), status=202)
    result = mcp_drive.call(mcp, tool, args)
    assert not result.is_error, result.content[0].text[:400]
    answer = result.structured_content
    assert answer["approval_request_id"] == "apr_pw3b_1" and answer["status"] == "pending_approval"
    assert answer["approval"]["status"] == "pending" and answer["approval"]["decide_in"] == "miworkbench"
    recall = answer["approval"]["call_again_with"]
    # The re-call names every argument (None-valued optional ones too: `result_language.call_args`, part of the payload
    # the operator approves); the ones the agent set, plus the id.
    assert recall["tool"] == tool
    assert {k: v for k, v in recall["args"].items() if v is not None and v is not False} == {
        **args, "approval_request_id": "apr_pw3b_1"}
    assert len(_sent(backend)) == 1


@pytest.mark.parametrize("tool,args,method,path", [
    ("manage_cluster_profile", {"action": "delete", "profile_id": "cp_1", "approval_request_id": "apr_9"},
     "DELETE", "/cluster-profiles/cp_1"),
    ("manage_setting", {"action": "set", "key": "checkpoint_prune_enabled", "value": "true",
                        "approval_request_id": "apr_9"}, "PUT", "/settings"),
    ("manage_setting", {"action": "delete", "key": "checkpoint_prune_dry_run", "approval_request_id": "apr_9"},
     "DELETE", "/settings/checkpoint_prune_dry_run"),
])
def test_the_recall_sends_the_approval_id_as_the_header_once(world, tool, args, method, path):
    from src.core.approval_payload import APPROVAL_REQUEST_HEADER

    result, sent = _call(world, tool, args)
    assert not result.is_error, result.content[0].text[:400]
    assert len(sent) == 1 and (sent[0].method, sent[0].url.path) == (method, API + path)
    assert sent[0].headers.get(APPROVAL_REQUEST_HEADER) == "apr_9"
    assert "approval_request_id" not in (_body(sent[0]) or {})


def test_get_approval_status_names_the_family_tool_to_call_again():
    from src.mcp_server.result_language import STORED_ACTIONS

    assert STORED_ACTIONS["delete_cluster_profile"] == "manage_cluster_profile"
    assert STORED_ACTIONS["set_checkpoint_prune_policy"] == "manage_setting"


# ── the settings tool names no secret (FR-3b.10) ─────────────────────────────────────────────────────────────


def test_the_setting_key_schema_admits_no_secret():
    from src.api.v1.endpoints.settings import AGENT_REFUSED_KEYS
    from src.core.approval_gate import CHECKPOINT_PRUNE_KEYS
    from src.mcp_server.tools import settings as tool

    mcp = mcp_drive.build_category("settings")
    schema = next(t for t in mcp_drive.wire_tools(mcp) if t.name == "manage_setting").input_schema
    key = schema["properties"]["key"]
    named = set(next(b for b in key["anyOf"] if "enum" in b)["enum"])
    pattern = next(b for b in key["anyOf"] if "pattern" in b)["pattern"]
    assert not named & AGENT_REFUSED_KEYS, sorted(named & AGENT_REFUSED_KEYS)
    for secret in sorted(AGENT_REFUSED_KEYS) + ["settings_pin_hash"]:
        assert not re.search(pattern, secret), secret
    assert set(tool.PRUNE_KEYS) == CHECKPOINT_PRUNE_KEYS
    assert set(tool.CATEGORY_OF) == named


def test_the_route_still_refuses_a_secret_whatever_the_tool_sends(world):
    """The schema is the first line; the route is the authority (D1). A secret key the schema would refuse never
    reaches the route: the SDK refuses the argument and nothing is sent."""
    backend, mcp = world
    _reset(backend)
    result = mcp_drive.call(mcp, "manage_setting", {"action": "set", "key": "openai_api_key", "value": "sk-x"})
    assert result.is_error and _sent(backend) == []


def test_judge_endpoint_models_never_sends_a_key(world):
    _result, sent = _call(world, "list_judge_endpoint_models", {"endpoint_url": "https://api.openai.com/v1"})
    assert _body(sent[0]) == {"endpoint_url": "https://api.openai.com/v1"}
    mcp = mcp_drive.build_category("labeling")
    schema = next(t for t in mcp_drive.wire_tools(mcp) if t.name == "list_judge_endpoint_models").input_schema
    assert "api_key" not in schema["properties"]


# ── per-action classification (FR-3.0.2) ────────────────────────────────────────────────────────────────────


def test_each_family_tool_is_annotated_as_its_strictest_action():
    from src.mcp_server.tool_classes import ACTION_CLASSES, TOOL_CLASSES

    mcp = mcp_drive.build_category("presets,settings,profiles,probe_monitors")
    wire = {t.name: t for t in mcp_drive.wire_tools(mcp)}
    for name, rows in ((n, ACTION_CLASSES[n]) for n in PW3B_FAMILIES):
        tool = wire[name]
        assert set(tool.input_schema["properties"]["action"]["enum"]) == set(rows), name
        destructive = any(r.kind == "destructive" for r in rows.values())
        assert tool.annotations.destructive_hint is destructive and tool.annotations.read_only_hint is False, name
        assert (TOOL_CLASSES[name].approval == "call_again_with") == any(r.approval_action for r in rows.values())


def test_a_family_tool_with_an_action_that_has_no_row_does_not_build(monkeypatch):
    from src.mcp_server import tool_classes

    rows = dict(tool_classes.ACTION_CLASSES["manage_dataset"])
    del rows["delete"]
    monkeypatch.setitem(tool_classes.ACTION_CLASSES, "manage_dataset", rows)
    with pytest.raises(RuntimeError, match="manage_dataset"):
        mcp_drive.build_category("probe_monitors")


def test_a_tool_row_weaker_than_its_strictest_action_does_not_build(monkeypatch):
    from src.mcp_server import tool_classes

    monkeypatch.setitem(tool_classes.TOOL_CLASSES, "manage_tokenization", tool_classes._w("Manage tokenizations"))
    with pytest.raises(RuntimeError, match="manage_tokenization"):
        mcp_drive.build_category("probe_monitors")


def test_a_manage_tool_with_no_rows_does_not_build(monkeypatch):
    from src.mcp_server import tool_classes

    monkeypatch.delitem(tool_classes.ACTION_CLASSES, "manage_setting")
    with pytest.raises(RuntimeError, match="manage_setting"):
        mcp_drive.build_category("settings")


def test_there_is_one_family_table():
    """ENH-015 item A (integration debt, train W-ENH014 §2): PW3b's `FAMILY_ACTIONS`, `FamilyAction` and
    `family_problems` are gone; its eight tools' rows are in `ACTION_CLASSES`, checked by `check_families`, with
    their tool rows DERIVED (`family_row`) and their `family.check` specs derived (`action_specs`)."""
    from src.mcp_server import tool_classes
    from src.mcp_server.tools import datasets, presets, settings

    for gone in ("FAMILY_ACTIONS", "FamilyAction", "family_problems", "_fa"):
        assert not hasattr(tool_classes, gone), gone
    assert PW3B_FAMILIES <= set(tool_classes.ACTION_CLASSES)
    for name in PW3B_FAMILIES:
        assert tool_classes.TOOL_CLASSES[name] == tool_classes.family_row(name), name
    for name, specs in (("manage_setting", settings.SPECS), ("manage_dataset", datasets.DATASET_SPECS),
                        ("manage_tokenization", datasets.TOKENIZATION_SPECS),
                        ("manage_labeling_prompt_template", presets.LABELING_SPECS)):
        assert specs == tool_classes.action_specs(name), name


#: The PW3b family tools' argument specs as PW3b wrote them by hand (before ENH-015 item A), pinned so the derivation
#: keeps every tool's refusals exactly as they were.
PW3B_SPECS_AS_WRITTEN = {
    "manage_setting": {"set": (("key", "value"), {"approval_request_id"}), "delete": (("key",), {"approval_request_id"})},
    "manage_cluster_profile": {
        # 057 phase 8 (FR-057.15) added the optional `steering_scope` to update; nothing else moved.
        "update": (("profile_id",), {"name", "narrative", "members", "budget", "sae_id", "unbind_sae",
                                     "steering_scope"}),
        "delete": (("profile_id",), {"approval_request_id"}), "import": (("definition",), {"bind_sae_id"})},
    "manage_dataset": {"update": (("dataset_id",), {"name", "tokenization_filter_enabled", "tokenization_filter_mode",
                                                   "tokenization_junk_ratio_threshold"}),
                       "delete": (("dataset_id",), {"acknowledge_permanent"})},
    "manage_tokenization": {
        "create": (("dataset_id", "model_id"), {"max_length", "stride", "padding", "truncation", "add_special_tokens",
                                                "return_attention_mask", "enable_cleaning",
                                                "tokenization_filter_enabled", "tokenization_filter_mode",
                                                "tokenization_junk_ratio_threshold", "remove_all_punctuation",
                                                "custom_filter_chars", "text_column", "chat_format", "pack_sequences",
                                                "shuffle", "shuffle_seed"}),
        "preview": (("tokenizer_name", "text"), {"max_length", "padding", "truncation", "add_special_tokens",
                                                  "return_attention_mask"}),
        "cancel": (("dataset_id", "tokenization_id"), set()),
        "delete": (("dataset_id", "tokenization_id"), {"acknowledge_permanent"})},
    **{t: {"create": (("template",), set()), "update": (("template_id", "template"), set()),
           "delete": (("template_id",), {"acknowledge_permanent"}), "favorite": (("template_id",), set()),
           "import": (("import_document",), {"overwrite_duplicates"}), "export": ((), {"template_ids"}),
           **({"duplicate": (("template_id",), set())} if t == "manage_prompt_template" else {})}
       for t in ("manage_extraction_template", "manage_prompt_template", "manage_training_template")},
    "manage_labeling_prompt_template": {
        "create": (("template",), set()), "update": (("template_id", "template"), set()),
        "delete": (("template_id",), {"acknowledge_permanent"}), "import": (("import_document",), {"overwrite_duplicates"}),
        "export": ((), {"template_ids"}), "clone": (("template_id",), {"new_name"}), "set_default": (("template_id",), set())},
}
PW3B_FAMILIES = frozenset(PW3B_SPECS_AS_WRITTEN)


def test_the_derived_specs_are_the_ones_pw3b_wrote():
    """Every PW3b tool's `family.check` takes exactly the arguments it took before the merge (behaviour unchanged).
    Control (record): an optional argument dropped from a row → red."""
    from src.mcp_server.tool_classes import action_specs

    for tool, want in PW3B_SPECS_AS_WRITTEN.items():
        got = {a: (s.required, set(s.optional)) for a, s in action_specs(tool).items()}
        assert got == want, tool


def test_the_gated_rows_name_the_actions_their_routes_file():
    from src.api.v1.endpoints.mcp_approvals import REST_GATED_ACTIONS
    from src.mcp_server.tool_classes import ACTION_CLASSES

    rows = [r for n in PW3B_FAMILIES for r in ACTION_CLASSES[n].values()]
    filed = {r.approval_action for r in rows if r.approval_action}
    assert filed == {"delete_cluster_profile", "set_checkpoint_prune_policy"}
    assert filed <= REST_GATED_ACTIONS
    assert all(r.gate in (1, 2) for r in rows if r.approval_action)


def test_the_contract_lists_every_family_action_with_its_class():
    """One contract table for every family tool (ENH-015 item A): PW3b's actions are rows of "Family tools: one row per
    action", and the second table ("Family tool actions") is gone."""
    from src.mcp_server.contract import contract_path
    from src.mcp_server.tool_classes import ACTION_CLASSES

    text = contract_path().read_text(encoding="utf-8")
    assert "## Family tool actions" not in text and "## Family tools: one row per action" in text
    for name in PW3B_FAMILIES:
        for action, row in ACTION_CLASSES[name].items():
            kind = {"read": "R", "write": "W", "destructive": "D"}[row.kind]
            assert f"| `{name}` | `action={action}` | `{row.route.replace('{}', '{…}')}` | {kind} | {row.gate} " \
                in text, (name, action)
