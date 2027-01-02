"""
REACHABILITY for the J-space MCP tools (BR-027).

    A capability is not shipped until a test FAILS when its wiring is removed.

This file was written BEFORE the tools, per the FTID's own ordering, because
the alternative has already happened here: 16 `millm_circuit_*` tools shipped  (p9: keep, dated lesson: the tools' names then)
fully implemented, unit-tested and documented in the contract while registered
with nothing, and every test passed by importing the module directly.

The three shapes from `test_reachability.py`, because each catches what the
others cannot:

  1. REGISTRY   — the category is in the maps that make it selectable
  2. BUILT SERVER — the REAL `build_server()` exposes the tools
  3. CALLER    — each tool issues its documented method and path, with the
                 PAYLOAD and the CALL COUNT asserted; "was called" passes
                 against a call sending the wrong arguments

MUTATION CONTROLS (each must turn this file red):
  * remove `jlens` from CATEGORY_MODULES        -> registry + built server fail
  * remove `jlens` from VALID_CATEGORIES        -> "selectable" fails
  * remove `jlens` from DEFAULT_CATEGORIES      -> "on by default" fails
  * drop a @mcp.tool() decorator                -> built server fails
  * send the wrong path or drop a parameter     -> caller fails
"""

import asyncio

import pytest

from src.mcp_server.config import DEFAULT_CATEGORIES, VALID_CATEGORIES
from src.mcp_server.tools import CATEGORY_MODULES

EXPECTED_TOOLS = {
    # Acquisition, asserted BEFORE the tools were written. An agent that can fit
    # a lens but cannot adopt a published one has to spend a GPU hour to get
    # what is already downloadable.
    "acquire_jlens_artifact",
    "preview_jlens_repo",
    # The other half of the round trip, asserted before it was written.
    "publish_jlens_artifact",
    # The evidence read surface and the recovery action. Both were added with
    # this assertion, not after it — the harness refusing an unasserted tool is
    # the guard working, not an obstacle to route around.
    "get_jlens_interventions",
    "restore_jlens_artifact",
    # The only way to stop a fit. Asserted here BEFORE the tool shipped, for the
    # same reason the note above gives: the harness refusing an unasserted tool
    # is the guard working. Cancellation is cooperative because the GPU worker
    # is --pool=solo and Celery's revoke(terminate=True) is silently inert
    # against it, so an unreachable cancel tool would leave a 34-hour fit with
    # no stop at all.
    "cancel_jlens_task",
    "list_jlens_artifacts",
    "validate_jlens_artifact",
    "jlens_readout",
    "fit_jlens_artifact",
    "get_jlens_band_report",
    "get_jlens_gate",
    "get_jlens_readout",
    "annotate_jlens_feature",
    "create_jlens_watchlist",
    "jlens_cost_estimate",
    "get_jlens_replication_report",
    "compute_jlens_band_report",
    "record_jlens_gate",
    # Gap G-M (2026-12-19): an acquired lens's weights identity, waiting for the operator.
    "record_jlens_identity",
    "run_jlens_intervention",
    # 022 task 6.3 (2026-10-16): sparse decomposition by gradient pursuit.
    "jlens_decompose",
    "get_jlens_decomposition",
    # 024 tasks 4.4/4.5 (2026-10-16): the bounded sweep and the disagreement queue.
    "start_jlens_annotation_sweep",
    "list_jlens_disagreements",
    # 027 task 4.3 (2026-10-16): the template lens.
    "build_jlens_template_lens",
    "get_jlens_template_lens",
    # 024 task 4.2 (2026-10-16): attention Q/K/V/O per head.
    "jlens_attention_readout",
    # 2026-10-19 (MCP gap closure): probe mode, the token check, staged re-validation and the
    # two document tools. Payload-asserted in test_reachability.py EXPECTED_CALLS.
    "jlens_probe",
    "get_jlens_probe",
    "jlens_token_check",
    "revalidate_jlens_artifact",
    "get_jlens_artifact_document",
    "validate_jlens_document",
    # 050 P4 4.4: the override tools; payload and call count asserted in test_jlens_override_tools.py.
    "request_jlens_override",
    "revoke_jlens_override",
    "list_jlens_overrides",
    # 051 task 2.3 (2026-12-10): the publication record.
    "list_jlens_publications",
    # 050 P5 5.6: the replication run and its reports; payload and call count asserted in
    # test_jlens_replication_runs.py on the deployed registry.
    "start_jlens_replication_run",
    # 052: the overlap check and miDataworks' J-Lens shelf; payload and call count asserted in
    # test_jlens_overlap_routes.py on the deployed registry.
    "run_jlens_overlap_check",
    "list_jlens_overlap_checks",
    "list_midataworks_jlens_sets",
    "get_midataworks_jlens_set",
    "list_jlens_replication_reports",
    # ENH-016 053 (operator, 2026-12-10): layer-group parts and their CPU merge; payload and call count asserted in
    # test_jlens_merge_parts.py on the live registry.
    "list_jlens_fit_parts",
    "merge_jlens_parts",
    # Part C gap 5 (2026-12-13): callers asserted in test_jlens_lens_compare.py.
    "compare_jlens_lenses",
    "get_jlens_lens_comparison",
    # ENH-016 B3 (2026-12-12): pass@k over the vendored six and its read; payload and call count asserted in
    # test_jlens_pass_at_k.py on the deployed registry.
    "start_jlens_pass_at_k",
    "get_jlens_pass_at_k",
    # ENH-016 B5 (2026-12-12): make a `<model-slug>@<variant>` lens the default; payload and call count asserted in
    # test_jlens_multi_lens_slots.py on the deployed registry.
    "set_default_jlens",
    # ENH-016 051-B (2026-12-12): the handoff export and its reads; payload and call count asserted in
    # test_jlens_handoff_reachable.py on the deployed registry.
    "export_jlens_handoff",
    "list_jlens_handoffs",
    "get_jlens_handoff",
    # Acceptance 2026-12-18 G1/G2: payload and call count asserted in test_miserver_jlens_send.py.
    "send_jlens_handoff_to_miserver",
    # J-Lens write scope (2026-12-19): payload and call count asserted in test_miserver_jlens_send.py.
    "set_sent_jlens_profile_scope",
    # Demo gaps (2026-12-19): payload and call count asserted in test_miserver_jlens_send.py and
    # test_jlens_intervention_prompts.py.
    "rename_sent_jlens_profile",
    "get_jlens_intervention_prompts",
    # Gap G-J (2026-12-19): payload and call count asserted in test_jlens_gaps_ij_1219.py and test_reachability.py.
    "get_jlens_intervention_record",
    "delete_jlens_intervention_prompts",
    # Hub profiles (2026-12-18): payload and call count asserted in test_jlens_hub_documents_reachable.py.
    "publish_jlens_handoff_to_hub",
    "list_jlens_hub_documents_publications",
    # ENH-016 053: the measured-fit list and the consumer checks; path, payload and call count asserted on the live
    # registry in test_jlens_fit_measure_only.py and test_jlens_consumer_checks.py.
    "list_jlens_fit_measurements",
    "run_jlens_consumer_checks",
    # 053 D-053-A (2026-12-14): an automatic grouped fit's parent and groups; path and call count asserted in
    # test_jlens_fit_groups.py on the live registry.
    "get_jlens_fit_groups",
    # 054 (2026-12-12): watchlists, calibration, swap demos, judge import; payload and call count asserted in
    # test_jlens_054_wiring.py on the deployed registry.
    "list_jlens_watchlists",
    "get_jlens_watchlist",
    "new_jlens_watchlist_version",
    "calibrate_jlens_watchlist",
    "save_jlens_swap_demo",
    "list_jlens_swap_demos",
    "run_jlens_swap_demo",
    "import_jlens_annotation_labels",
    # debt B item 1: payload and call count asserted on the deployed registry in
    # test_jlens_annotation_verdict_removal.py.
    "remove_jlens_annotation_verdicts",
    # ENH-016 055: the price check, the corpus band and the steering comparison; payload and call count asserted on the
    # deployed registry in test_jlens_price_check.py, test_jlens_corpus_band.py and test_jlens_steering_comparison.py.
    "jlens_price_check",
    "measure_jlens_corpus_band",
    "list_jlens_corpus_bands",
    "run_jlens_steering_comparison",
    "get_jlens_steering_comparison",
    "list_jlens_steering_comparisons",
    "propose_jlens_steering_concepts",
}


# ── Shape 1: registry ──────────────────────────────────────────────────────


class TestRegistry:
    def test_the_category_is_in_the_module_registry(self):
        assert "jlens" in CATEGORY_MODULES
        assert CATEGORY_MODULES["jlens"], "registered with no modules"

    def test_the_category_is_selectable(self):
        """Absent here, MCP_TOOL_CATEGORIES=jlens raises instead of enabling."""
        assert "jlens" in VALID_CATEGORIES

    def test_it_is_on_by_default(self):
        """J-space readout is a first-class analysis surface, not an opt-in.

        Unlike the miserver_* categories — which need a second product running —
        these tools talk only to miWorkbench's own API, so gating them behind
        explicit opt-in would make the capability unreachable for every agent
        that does not know to ask for it.
        """
        assert "jlens" in {c.strip() for c in DEFAULT_CATEGORIES.split(",")}

    def test_the_module_exposes_register(self):
        for module in CATEGORY_MODULES["jlens"]:
            assert hasattr(module, "register")


# ── Shape 2: built server ──────────────────────────────────────────────────


class TestBuiltServer:
    """The REAL build_server(), not a hand-called register().

    Calling register() directly proves the module works and says nothing about
    whether anything calls it — which is exactly the defect that shipped.
    """

    def _build(self, categories: str, monkeypatch):
        from src.mcp_server.config import MCPSettings
        from src.mcp_server.server import build_server

        monkeypatch.setenv("MISERVER_API_URL", "http://millm.test")
        settings = MCPSettings(tool_categories=categories, allow_anonymous=True)
        mcp, _client = build_server(settings, stdio=True)
        return {t.name for t in asyncio.run(mcp.list_tools())}

    def test_build_server_exposes_every_jlens_tool(self, monkeypatch):
        names = self._build("jlens", monkeypatch)
        for expected in EXPECTED_TOOLS:
            assert expected in names, (
                f"{expected} is not reachable from build_server() — "
                "registration exists but nothing reaches it"
            )

    def test_the_tools_are_absent_when_the_category_is_not_enabled(self, monkeypatch):
        """Specificity: without this, the test above proves nothing about wiring."""
        names = self._build("read", monkeypatch)
        assert not (EXPECTED_TOOLS & names)

    def test_the_default_configuration_reaches_them(self, monkeypatch):
        names = self._build(DEFAULT_CATEGORIES, monkeypatch)
        assert EXPECTED_TOOLS <= names


# ── Shape 3: caller ────────────────────────────────────────────────────────


class TestCaller:
    """Each tool issues its documented call, with payload AND call count."""

    def _tools(self):
        from mcp.server.mcpserver import MCPServer

        from src.mcp_server.config import MCPSettings
        from src.mcp_server.tools import jlens
        from tests.support.mcp_drive import recorded_workbench

        mcp = MCPServer("test")
        client, _backend = recorded_workbench()  # 046 FTASKS 7.5: the REAL client over contract-shaped route fakes
        jlens.register(mcp, client, MCPSettings(allow_anonymous=True))
        from src.mcp_server.tools import jlens_records  # 054: the same "jlens" category, its own module

        jlens_records.register(mcp, client, MCPSettings(allow_anonymous=True))

        registered = asyncio.run(mcp.list_tools())
        return mcp, client, {t.name for t in registered}

    def test_list_issues_a_GET_to_the_artifacts_path(self):
        mcp, client, names = self._tools()
        assert "list_jlens_artifacts" in names

        asyncio.run(mcp.call_tool("list_jlens_artifacts", {}))

        assert client.get.await_count == 1, "the tool made no call, or made several"
        assert client.get.await_args.args[0] == "/jlens/artifacts"
        assert client.post.await_count == 0

    def test_validate_issues_a_POST_carrying_every_dimension(self):
        """PAYLOAD, not just "was called".

        Dropping n_vocab still calls the endpoint and still returns a verdict —
        one whose envelope bound was derived from the wrong model, which passes
        on one model while missing a real materialisation on another.
        """
        mcp, client, names = self._tools()
        assert "validate_jlens_artifact" in names

        asyncio.run(
            mcp.call_tool(
                "validate_jlens_artifact",
                {"slug": "gemma-2-2b-it", "d_model": 2304, "n_layers": 26, "n_vocab": 256000},
            )
        )

        assert client.post.await_count == 1
        assert client.post.await_args.args[0] == "/jlens/artifacts/gemma-2-2b-it/validate"
        assert client.post.await_args.kwargs == {
            "d_model": 2304,
            "n_layers": 26,
            "n_vocab": 256000,
        }

    def test_readout_issues_a_POST_with_the_prompt_and_model(self):
        mcp, client, names = self._tools()
        assert "jlens_readout" in names

        asyncio.run(
            mcp.call_tool(
                "jlens_readout",
                {"model_id": "m_abc", "prompt": "The capital of France is"},
            )
        )

        assert client.post.await_count == 1
        assert client.post.await_args.args[0] == "/jlens/readout"
        body = client.post.await_args.kwargs["json_body"]
        assert body["model_id"] == "m_abc"
        assert body["prompt"] == "The capital of France is"
        # No artifact_id and no types: the logit lens is the default and needs
        # neither. Sending JACOBIAN_LENS by default would 422 every call.
        assert "artifact_id" not in body
        assert "types" not in body
        # Sent explicitly, False included, so the request says what it asked for.
        assert body["unload_after"] is False

    def test_readout_sends_the_choice_to_unload_the_model(self):
        """MUTATION CONTROL U6: the tool stops sending `unload_after` -> this fails."""
        mcp, client, _names = self._tools()

        asyncio.run(
            mcp.call_tool(
                "jlens_readout",
                {"model_id": "m_abc", "prompt": "hello", "unload_after": True},
            )
        )

        assert client.post.await_count == 1
        assert client.post.await_args.kwargs["json_body"]["unload_after"] is True

    def test_fit_issues_a_POST_carrying_the_corpus_name(self):
        """The corpus is part of the recipe (BR-007).

        Dropping it still queues a fit and still produces an artifact — one
        whose provenance says nothing about what it was fitted on.
        """
        mcp, client, names = self._tools()
        assert "fit_jlens_artifact" in names

        asyncio.run(
            mcp.call_tool(
                "fit_jlens_artifact",
                {"model_id": "m_abc", "prompts": ["a", "b"], "corpus_name": "wikitext-103"},
            )
        )

        assert client.post.await_count == 1
        assert client.post.await_args.args[0] == "/jlens/fit"
        body = client.post.await_args.kwargs["json_body"]
        assert body["corpus_name"] == "wikitext-103"
        assert body["prompts"] == ["a", "b"]

    def test_fit_sends_the_reference_recipe_and_the_default_corpus(self):
        """ENH-016 B4: no prompts -> the default corpus's draw fields; the positions, cap and stop rule travel."""
        mcp, client, names = self._tools()
        asyncio.run(mcp.call_tool("fit_jlens_artifact", {
            "model_id": "m_abc", "n_prompts": 1000, "corpus_offset": 5, "skip_first_positions": 16,
            "max_seq_len": 128, "stop_rule": "fixed_count", "stop_window": 2, "max_prompts": 200,
            "convergence_delta": 0.002,
        }))
        assert client.post.await_count == 1
        body = client.post.await_args.kwargs["json_body"]
        assert "prompts" not in body
        assert (body["n_prompts"], body["corpus_offset"], body["skip_first_positions"], body["max_seq_len"],
                body["stop_rule"], body["stop_window"], body["max_prompts"], body["convergence_delta"]) == (
            1000, 5, 16, 128, "fixed_count", 2, 200, 0.002)

    def test_band_report_and_gate_issue_GETs_to_their_own_paths(self):
        """Two tools, two paths. A shared path would return one for the other."""
        mcp, client, names = self._tools()

        asyncio.run(mcp.call_tool("get_jlens_band_report", {"slug": "m"}))
        assert client.get.await_args.args[0] == "/jlens/artifacts/m/band-report"

        asyncio.run(mcp.call_tool("get_jlens_gate", {"slug": "m"}))
        assert client.get.await_args.args[0] == "/jlens/artifacts/m/gate"
        assert client.get.await_count == 2

    def test_polling_the_readout_hits_the_task_path(self):
        """The readout is queue-and-poll; a tool that only POSTs never sees a result."""
        mcp, client, names = self._tools()
        asyncio.run(mcp.call_tool("get_jlens_readout", {"task_id": "t-1"}))
        assert client.get.await_count == 1
        assert client.get.await_args.args[0] == "/jlens/readout/t-1"

    def test_annotation_sends_the_direction_and_the_label_it_is_compared_to(self):
        """Both, or the disagreement score is silently absent.

        The label is what the readout is compared AGAINST — dropping it still
        annotates, and still returns, with no disagreement computed and nothing
        saying why.
        """
        mcp, client, names = self._tools()
        asyncio.run(
            mcp.call_tool(
                "annotate_jlens_feature",
                {
                    "model_id": "m_a",
                    "sae_id": "sae_1",
                    "feature_id": "f7",
                    "layer": 6,
                    "direction": [0.1, 0.2],
                    "label_tokens": ["spider"],
                },
            )
        )
        assert client.post.await_count == 1
        assert client.post.await_args.args[0] == "/jlens/annotate"
        body = client.post.await_args.kwargs["json_body"]
        assert body["direction"] == [0.1, 0.2]
        assert body["label_tokens"] == ["spider"]

    def test_the_watchlist_tool_sends_its_scoring_definition(self):
        """Without it the server refuses — and it should, so the tool must send it."""
        mcp, client, names = self._tools()
        asyncio.run(
            mcp.call_tool(
                "create_jlens_watchlist",
                {
                    "name": "w",
                    "artifact_ref": "gpt2",
                    "scoring_definition": "eval mean minus control mean",
                    "concepts": [{"token": "evaluation", "threshold": 0.5}],
                },
            )
        )
        body = client.post.await_args.kwargs["json_body"]
        assert body["scoring_definition"]
        assert body["artifact_ref"] == "gpt2"

    def test_the_cost_estimate_tool_sends_the_dimensions_it_scales_on(self):
        """An estimate computed from defaults is not about the caller's run."""
        mcp, client, names = self._tools()
        asyncio.run(
            mcp.call_tool(
                "jlens_cost_estimate",
                {
                    "operation": "artifact_construction",
                    "d_model": 2048,
                    "n_layers": 16,
                    "n_prompts": 1000,
                    "weights_bytes": 4_000_000_000,
                    # 050 FR-050.30: the depth and the shape the fitter's own bound needs.
                    "layers_to_target": 12,
                    "intermediate": 8192,
                    "heads": 16,
                },
            )
        )
        assert client.get.await_args.args[0] == "/jlens/cost-estimate"
        params = client.get.await_args.kwargs
        assert client.get.await_count == 1
        assert params["operation"] == "artifact_construction"
        assert params["d_model"] == 2048
        assert params["n_prompts"] == 1000
        assert params["weights_bytes"] == 4_000_000_000
        assert (params["layers_to_target"], params["intermediate"], params["heads"]) == (12, 8192, 16)

    def test_the_band_report_tool_sends_the_seed_it_was_given(self):
        """The control seed must survive the trip.

        The autocorrelation null is drawn from it, so a report whose control
        cannot be reproduced is not evidence — and a tool that quietly
        substituted its own default would produce exactly that.
        """
        mcp, client, _names = self._tools()
        asyncio.run(
            mcp.call_tool(
                "compute_jlens_band_report",
                {
                    "model_id": "m_1",
                    "prompts": ["a", "b"],
                    "control_seed": 4242,
                    "layers": [3, 4],
                },
            )
        )
        assert client.post.await_args.args[0] == "/jlens/band-report"
        body = client.post.await_args.kwargs["json_body"]
        assert body["control_seed"] == 4242
        assert body["prompts"] == ["a", "b"]
        assert body["layers"] == [3, 4]

    def test_the_band_report_tool_cannot_supply_boundaries(self):
        """BR-002 at the agent surface too.

        An agent that could pass boundaries could port the published Sonnet-4.5
        numbers onto any model in one call. There must be no such parameter.
        """
        mcp, _client, _names = self._tools()
        tool = asyncio.run(mcp.list_tools())
        spec = next(t for t in tool if t.name == "compute_jlens_band_report")
        params = set(spec.input_schema.get("properties", {}))
        for forbidden in ("boundaries", "workspace_start", "motor_start", "bands"):
            assert forbidden not in params, (
                f"compute_jlens_band_report accepts {forbidden!r}; porting "
                "another model's bands must be impossible, not discouraged"
            )

    def test_the_gate_tool_carries_the_finding_and_its_rationale(self):
        """The inputs are FINDINGS, not scores, and a rationale is mandatory."""
        mcp, client, _names = self._tools()
        asyncio.run(
            mcp.call_tool(
                "record_jlens_gate",
                {
                    "model_id": "m_1",
                    "claim_set_replicated": False,
                    "rationale": "workspace claims did not replicate at 2B",
                },
            )
        )
        # 050 4.5 (FR-050.7): an agent's gate record goes to the route that waits for the operator.
        assert client.post.await_args.args[0] == "/jlens/gate-requests"
        body = client.post.await_args.kwargs["json_body"]
        # NO_GO must transmit exactly like GO — a gate whose negative outcome
        # cannot be recorded is not a gate.
        assert body["claim_set_replicated"] is False
        assert "did not replicate" in body["rationale"]

    def test_the_intervention_tool_always_carries_a_control(self):
        """BR-018 at the agent surface.

        An intervention without a matched control is not a weaker finding, it
        is not a finding — so the tool must transmit the control parameters on
        every call, not only when asked.
        """
        mcp, client, _names = self._tools()
        asyncio.run(
            mcp.call_tool(
                "run_jlens_intervention",
                {
                    "model_id": "m_1",
                    "prompt": "hello",
                    "primitive": "additive",
                    "layers": [5],
                    "control_seed": 77,
                    "k": 4,
                },
            )
        )
        assert client.post.await_args.args[0] == "/jlens/interventions"
        body = client.post.await_args.kwargs["json_body"]
        assert body["control_seed"] == 77
        assert body["k"] == 4, "the control size was dropped; it must be size-matched"
        assert body["primitive"] == "additive"

    def test_the_interventions_tool_reads_the_artifact_it_was_asked_about(self):
        """The record a serving runtime would fetch after pulling a lens down.

        Asserts the PATH carries the slug, not merely that a GET happened: a
        call to the wrong artifact returns somebody else's evidence, which is
        the failure this whole digest-bound design exists to prevent.
        """
        mcp, client, _names = self._tools()
        asyncio.run(
            mcp.call_tool("get_jlens_interventions", {"slug": "lfm2.5-1.2b-instruct"})
        )
        assert (
            client.get.await_args.args[0]
            == "/jlens/artifacts/lfm2.5-1.2b-instruct/interventions"
        )

    def test_the_restore_tool_POSTs_to_the_named_artifact(self):
        """A directory swap must not be reachable by a read."""
        mcp, client, _names = self._tools()
        asyncio.run(
            mcp.call_tool("restore_jlens_artifact", {"slug": "gemma-2-2b-it"})
        )
        assert (
            client.post.await_args.args[0]
            == "/jlens/artifacts/gemma-2-2b-it/restore-superseded"
        )

    def test_the_intervention_tool_can_carry_TRIALS_and_a_swap_partner(self):
        """Without these, an agent can only run n=1 and cannot swap at all.

        A single trial yields a Wilson interval spanning nearly the whole range,
        and `coordinate_swap` needs two tokens — so a tool missing `prompts` and
        `target_token` offers the agent a strictly weaker experiment than the
        API supports, silently.
        """
        mcp, client, _names = self._tools()
        asyncio.run(
            mcp.call_tool(
                "run_jlens_intervention",
                {
                    "model_id": "m_1",
                    "prompt": "hello",
                    "prompts": ["a", "b", "c"],
                    "primitive": "coordinate_swap",
                    "target_token": " cat",
                    "direction_token": " dog",
                    "layers": [5],
                    "control_seed": 77,
                },
            )
        )
        body = client.post.await_args.kwargs["json_body"]
        assert body["prompts"] == ["a", "b", "c"], "trials were dropped"
        assert body["target_token"] == " cat", "the swap partner was dropped"
        assert body["direction_token"] == " dog"

    def test_every_registered_tool_is_covered_here(self):
        """A tool added without a caller test would otherwise ship unasserted."""
        _mcp, _client, names = self._tools()
        assert names == EXPECTED_TOOLS, (
            f"tool set changed to {sorted(names)}; add a caller assertion for "
            "anything new rather than letting it ship unasserted"
        )


# ── The endpoints the tools depend on ──────────────────────────────────────


class TestRoutesExist:
    """A tool calling a route that does not exist is the same defect, moved.

    Asserted against the LIVE router rather than the module, because the
    module importing is what 16 unregistered tools also did.
    """

    def _paths(self):
        from src.api.v1.router import api_router

        paths = set()
        for route in api_router.routes:
            inner = getattr(route, "original_router", None)
            if inner is not None:
                paths.update(getattr(r, "path", "") for r in inner.routes)
            paths.add(getattr(route, "path", ""))
        return paths

    def test_every_route_a_tool_calls_is_registered(self):
        paths = self._paths()
        for expected in (
            "/jlens/artifacts",
            "/jlens/artifacts/{slug}/validate",
            "/jlens/readout",
            "/jlens/fit",
            "/jlens/artifacts/{slug}/band-report",
            "/jlens/artifacts/{slug}/gate",
            "/jlens/readout/{task_id}",
            "/jlens/annotate",
            "/jlens/watchlists",
            "/jlens/cost-estimate",
            "/jlens/artifacts/{slug}/interventions",
            "/jlens/artifacts/{slug}/restore-superseded",
            "/jlens/reports/replication",
        ):
            assert any(expected in p for p in paths), f"{expected} is not routed"

class TestTheToolSAYSWhatAnAgentCannotOtherwiseKnow:
    """A description is the only documentation an agent ever reads.

    These are not style assertions. Each names a rule an agent CANNOT infer from
    the schema and gets wrong by default — and each was wrong or absent in the
    tool while being correct in the code, which is the worst of both: the
    behaviour is right and the caller is misled about it.

    MUTATION CONTROLS:
      * revert `artifact_id` to "Act in JACOBIAN lens space" -> "provenance" fails
      * drop the four-trial threshold from `prompts`         -> "threshold" fails
      * describe `strength` as a bare "Additive scale"       -> "units" fails
    """

    @staticmethod
    def _schema(monkeypatch):
        """The LIVE tool schema, as an MCP client receives it.

        FROM `build_server`, not from the function's own annotations: what an
        agent reads is what the registered tool advertises, and this file exists
        because those two came apart once already.
        """
        from src.mcp_server.config import MCPSettings
        from src.mcp_server.server import build_server

        monkeypatch.setenv("MISERVER_API_URL", "http://millm.test")
        settings = MCPSettings(tool_categories="jlens", allow_anonymous=True)
        mcp, _client = build_server(settings, stdio=True)
        tools = {t.name: t for t in asyncio.run(mcp.list_tools())}
        tool = tools.get("run_jlens_intervention")
        assert tool is not None, sorted(tools)
        return tool.input_schema["properties"]

    def test_artifact_id_is_described_as_PROVENANCE_not_a_different_measurement(
        self, monkeypatch
    ):
        """It said "Act in JACOBIAN lens space instead of the residual stream".

        The perturbation is ALWAYS in the residual stream inside the running
        model — the worker says so itself ("RESOLVED FOR PROVENANCE AND
        VALIDATION, not for measurement"). An agent believing the old text would
        name an artifact expecting a different experiment, and would file a
        rung-2 record against a lens that played no part in it.
        """
        text = self._schema(monkeypatch)["artifact_id"]["description"]
        assert "PROVENANCE" in text
        assert "lens space instead of the residual stream" not in text

    def test_direction_token_no_longer_claims_multi_token_is_REFUSED(
        self, monkeypatch
    ):
        """It said "Multi-token strings are REFUSED rather than truncated".

        That is now the inverse of the behaviour: a split string is steered
        along the MEAN of its pieces' rows. An agent reading the old text would
        not attempt a perfectly legal intervention — and worse, would not know
        the direction it does get is not any single token's.

        MUTATION CONTROL: restore the old sentence and this fails.
        """
        text = self._schema(monkeypatch)["direction_token"]["description"]
        assert "REFUSED" not in text, text
        assert "MEAN" in text, text

    def test_target_token_states_that_only_the_FIRST_PIECE_is_scored(
        self, monkeypatch
    ):
        """The measurement changes shape for a split target, silently.

        A rank is defined over one position, so a multi-piece target is scored
        on its first piece alone. An agent that does not know this reads the
        top-1 rate as a claim about the whole word.
        """
        text = self._schema(monkeypatch)["target_token"]["description"]
        assert "FIRST piece" in text, text

    def test_artifact_id_states_the_COVERAGE_REFUSAL(self, monkeypatch):
        """Naming it now constrains which layers are legal.

        Supplying `artifact_id` credits that lens, so layers it was not fitted
        at are refused — a 400 an agent cannot predict from the old text, which
        described the field only as a provenance marker.

        MUTATION CONTROL: drop the coverage sentence and this fails.
        """
        text = self._schema(monkeypatch)["artifact_id"]["description"]
        assert "REFUSED" in text or "refused" in text, text
        assert "exploratorily" in text or "Omit it" in text, text

    def test_prompts_states_the_FOUR_TRIAL_threshold(self, monkeypatch):
        """"Tens of prompts is the useful scale" is advice. Four is arithmetic.

        Below it NO outcome separates, so an agent running one prompt gets
        `separated_from_control: false` and reads it as a fact about the
        direction. The threshold and the field that reports it both belong here.
        """
        text = self._schema(monkeypatch)["prompts"]["description"]
        assert "FOUR TRIALS" in text
        assert "separation_attainable" in text

    def test_strength_states_its_UNITS_and_where_it_is_ignored(self, monkeypatch):
        """It said "Additive scale", which is true of the old convention too.

        The direction is unit-norm now, so the number is an absolute
        displacement and comparable across tokens; it was not before. And an
        ablation and a swap ignore it entirely, which an agent sweeping strength
        over a swap has no way to discover except by getting identical results.
        """
        text = self._schema(monkeypatch)["strength"]["description"]
        assert "unit norm" in text
        assert "IGNORED" in text

    def test_layers_warns_about_REPEATS_and_the_budget(self, monkeypatch):
        text = self._schema(monkeypatch)["layers"]["description"]
        assert "DISTINCT" in text
        assert "over_layer_budget" in text


class TestCancelIssuesItsCall:
    """The task id is a PATH SEGMENT, so a tool posting to a fixed path would
    cancel nothing while looking correct. There is deliberately NO body: the
    task_queue row is the channel, because the GPU worker is --pool=solo and
    Celery's revoke(terminate=True) cannot reach a task running inside it."""

    def _tools(self):
        from mcp.server.mcpserver import MCPServer

        from src.mcp_server.config import MCPSettings
        from src.mcp_server.tools import jlens
        from tests.support.mcp_drive import recorded_workbench

        mcp = MCPServer("test")
        client, _backend = recorded_workbench()  # 046 FTASKS 7.5: the REAL client over contract-shaped route fakes
        jlens.register(mcp, client, MCPSettings(allow_anonymous=True))
        return mcp, client, {t.name for t in asyncio.run(mcp.list_tools())}

    def test_cancel_posts_the_task_id_in_the_path_with_no_body(self):
        mcp, client, names = self._tools()
        assert "cancel_jlens_task" in names

        asyncio.run(mcp.call_tool("cancel_jlens_task", {"task_id": "1e0e2fd7-abc"}))

        assert client.post.await_count == 1, "the tool made no call, or made several"
        assert client.post.await_args.args[0] == "/jlens/tasks/1e0e2fd7-abc/cancel"
        assert client.post.await_args.kwargs == {}, (
            "cancel takes no body — the row carries the request"
        )


class TestTheGpuTravelsWithEveryGpuTool:
    """An agent names the card, or takes Auto (0xcc/plans/Multi-GPU-Plan.md, Phase 1).

    `gpu` is sent on EVERY call, "auto" included. A tool that dropped it would
    still queue the job — on whatever card Auto picked — while the agent
    believed it had named one, which is the silent substitution the plan
    forbids.

    MUTATION CONTROL: stop sending `gpu` from one tool -> its two cases fail.
    """

    RTX = "GPU-247aa582-0d1b-e161-8156-983ed1fefc57"

    CALLS = {
        "fit_jlens_artifact": ("/jlens/fit", {"model_id": "m_1", "prompts": ["a", "b"]}),
        "acquire_jlens_artifact": (
            "/jlens/acquire",
            {"model_id": "m_1", "repo_id": "org/lenses", "path_in_repo": "a/lens.pt"},
        ),
        "run_jlens_intervention": (
            "/jlens/interventions",
            {
                "model_id": "m_1",
                "prompt": "hello",
                "primitive": "additive",
                "layers": [5],
                "control_seed": 77,
            },
        ),
        "compute_jlens_band_report": (
            "/jlens/band-report",
            {"model_id": "m_1", "prompts": ["a"], "control_seed": 4242},
        ),
        "jlens_readout": ("/jlens/readout", {"model_id": "m_1", "prompt": "hello"}),
    }

    @staticmethod
    def _tools():
        return TestCaller()._tools()

    @pytest.mark.parametrize("tool", sorted(CALLS))
    def test_a_named_card_is_sent(self, tool):
        mcp, client, _names = self._tools()
        path, arguments = self.CALLS[tool]

        asyncio.run(mcp.call_tool(tool, {**arguments, "gpu": self.RTX}))

        assert client.post.await_count == 1, "the tool made no call, or made several"
        assert client.post.await_args.args[0] == path
        assert client.post.await_args.kwargs["json_body"]["gpu"] == self.RTX

    @pytest.mark.parametrize("tool", sorted(CALLS))
    def test_auto_is_sent_when_no_card_is_named(self, tool):
        mcp, client, _names = self._tools()
        path, arguments = self.CALLS[tool]

        asyncio.run(mcp.call_tool(tool, dict(arguments)))

        assert client.post.await_count == 1
        assert client.post.await_args.args[0] == path
        assert client.post.await_args.kwargs["json_body"]["gpu"] == "auto"

    def test_the_parameter_says_a_named_card_is_never_swapped(self):
        """The one rule an agent cannot infer from a string-typed field."""
        mcp, _client, _names = self._tools()
        specs = {t.name: t for t in asyncio.run(mcp.list_tools())}
        for tool in self.CALLS:
            prop = specs[tool].input_schema["properties"]["gpu"]
            assert prop.get("default") == "auto", tool
            assert "never swapped" in prop["description"], tool

    #: Which tools' jobs may split a model across GPUs (multi-GPU Phase 2). The
    #: fit may not: its batched backward needs workspace a split cannot hold.
    SPLITS = {
        "jlens_readout": True,
        "run_jlens_intervention": True,
        "compute_jlens_band_report": True,
        "acquire_jlens_artifact": True,
        "fit_jlens_artifact": False,
    }

    def test_the_parameter_says_which_tools_may_split(self):
        """An agent told nothing asks a fit for "all" and learns from a failed task.

        MUTATION CONTROL: give the fit the split-capable wording -> this fails.
        """
        assert set(self.SPLITS) == set(self.CALLS), "a GPU tool is missing from SPLITS"
        mcp, _client, _names = self._tools()
        specs = {t.name: t for t in asyncio.run(mcp.list_tools())}
        for tool, splits in self.SPLITS.items():
            description = specs[tool].input_schema["properties"]["gpu"]["description"]
            if splits:
                assert '"all" splits' in description, tool
                assert "gpu_uuids" in description, tool
            else:
                assert "ONE card" in description, tool
                assert '"all" splits' not in description, tool
