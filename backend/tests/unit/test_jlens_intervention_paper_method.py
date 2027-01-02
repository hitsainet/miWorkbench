"""
ENH-016 B1: the J-lens intervention follows the published method.

'Verbalizable Representations Form a Global Workspace' (Anthropic, 2026):
  (a) directions are lens vectors v_t = J_l^T u_t per layer, not raw W_U rows;
  (b) a swap is the pseudoinverse exchange c = V^+ h, h' = h + V(sigma(c) - c);
  (c) it acts at ALL token positions by default;
  (d) it acts across the lens's workspace band.
Plus: the control stays norm-matched under every basis/primitive, and every
batch row is perturbed, not row 0.

MUTATION CONTROLS: recorded in 0xcc/reviews/enh016_b1_controls_2026-12-12.md.
"""

import asyncio
import types
from contextlib import contextmanager
from unittest.mock import patch

import pytest
import torch

from src.services import jlens_intervention as ji
from src.services.jlens_readout_service import JacobianTransport

from tests.unit.test_jlens_intervention_task import (  # the task harness, reused
    D_MODEL,
    VOCAB,
    _Layer,
    _Model,
    _Tok,
    _patched,
    _service_stub,
)


# ── (b) the pseudoinverse exchange ───────────────────────────────────────────


def _non_orthogonal_pair(d=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(d, generator=g)
    b = 0.7 * a / a.norm() + 0.3 * torch.randn(d, generator=g)
    return a, b


class TestThePseudoinverseExchangeIsExact:
    def test_coordinates_swap_exactly_on_a_NON_ORTHOGONAL_pair(self):
        a, b = _non_orthogonal_pair()
        ua, ub = a / a.norm(), b / b.norm()
        assert 0.5 < float(ua @ ub) < 0.99, "precondition: a strongly non-orthogonal pair"
        h = torch.randn(5, 8, generator=torch.Generator().manual_seed(3))

        out = ji.apply_coordinate_swap(h, a, b)

        V = torch.stack([ua, ub], dim=1)
        P = torch.linalg.pinv(V)
        c, c2 = h @ P.T, out @ P.T
        assert torch.allclose(c2, c.flip(-1), atol=1e-5), "the two coordinates were not exchanged"

    def test_the_orthogonal_complement_is_UNCHANGED(self):
        a, b = _non_orthogonal_pair(seed=1)
        h = torch.randn(4, 8, generator=torch.Generator().manual_seed(4))
        out = ji.apply_coordinate_swap(h, a, b)
        V = torch.stack([a / a.norm(), b / b.norm()], dim=1)
        perp = torch.eye(8) - V @ torch.linalg.pinv(V)
        assert torch.allclose(h @ perp.T, out @ perp.T, atol=1e-5)

    def test_near_parallel_pairs_are_still_refused(self):
        a = torch.randn(8)
        with pytest.raises(ji.DirectionsTooSimilar):
            ji.apply_coordinate_swap(torch.randn(8), a, a * 3 + 1e-6)


# ── (a) the basis ────────────────────────────────────────────────────────────


class TestTheBasis:
    def test_jacobian_pullback_is_J_transpose_u_normalised_with_scales(self):
        torch.manual_seed(0)
        W_U = torch.randn(VOCAB, D_MODEL)
        J = {0: torch.randn(D_MODEL, D_MODEL), 1: torch.randn(D_MODEL, D_MODEL)}
        transport = JacobianTransport(J, scales={0: 4.0, 1: 0.5})
        ids = [2, 5]
        u = W_U[ids].mean(dim=0)
        for L in (0, 1):
            got = ji.token_direction(W_U, ids, "jacobian_pullback", L, transport)
            want = J[L].T @ u
            assert torch.allclose(got, want / want.norm(), atol=1e-5)
        # Per layer: the two differ.
        assert not torch.allclose(
            ji.token_direction(W_U, ids, "jacobian_pullback", 0, transport),
            ji.token_direction(W_U, ids, "jacobian_pullback", 1, transport),
        )

    def test_unembedding_is_the_mean_row_normalised(self):
        W_U = torch.randn(VOCAB, D_MODEL)
        got = ji.token_direction(W_U, [1, 3], "unembedding", 0)
        u = W_U[[1, 3]].mean(dim=0)
        assert torch.allclose(got, u / u.norm(), atol=1e-6)

    def test_pullback_without_a_lens_is_refused(self):
        with pytest.raises(ValueError):
            ji.token_direction(torch.randn(VOCAB, D_MODEL), [1], "jacobian_pullback", 0, None)


# ── task harness pieces ──────────────────────────────────────────────────────


class _Recorder(_Layer):
    """Records its INPUT: what the previous layer's hooks left behind."""

    def __init__(self):
        super().__init__()
        self.seen = []

    def forward(self, x):
        self.seen.append(x.detach().clone())
        return x


class _BatchModel(_Model):
    """Runs every prompt as TWO batch rows, so a row-0-only hook is visible."""

    def __call__(self, input_ids=None):
        self.calls += 1
        h = self.embed[input_ids.repeat(2, 1)]
        h[1] = h[1] * 1.5  # the rows differ
        for layer in self.layers:
            h = layer(h)
        return types.SimpleNamespace(logits=h @ self.w_u.T)


class _BosTok(_Tok):
    """Prepends a special BOS (id 0) and reports it in the special-tokens mask."""

    def __call__(self, text, return_tensors=None, return_special_tokens_mask=False):
        ids = [0] + [(ord(c) % (VOCAB - 1)) + 1 for c in text[:4]]
        out = {"input_ids": torch.tensor([ids], dtype=torch.long)}
        if return_special_tokens_mask:
            out["special_tokens_mask"] = [[1] + [0] * (len(ids) - 1)]
        return out


def _run_task(tok=None, model_cls=_Model, transport=None, extra_patches=(), **overrides):
    from src.workers.jlens_intervention_tasks import run_intervention_task

    tok = tok or _Tok()
    service = _service_stub(tok)
    recorder = _Recorder()
    layers = [_Layer(), recorder]
    kwargs = dict(model_id="m_1", prompt="abcd", primitive="additive", layers=[0],
                  direction_token="Paris", strength=5.0, k=2, control_seed=7)
    kwargs.update(overrides)
    with patch("tests.unit.test_jlens_intervention_task._Model", model_cls), \
            _patched(service, layers):
        patches = [patch("src.api.v1.endpoints.jlens._jacobian_transport", return_value=transport)] \
            if transport is not None else []
        with _stack(patches + list(extra_patches)):
            out = run_intervention_task.run(**kwargs)
    return out, recorder, service


@contextmanager
def _stack(cms):
    from contextlib import ExitStack

    with ExitStack() as st:
        for cm in cms:
            st.enter_context(cm)
        yield


def _assert_measured_positions_conform(value):
    import json
    from pathlib import Path

    import jsonschema
    from pydantic import TypeAdapter

    from src.schemas.jlens_handoff import Evidence

    TypeAdapter(Evidence.model_fields["measured_positions"].annotation).validate_python(value)
    doc = json.loads((Path(__file__).resolve().parents[3] / "docs/schemas/miworkbench-jlens-handoff-v1.json").read_text())
    defs = doc.get("$defs") or doc.get("definitions")
    sub = defs["Evidence"]["properties"]["measured_positions"]
    jsonschema.validate(value, {**sub, "$defs": defs})


def test_measured_positions_contract_refuses_the_old_word():
    """Negative control in-suite: the pre-train value "last" is refused by the contract."""
    with pytest.raises(Exception):
        _assert_measured_positions_conform("last")
    _assert_measured_positions_conform(ji.MEASURED_POSITIONS)


def _arms(recorder):
    """The recorder sees baseline, intervened, control per trial, in that order."""
    return recorder.seen[0::3], recorder.seen[1::3], recorder.seen[2::3]


def _moved_positions(a, b):
    """Per batch row, the positions where the two hidden states differ."""
    diff = (a - b).abs().sum(-1) > 1e-6  # [batch, n]
    return [sorted(torch.nonzero(row).flatten().tolist()) for row in diff]


# ── (c) positions ────────────────────────────────────────────────────────────


class TestPositions:
    @pytest.mark.parametrize(
        "spec,expected",
        [(None, [0, 1, 2, 3, 4]), ("all", [0, 1, 2, 3, 4]), ("prompt", [1, 2, 3, 4]),
         ("last", [4]), ([1, -1], [1, 4])],
    )
    def test_exactly_those_positions_in_EVERY_batch_row(self, spec, expected):
        kw = {} if spec is None else {"positions": spec}
        out, rec, _ = _run_task(tok=_BosTok(), model_cls=_BatchModel, **kw)
        base, intervened, control = _arms(rec)
        assert base[0].shape[0] == 2, "precondition: two batch rows"
        assert _moved_positions(intervened[0], base[0]) == [expected, expected]
        assert _moved_positions(control[0], base[0]) == [expected, expected]
        assert out["positions_skipped"] == 0
        assert out["parameters"]["measured_positions"] == "last-per-prompt"
        # THE CONTRACT, not the literal: the value must validate as the handoff
        # Evidence field (and against the committed JSON schema), so a profile
        # built from this record is accepted by miServer.
        _assert_measured_positions_conform(out["parameters"]["measured_positions"])

    def test_resolve_positions_unit(self):
        assert ji.resolve_positions("all", 3) == [0, 1, 2]
        assert ji.resolve_positions("prompt", 3, [1, 0, 0]) == [1, 2]
        assert ji.resolve_positions([-2], 3) == [1]
        with pytest.raises(ValueError):
            ji.resolve_positions([5], 3)
        with pytest.raises(ValueError):
            ji.resolve_positions("everywhere", 3)


# ── (a) wiring: the task applies J^T u, not W_U rows ─────────────────────────


def _toy_transport():
    torch.manual_seed(1)
    J = {0: torch.randn(D_MODEL, D_MODEL), 1: torch.randn(D_MODEL, D_MODEL)}
    t = JacobianTransport(J, scales={0: 3.0, 1: 1.0})
    t.lens_type = "JACOBIAN_LENS"
    return t, J


class TestTheClampFollowsTheBasis:
    """ENH-016 train fix b: a jacobian_pullback run holds pullback coordinates, at fitted layers only."""

    def test_a_clamp_layer_the_lens_does_not_cover_is_refused(self):
        torch.manual_seed(2)
        t = JacobianTransport({1: torch.randn(D_MODEL, D_MODEL)}, scales={1: 1.0})
        t.lens_type = "JACOBIAN_LENS"
        with pytest.raises(ValueError, match=r"clamp_layers \[0\] are not fitted"):
            _run_task(transport=t, artifact_id="model", layers=[1], prompts=["abcd"],
                      clamp_tokens=["Paris"], clamp_layers=[0])

    def test_a_pullback_clamp_records_its_basis(self):
        transport, _J = _toy_transport()
        with patch("src.services.jlens_artifact_service.JLensArtifactService.record_intervention_result"):
            out, _r, _s = _run_task(transport=transport, artifact_id="model", layers=[0], prompts=["abcd"],
                                    clamp_tokens=["Paris"], clamp_layers=[1])
        assert out["parameters"]["clamp"]["basis"] == "jacobian_pullback"


class TestTheTaskAppliesTheLensVector:
    def test_with_an_artifact_the_applied_direction_is_J_T_u(self):
        """MUTATION CONTROL: revert the basis selection to W_U rows -> fails."""
        transport, J = _toy_transport()
        seen = []
        real = ji.apply_additive

        def spy(h, v, s):
            seen.append(v.detach().clone().cpu())
            return real(h, v, s)

        with patch.object(ji, "apply_additive", spy), \
                patch("src.services.jlens_artifact_service.JLensArtifactService.record_intervention_result"):
            out, _rec, svc = _run_task(transport=transport, artifact_id="model", layers=[0, 1],
                                       prompts=["abcd"])
        u = svc.W_U[[3]].mean(dim=0)  # "Paris" -> id 3
        want = {L: (J[L].T @ u) / (J[L].T @ u).norm() for L in (0, 1)}
        # Intervened arm then control arm (which computes the displacement), each L0 then L1.
        assert len(seen) == 6, f"{len(seen)} applications; expected 3 arms (two control seeds) x 2 layers"
        for got, L in zip(seen, [0, 1, 0, 1]):
            assert torch.allclose(got, want[L], atol=1e-5), f"layer {L} did not get J_l^T u"
        assert out["parameters"]["direction_basis"] == "jacobian_pullback"

    def test_the_swap_PARTNER_is_in_the_same_basis(self):
        """MUTATION CONTROL: build the partner from W_U rows -> fails."""
        transport, J = _toy_transport()
        seen = []
        real = ji.apply_coordinate_swap

        def spy(h, a, b):
            seen.append((a.detach().clone().cpu(), b.detach().clone().cpu()))
            return real(h, a, b)

        with patch.object(ji, "apply_coordinate_swap", spy), \
                patch("src.services.jlens_artifact_service.JLensArtifactService.record_intervention_result"):
            _out, _r, svc = _run_task(transport=transport, artifact_id="model", primitive="coordinate_swap",
                                      target_token="dog", layers=[1], prompts=["abcd"])
        u_from, u_to = svc.W_U[3], svc.W_U[2]  # "Paris" -> 3, "dog" -> 2
        want_a = J[1].T @ u_from
        want_b = J[1].T @ u_to
        assert seen
        for a, b in seen:
            assert torch.allclose(a, want_a / want_a.norm(), atol=1e-5)
            assert torch.allclose(b, want_b / want_b.norm(), atol=1e-5)

    def test_without_an_artifact_the_default_is_the_unembedding(self):
        seen = []
        real = ji.apply_additive

        def spy(h, v, s):
            seen.append(v.detach().clone().cpu())
            return real(h, v, s)

        with patch.object(ji, "apply_additive", spy):
            out, _rec, svc = _run_task()
        u = svc.W_U[3]
        assert torch.allclose(seen[0], u / u.norm(), atol=1e-6)
        assert out["parameters"]["direction_basis"] == "unembedding"

    def test_pullback_without_artifact_is_refused(self):
        with pytest.raises(ValueError, match="jacobian_pullback"):
            _run_task(direction_basis="jacobian_pullback")

    def test_swap_records_the_pseudoinverse_formula(self):
        transport, _J = _toy_transport()
        filed = []

        def record(_self, _repo, rec):
            filed.append(rec)

        with patch("src.services.jlens_artifact_service.JLensArtifactService.record_intervention_result", record):
            out, _r, _s = _run_task(transport=transport, artifact_id="model", primitive="coordinate_swap",
                                    target_token="dog", prompts=["abcd"])
        assert out["parameters"]["swap_formula"] == "pseudoinverse"
        assert filed and filed[0]["steering_recipe"]["swap_formula"] == "pseudoinverse"
        assert filed[0]["steering_recipe"]["direction_basis"] == "jacobian_pullback"
        assert filed[0]["steering_recipe"]["positions"] == "all"


# ── control norm match ───────────────────────────────────────────────────────


class TestTheControlIsNormMatched:
    def test_control_displacement_unit(self):
        h = torch.randn(3, 8)
        moved = ji.apply_coordinate_swap(h, *_non_orthogonal_pair())
        r = torch.randn(8)
        ctrl = ji.control_displacement(h, moved, r)
        assert torch.allclose((ctrl - h).norm(dim=-1), (moved - h).norm(dim=-1), atol=1e-5)
        cos = torch.nn.functional.cosine_similarity(ctrl - h, r.expand(3, 8), dim=-1)
        assert torch.allclose(cos, torch.ones(3), atol=1e-5)

    @pytest.mark.parametrize("primitive,extra", [
        ("coordinate_swap", {"target_token": "dog"}),
        ("projective_ablation", {}),
        ("additive", {}),
    ])
    def test_in_the_task_both_arms_move_the_residual_the_same_distance(self, primitive, extra):
        """MUTATION CONTROL: drop `control_displacement` from the hook -> fails."""
        out, rec, _ = _run_task(primitive=primitive, positions="all", **extra)
        base, intervened, control = _arms(rec)
        d_int = (intervened[0] - base[0]).norm(dim=-1)
        d_ctl = (control[0] - base[0]).norm(dim=-1)
        assert float(d_int.max()) > 1e-4, "precondition: the intervention moved something"
        assert torch.allclose(d_int, d_ctl, atol=1e-4)
        assert not torch.allclose(intervened[0], control[0]), "the control must move a different way"
        assert out["control"]["construction"] == "qr_gaussian/1_unit_direction_displacement_matched"


# ── (d) default layers from the band ─────────────────────────────────────────


class TestDefaultLayersFromTheBand:
    def test_unit(self):
        assert ji.default_layers_from_band({"boundaries": {"workspace_start": 3, "motor_start": 6}}) == [3, 4, 5]
        assert ji.default_layers_from_band({"boundaries": None}) is None
        assert ji.default_layers_from_band(None) is None

    def _band_patches(self, boundaries):
        ref = types.SimpleNamespace(directory="/nonexistent", slug="model")
        return [
            patch("src.services.jlens_artifact_service.JLensArtifactService.find", return_value=ref),
            patch("src.services.jlens_artifact_service.JLensArtifactService.record_intervention_result"),
            patch("src.services.jlens_band_service.load_band_report",
                  return_value={"boundaries": boundaries}),
        ]

    def test_omitted_layers_become_the_workspace_band(self):
        transport, _ = _toy_transport()
        out, rec, _ = _run_task(transport=transport, artifact_id="model", layers=None,
                                extra_patches=self._band_patches({"workspace_start": 1, "motor_start": 2}))
        assert out["parameters"]["layers"] == [1]
        assert out["parameters"]["layers_source"] == "workspace_band"

    def test_no_band_means_layers_are_required(self):
        transport, _ = _toy_transport()
        with pytest.raises(ValueError, match="layers are required"):
            _run_task(transport=transport, artifact_id="model", layers=None,
                      extra_patches=self._band_patches(None))

    def test_no_artifact_means_layers_are_required(self):
        with pytest.raises(ValueError, match="layers are required"):
            _run_task(layers=None)

    def test_the_route_refuses_omitted_layers_without_a_lens(self):
        from pydantic import ValidationError

        from src.api.v1.endpoints.jlens import InterventionRequest

        with pytest.raises(ValidationError, match="layers are required"):
            InterventionRequest(model_id="m", prompt="p", primitive="additive")
        req = InterventionRequest(model_id="m", prompt="p", primitive="additive", artifact_id="x")
        assert req.layers is None and req.positions == "all"


# ── MCP: the LIVE registry ───────────────────────────────────────────────────


class TestTheMcpToolCarriesTheNewArguments:
    def test_build_server_exposes_direction_basis_positions_and_optional_layers(self, monkeypatch):
        from src.mcp_server.config import MCPSettings
        from src.mcp_server.server import build_server

        monkeypatch.setenv("MISERVER_API_URL", "http://millm.test")
        mcp, _client = build_server(MCPSettings(tool_categories="jlens", allow_anonymous=True), stdio=True)
        tool = {t.name: t for t in asyncio.run(mcp.list_tools())}["run_jlens_intervention"]
        props = tool.input_schema["properties"]
        assert "direction_basis" in props
        assert "jacobian_pullback" in str(props["direction_basis"]) and "unembedding" in str(props["direction_basis"])
        assert "all" in str(props["positions"]) and "prompt" in str(props["positions"])
        assert "layers" not in tool.input_schema.get("required", [])
        assert "pseudoinverse" in (tool.description or "").lower()

    def _tools(self):
        from mcp.server.mcpserver import MCPServer

        from src.mcp_server.config import MCPSettings
        from src.mcp_server.tools import jlens
        from tests.support.mcp_drive import recorded_workbench

        mcp = MCPServer("test")
        client, _backend = recorded_workbench()
        jlens.register(mcp, client, MCPSettings(allow_anonymous=True))
        return mcp, client

    def test_the_payload_carries_them(self):
        mcp, client = self._tools()
        asyncio.run(mcp.call_tool("run_jlens_intervention", {
            "model_id": "m_1", "prompt": "hello", "primitive": "coordinate_swap",
            "direction_token": " Cisco", "target_token": " Juniper", "control_seed": 3,
            "artifact_id": "lens", "direction_basis": "jacobian_pullback", "positions": "prompt",
        }))
        assert client.post.await_count == 1
        assert client.post.await_args.args[0] == "/jlens/interventions"
        body = client.post.await_args.kwargs["json_body"]
        assert body["direction_basis"] == "jacobian_pullback"
        assert body["positions"] == "prompt"
        assert "layers" not in body, "omitted layers must reach the route as absent (band default)"

    def test_explicit_layers_and_index_positions_are_sent(self):
        mcp, client = self._tools()
        asyncio.run(mcp.call_tool("run_jlens_intervention", {
            "model_id": "m_1", "prompt": "hello", "primitive": "additive", "direction_token": " a",
            "control_seed": 3, "layers": [4, 5], "positions": [-1, 2],
        }))
        body = client.post.await_args.kwargs["json_body"]
        assert body["layers"] == [4, 5] and body["positions"] == [-1, 2]
        assert "direction_basis" not in body
