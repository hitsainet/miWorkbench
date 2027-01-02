"""057 FR-057.22 / Q12: control arms in the steering recorder and in circuit strength calibration.

Q12 puts the arms (reversed_direction, random_direction_same_norm seeds 0 and 1) on by default for circuit
calibration; FR-057.22 covers circuit, cluster and feature steering, which is what the recorder steers. Each test
asserts the arms RUN (the generator is called with each arm, at the stated dial, the stated number of times) and
that the result carries each arm's output and settings; a removed default or a dropped argument turns one red.
"""

import asyncio

import pytest

from src.services import steering_scope
from src.services.circuit_calibration_service import CircuitCalibrationService
from src.services.steering_recorder_service import (RecordConfigError, SteeringRecorderService,
                                                    record_generations)

ARMS = [("reversed_direction", None), ("random_direction_same_norm", 0), ("random_direction_same_norm", 1)]


# ── recorder ─────────────────────────────────────────────────────────────────────────────────────────────────────────

def _record(monkeypatch, config):
    import src.services.steering_recorder_service as mod

    monkeypatch.setattr(mod, "load_model_and_structure", lambda mid, db, device: ("M", "T", "S", False, "cpu"))
    monkeypatch.setattr(SteeringRecorderService, "_resolve",
                        classmethod(lambda cls, art, db, dev: ("m_x", [(1, 1, 1.0, "W")])))
    monkeypatch.setattr(SteeringRecorderService, "_artifact_model_id", staticmethod(lambda art, db: "m_x"))
    monkeypatch.setattr(SteeringRecorderService, "_model_hf_id", staticmethod(lambda mid, db: "org/m"))
    calls = []

    def fake_build(*a, **k):
        def gen_at(dial, prompt, arm=None, seed=None):
            calls.append((dial, prompt, arm, seed))
            return f"{arm or 'steer'}/{seed}@{dial}:{prompt}"
        return gen_at, (lambda prompt, seed: f"BASE:{prompt}")

    monkeypatch.setattr(mod, "build_steer_generator", fake_build)
    persisted = {}
    monkeypatch.setattr(SteeringRecorderService, "_persist",
                        staticmethod(lambda db, art, payload: persisted.update(payload) or "vman_r"))
    out = SteeringRecorderService.record_samples(db=None, config=config, device="cpu")
    return out, persisted, calls


def _cfg(**over):
    base = {"artifact": {"kind": "circuit", "circuit_id": "crc_x"}, "dials": [0.5, 1.0], "prompts": ["a", "b"]}
    base.update(over)
    return base


class TestRecorderArms:
    def test_arms_run_by_default_at_the_strongest_dial(self, monkeypatch):
        out, payload, calls = _record(monkeypatch, _cfg())
        arm_calls = [c for c in calls if c[2] is not None]
        assert arm_calls == [(1.0, p, a, s) for p in ("a", "b") for a, s in ARMS]
        assert out["counts"]["generations"] == 2 * (1 + 2 + 3)
        t0 = payload["transcripts"][0]
        assert [(c["arm"], c["seed"], c["dial"], c["scope"]) for c in t0["controls"]] == [
            (a, s, 1.0, "all") for a, s in ARMS]
        assert t0["controls"][0]["steered_output"] == "reversed_direction/None@1.0:a"
        assert payload["config"]["controls"] == ["random_direction_same_norm", "reversed_direction"]
        assert payload["config"]["controls_off"] is False
        assert payload["config"]["arm_dial"] == 1.0

    def test_controls_off_runs_no_arm_and_is_recorded(self, monkeypatch):
        out, payload, calls = _record(monkeypatch, _cfg(controls=False))
        assert all(c[2] is None for c in calls) and len(calls) == 4
        assert out["counts"]["generations"] == 2 * (1 + 2)
        assert payload["config"]["controls"] == [] and payload["config"]["controls_off"] is True
        assert payload["transcripts"][0]["controls"] == []

    def test_the_cap_counts_the_arm_generations(self):
        # 8 prompts x (1 + 4 dials + 3 arms) = 64 fits; 5 dials = 72 is refused, and names the way out.
        SteeringRecorderService.create_config(_cfg(prompts=["p"] * 8, dials=[0.2, 0.4, 0.6, 0.8]))
        with pytest.raises(RecordConfigError, match="controls=false"):
            SteeringRecorderService.create_config(_cfg(prompts=["p"] * 8, dials=[0.2, 0.4, 0.6, 0.8, 1.0]))
        SteeringRecorderService.create_config(
            _cfg(prompts=["p"] * 8, dials=[0.2, 0.4, 0.6, 0.8, 1.0], controls=False))
        assert record_generations(8, 5, True) == 72 and record_generations(8, 5, False) == 48

    def test_controls_must_be_a_bool(self):
        with pytest.raises(RecordConfigError):
            SteeringRecorderService.create_config(_cfg(controls="yes"))


# ── calibration ──────────────────────────────────────────────────────────────────────────────────────────────────────

class _Circuit:
    def __init__(self, scope="generated"):
        self.members = [{"feature": {"label": "x"}}]
        self.budget = {}
        self.steering_scope = scope


def _band(config):
    calls = []

    def gen_at(dial, prompt, arm=None, seed=None):
        calls.append((dial, prompt, arm, seed))
        return f"dial={dial}|{arm}|{seed}|{prompt}"

    def judge(text, expected):
        return "correct" if float(text.split("|")[0].split("=")[1]) <= 0.6 else "broken"

    def divergence(a, b):
        return 0.0 if a == b else 1.0

    out = CircuitCalibrationService.build_band(
        _Circuit(), gen_at=gen_at, baseline_at=lambda p, s=0: f"dial=0.0|{p}", judge=judge,
        divergence=divergence, config=config)
    return out, calls


class TestCalibrationArms:
    def test_arms_run_by_default_at_the_sweet_spot(self):
        out, calls = _band({"probe_count": 3})
        assert out["usable_band"] is True
        block = out["manifest_payload"]["controls"]
        sweet = out["band"]["sweet_spot"]
        assert block["dial"] == sweet and block["scope"] == "generated" and block["controls_off"] is False
        assert block["arms"] == ["random_direction_same_norm", "reversed_direction"]
        probes = out["manifest_payload"]["probes"]
        arm_calls = [c for c in calls if c[2] is not None]
        assert arm_calls == [(sweet, p["prompt"], a, s) for p in probes for a, s in ARMS]
        row = block["probes"][0]
        assert [(r["arm"], r["seed"]) for r in row["arms"]] == ARMS
        assert row["arms"][0]["generation"].startswith(f"dial={sweet}|reversed_direction")
        assert row["arms"][0]["divergence"] == 1.0
        # and the manifest is still a valid calibration manifest
        from src.services.manifest_service import validate_payload
        validate_payload("calibration", out["manifest_payload"])

    def test_controls_off_runs_no_arm_and_is_recorded(self):
        out, calls = _band({"probe_count": 3, "controls": False})
        assert not [c for c in calls if c[2] is not None]
        block = out["manifest_payload"]["controls"]
        assert block == {"arms": [], "controls_off": True, "dial": None, "scope": "generated", "probes": []}
        assert out["manifest_payload"]["config"]["controls"] is False

    def test_default_is_on_in_the_config(self):
        assert CircuitCalibrationService.create_config({})["controls"] is True

    def test_the_generator_is_built_with_the_circuits_scope(self, monkeypatch):
        """The calibration generator steers the circuit's stored scope (FR-057.16), as the recorder does."""
        import src.services.enhanced_labeling_service as els
        import src.services.steering_core as core
        seen = {}

        def fake_build(*a, **k):
            seen["scope"] = k.get("scope")
            return (lambda d, p, **_: ""), (lambda p, s: "")

        class _Model:
            pass

        monkeypatch.setattr(core, "load_model_and_structure", lambda *a, **k: (_Model(), "T", "S", False, "cpu"))
        monkeypatch.setattr(core, "resolve_circuit_members", lambda *a, **k: ("m", []))
        monkeypatch.setattr(core, "build_steer_generator", fake_build)
        monkeypatch.setattr(els, "EnhancedLabelingService", lambda **k: object())
        c = _Circuit("generated")
        c.model_id = "m"
        CircuitCalibrationService._build_generation_fns(
            c, None, {"judge_endpoint": "http://j/v1", "judge_model": "j"}, device="cpu")
        assert seen["scope"] == "generated"


# ── routes and MCP carry the flag ────────────────────────────────────────────────────────────────────────────────────

class _Captured(Exception):
    pass


class TestRoutesCarryControls:
    def test_recording_route_passes_controls(self, monkeypatch):
        from src.api.v1.endpoints import circuits as ep
        got = []

        def capture(cfg):
            got.append(cfg)
            raise _Captured

        monkeypatch.setattr(SteeringRecorderService, "create_config", staticmethod(capture))
        body = ep.SteeringSamplesBody(artifact={"kind": "circuit", "circuit_id": "crc_x"}, dials=[1.0],
                                      prompts=["p"], controls=False)
        with pytest.raises(_Captured):
            asyncio.run(ep.start_steering_samples(body, db=None))
        assert len(got) == 1 and got[0]["controls"] is False
        assert ep.SteeringSamplesBody(artifact={"kind": "circuit", "circuit_id": "c"}, dials=[1.0],
                                      prompts=["p"]).controls is True

    def test_calibration_route_passes_controls(self, monkeypatch):
        from src.api.v1.endpoints import circuits as ep
        got = []

        async def fake_get(db, cid):
            return type("C", (), {"members": [{}], "calibration_status": None})()

        def capture(cfg, **k):
            got.append(cfg)
            raise _Captured

        monkeypatch.setattr(ep, "_get_or_404", fake_get)
        monkeypatch.setattr(CircuitCalibrationService, "create_config", staticmethod(capture))
        with pytest.raises(_Captured):
            asyncio.run(ep.start_calibration("crc_x", ep.CalibrationBody(controls=False), db=None))
        assert len(got) == 1 and got[0]["controls"] is False
        assert ep.CalibrationBody().controls is True


class _FakeClient:
    def __init__(self):
        self.calls = []

    async def post(self, path, json_body=None):
        self.calls.append((path, json_body))
        if path.endswith("/steering-samples"):
            return {"record_run_id": "srr_1", "task_id": "t", "status": "queued"}
        return {"circuit_id": "crc_x", "task_id": "t", "status": "queued"}

    async def get(self, *a, **k):
        return {}

    async def patch(self, *a, **k):
        return {}

    async def delete(self, *a, **k):
        return {}


def _mcp(fake):
    from mcp.server.mcpserver import MCPServer

    from src.mcp_server.config import MCPSettings
    from src.mcp_server.tools import circuits as mod
    from tests.support.fake_clients import workbench_over
    mcp = MCPServer("test")
    mod.register(mcp, workbench_over(fake, complete=True), MCPSettings(allow_anonymous=True))
    return mcp


class TestMcpCarriesControls:
    @pytest.mark.parametrize("tool,args,path", [
        ("record_steering_samples", {"artifact": {"kind": "circuit", "circuit_id": "crc_x"}, "dials": [1.0],
                                     "prompts": ["p"]}, "/circuits/steering-samples"),
        ("calibrate_circuit_strength", {"circuit_id": "crc_x"}, "/circuits/crc_x/calibration"),
    ])
    def test_default_on_and_off_forwarded(self, tool, args, path):
        fake = _FakeClient()
        mcp = _mcp(fake)
        asyncio.run(mcp.call_tool(tool, dict(args)))
        asyncio.run(mcp.call_tool(tool, {**args, "controls": False}))
        assert [(p, b["controls"]) for p, b in fake.calls] == [(path, True), (path, False)]


def test_the_default_arms_are_the_q12_set():
    assert steering_scope.arms_for(True) == ARMS
