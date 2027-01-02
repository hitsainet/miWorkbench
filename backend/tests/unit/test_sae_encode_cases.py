"""057 FR-057.9: `docs/schemas/sae-encode-cases.json` is regenerated from `create_sae` and the real export and must
equal the committed bytes; miWorkbench's own encoder (`services.sae_loading`) reproduces every case with the file's
tolerance; every (architecture, activation_fn_str) pair of miServer 049's ENCODE_RULES has a case.

Regenerate: `MIWORKBENCH_WRITE_CONTRACTS=1 pytest tests/unit/test_sae_encode_cases.py`.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from src.ml.community_format import load_sae_community_format
from src.services.sae_loading import SaeConfigIncomplete, build_loaded_sae, encode_codes
from tests.support import make_sae_encode_cases as gen

DOC = json.loads(gen.PATH.read_text()) if gen.PATH.exists() else None
#: miServer 049 FTDD 4.1's ENCODE_RULES pairs (None = activation_fn_str absent).
ENCODE_RULE_PAIRS = {("standard", "relu"), ("standard", None), ("jumprelu", "jumprelu"), ("jumprelu", "relu"),
                     ("jumprelu", None), ("topk", "topk"), ("topk", None), ("standard", "topk")}


def test_the_committed_file_is_the_generators():
    text = gen.render(gen.build())
    if os.environ.get("MIWORKBENCH_WRITE_CONTRACTS") == "1":
        gen.PATH.write_text(text)
    assert gen.PATH.read_text() == text, "regenerate with MIWORKBENCH_WRITE_CONTRACTS=1"


def test_every_encode_rule_pair_has_a_case():
    pairs = {(c["cfg"]["architecture"], c["cfg"].get("activation_fn_str")) for c in DOC["cases"]}
    assert ENCODE_RULE_PAIRS <= pairs, ENCODE_RULE_PAIRS - pairs


def _load(case, tmp_path):
    d = tmp_path / case["id"]
    d.mkdir()
    (d / "cfg.json").write_text(json.dumps(case["cfg"]))
    save_file({k: torch.tensor(v, dtype=torch.float32) for k, v in case["weights"].items()},
              str(d / "sae_weights.safetensors"))
    state, cfg, _ = load_sae_community_format(d)
    return build_loaded_sae(cfg, state)


def _matches(got, want) -> bool:
    """The runner's one comparison: the file's tolerance, float32."""
    tol = DOC["tolerance"]
    return bool(np.allclose(np.asarray(got, dtype=np.float32), np.asarray(want, dtype=np.float32),
                            atol=tol["atol"], rtol=tol["rtol"]))


@pytest.mark.parametrize("case", DOC["cases"], ids=[c["id"] for c in DOC["cases"]])
def test_miworkbench_encoder_reproduces_the_case(case, tmp_path):
    sae = _load(case, tmp_path)
    got = encode_codes(sae, torch.tensor(case["x"], dtype=torch.float32)).numpy()
    assert _matches(got, case["z"]), case["id"]
    assert case["expect"]["full_width"] == {"outcome": "served"}


def test_the_runner_fails_a_code_outside_the_files_tolerance():
    """Behavioural guard on the tolerance (review M4): one expected code moved by 3 x (atol + rtol*|z|) must fail."""
    tol = DOC["tolerance"]
    case = next(c for c in DOC["cases"] if c["id"] == "standard_cnr")
    z = np.asarray(case["z"], dtype=np.float64)
    i, j = np.unravel_index(int(np.argmax(np.abs(z))), z.shape)
    moved = z.copy()
    moved[i, j] += 3 * (tol["atol"] + tol["rtol"] * abs(z[i, j]))
    assert _matches(z, z)
    assert not _matches(moved, z)


@pytest.mark.parametrize("case", DOC["refusals"], ids=[r["id"] for r in DOC["refusals"]])
def test_every_refusal_case_on_miworkbenchs_loader(case, tmp_path):
    """Each refusal case states miWorkbench's own outcome, and miWorkbench's loader gives it (review M3)."""
    mine = case["miworkbench"]
    if mine["outcome"] == "not_applicable":
        assert "weights" not in case
        return
    if mine["outcome"] == "refused":
        with pytest.raises(SaeConfigIncomplete) as e:
            _load(case, tmp_path)
        assert (e.value.code, e.value.facts["reason"]) == (mine["code"], mine["reason"])
        return
    assert mine["outcome"] == "served"
    sae = _load(case, tmp_path)
    assert encode_codes(sae, torch.zeros(2, sae_dim(case))).shape[0] == 2


def sae_dim(case) -> int:
    return int(case["cfg"]["d_in"])


def test_a_nonzero_decoder_bias_is_not_dropped(tmp_path):
    """sae_loading drops only the ZERO decoder.bias placeholder; a real bias refuses the strict load (review L1)."""
    case = next(c for c in DOC["cases"] if c["id"] == "standard_cnr")
    d = tmp_path / "c"
    d.mkdir()
    (d / "cfg.json").write_text(json.dumps(case["cfg"]))
    save_file({k: torch.tensor(v, dtype=torch.float32) for k, v in case["weights"].items()},
              str(d / "sae_weights.safetensors"))
    state, cfg, _ = load_sae_community_format(d)
    state["decoder.bias"] = torch.full_like(state["decoder.bias"], 0.5)
    with pytest.raises(RuntimeError, match="decoder.bias"):
        build_loaded_sae(cfg, state)


def test_topk_is_refused_on_member_slices_only():
    for c in DOC["cases"]:
        act, arch = c["cfg"].get("activation_fn_str"), c["cfg"]["architecture"]
        topk = act == "topk" or (arch == "topk" and act is None)
        want = ({"outcome": "refused", "code": "SAE_ENCODE_UNSUPPORTED", "reason": "topk_member_slice"}
                if topk else {"outcome": "served"})
        assert c["expect"]["member_slice"] == want, c["id"]


def test_every_export_states_its_encode():
    for c in DOC["cases"]:
        if c["id"].startswith("gemma_scope") or c["id"] == "pre057_upload_export":
            continue
        assert c["cfg"]["apply_b_dec_to_input"] is True, c["id"]
        assert c["cfg"]["mi" + "studio_encode_rule"] == DOC["encoder"]
        assert c["cfg"]["activation_basis"] == "sae_training_normalised"
