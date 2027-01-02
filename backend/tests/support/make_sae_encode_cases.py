"""Generator of `docs/schemas/sae-encode-cases.json` (057 FR-057.9; FTDD 4.1, FTID section 3).

Each tiny SAE is built by `create_sae` and written by the real export (`save_sae_community_format` with
`CommunityStandardConfig.from_training_hyperparams`), so `cfg` is exactly the `cfg.json` miWorkbench writes. The
expected codes `z` are computed by an independent float64 reference of the published rule (`reference_codes`) and
checked here against the in-memory model's own codes (`services.sae_loading.encode_codes`) before anything is
written.

Weights come from seeded initialisation plus seeded bias offsets, rounded to four decimals, instead of a training
run: the file is compared byte for byte on every CPU CI uses, and an optimiser's last bits are not stable across
CPUs (suite lesson "goldens need cross-CPU tolerance"). The codes are rounded to six decimals for the same reason;
the file's own `tolerance` is what a runner compares them with.

Regenerate: `cd backend && MIWORKBENCH_WRITE_CONTRACTS=1 pytest tests/unit/test_sae_encode_cases.py`.
"""
from __future__ import annotations

import copy
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from src.ml.community_format import (
    CommunityStandardConfig,
    fold_uncentred_encoder,
    save_sae_community_format,
)
from src.ml.sparse_autoencoder import create_sae
from src.services.sae_loading import encode_codes

FILENAME = "sae-encode-cases.json"
PATH = Path(__file__).resolve().parents[3] / "docs" / "schemas" / FILENAME
D, W, K, N = 8, 16, 3, 4
TOLERANCE = {"atol": 1e-5, "rtol": 1e-5}
DECIMALS_W, DECIMALS_Z = 4, 6
SERVED = {"outcome": "served"}
TOPK_SLICE = {"outcome": "refused", "code": "SAE_ENCODE_UNSUPPORTED", "reason": "topk_member_slice"}
WEIGHT_KEYS = ("W_enc", "b_enc", "W_dec", "b_dec", "threshold")


def _r(t, decimals):
    return np.round(np.asarray(t, dtype=np.float64), decimals).tolist()


def reference_codes(cfg: dict, weights: dict, x) -> np.ndarray:
    """The rule of FTDD 4.1 in float64, from the file's own fields (no miWorkbench code)."""
    x = np.asarray(x, dtype=np.float64)
    d = x.shape[-1]
    norm = cfg.get("normalize_activations") or "none"
    if norm in ("constant_norm_rescale", "anthropic_rescale"):
        xn = x * (math.sqrt(d) / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6))
    elif norm == "centred_constant_norm_rescale":
        y = x - x.mean(axis=-1, keepdims=True)
        xn = y * (math.sqrt(d) / np.maximum(np.linalg.norm(y, axis=-1, keepdims=True), 1e-6))
    elif norm == "none":
        xn = x
    else:
        raise ValueError(norm)
    b_dec = np.asarray(weights["b_dec"], dtype=np.float64)
    centre = bool(cfg.get("apply_b_dec_to_input")) or ("mi" + "studio_training_id") in cfg
    u = xn - b_dec if centre else xn
    p = u @ np.asarray(weights["W_enc"], dtype=np.float64) + np.asarray(weights["b_enc"], dtype=np.float64)
    act = cfg.get("activation_fn_str")
    arch = cfg.get("architecture")
    if act == "topk" or (arch == "topk" and act is None):
        k = int(cfg["activation_fn_kwargs"]["k"])
        r = np.maximum(p, 0.0)
        out = np.zeros_like(r)
        for i, row in enumerate(r):
            keep = sorted(range(len(row)), key=lambda j: (-row[j], j))[:k]
            out[i, keep] = row[keep]
        return out
    if arch == "jumprelu":
        theta = np.asarray(weights["threshold"], dtype=np.float64)
        return p * (p > theta)
    return np.maximum(p, 0.0)


def _model(arch: str, norm: str, seed: int, *, threshold: float | None = None):
    torch.manual_seed(seed)
    kw = {"normalize_activations": norm}
    if arch in ("topk", "batchtopk"):
        kw["top_k"] = K
    sae = create_sae(arch, hidden_dim=D, latent_dim=W, **kw)
    g = torch.Generator().manual_seed(seed + 1000)
    with torch.no_grad():
        for name, p in sae.named_parameters():
            if name == "activation.log_threshold":
                p.copy_(torch.log(0.05 + 0.5 * torch.rand(p.shape, generator=g)))
            else:
                p.add_(torch.randn(p.shape, generator=g) * 0.3)
        if arch == "batchtopk" and threshold is not None:
            sae.topk_threshold.fill_(threshold)
        for name, p in sae.named_parameters():
            if name == "activation.log_threshold":
                p.copy_(torch.log(torch.round(torch.exp(p) * 10 ** DECIMALS_W) / 10 ** DECIMALS_W))
            else:
                p.copy_(torch.round(p * 10 ** DECIMALS_W) / 10 ** DECIMALS_W)
    return sae.eval()


def _inputs(seed: int) -> list:
    g = torch.Generator().manual_seed(seed + 2000)
    x = torch.randn(N, D, generator=g) * 2.0 + 1.5
    return _r(x, DECIMALS_W)


def _export(sae, arch: str, norm: str) -> tuple[dict, dict]:
    hp = {"architecture_type": arch, "hidden_dim": D, "latent_dim": W, "normalize_activations": norm,
          "hook_type": "residual", "total_steps": 0, "batch_size": 1}
    if arch in ("topk", "batchtopk"):
        hp["top_k"] = K
    cfg = CommunityStandardConfig.from_training_hyperparams(hp, model_name="tiny-cases-model", layer=3,
                                                            training_id="train_encode_cases")
    with tempfile.TemporaryDirectory() as tmp:
        save_sae_community_format(sae, cfg, Path(tmp))
        cfg_json = json.loads((Path(tmp) / "cfg.json").read_text())
        tensors = load_file(str(Path(tmp) / "sae_weights.safetensors"))
    weights = {k: _r(tensors[k], 6) for k in WEIGHT_KEYS if k in tensors}
    return cfg_json, weights


def _case(cid: str, cfg: dict, weights: dict, x: list, note: str, *, model=None) -> dict:
    z = reference_codes(cfg, weights, x)
    if model is not None:  # the rule agrees with the SAE that was exported
        own = encode_codes(model, torch.tensor(x, dtype=torch.float32)).double().numpy()
        assert np.allclose(own, z, atol=TOLERANCE["atol"], rtol=TOLERANCE["rtol"]), cid
    act = cfg.get("activation_fn_str")
    is_topk = act == "topk" or (cfg.get("architecture") == "topk" and act is None)
    return {"id": cid, "cfg": cfg, "weights": weights, "x": x, "z": _r(z, DECIMALS_Z),
            "expect": {"full_width": dict(SERVED), "member_slice": dict(TOPK_SLICE if is_topk else SERVED)},
            "note": note}


def _variant(base: dict, cid: str, note: str, *, drop=(), set_=None) -> dict:
    cfg = copy.deepcopy(base["cfg"])
    for k in drop:
        cfg.pop(k, None)
    cfg.update(set_ or {})
    return _case(cid, cfg, base["weights"], base["x"], note)


def build() -> dict:
    cases = []
    specs = [
        ("standard_cnr", "standard", "constant_norm_rescale", None, "Standard (ReLU), constant-norm rescale"),
        ("standard_none", "standard", "none", None, "Standard (ReLU), no normalisation"),
        ("standard_centred", "standard", "centred_constant_norm_rescale", None,
         "Standard (ReLU), per-token mean removed before the rescale (FR-057.6)"),
        ("jumprelu_cnr", "jumprelu", "constant_norm_rescale", None, "JumpReLU; threshold is a weight tensor"),
        ("batchtopk_as_jumprelu", "batchtopk", "constant_norm_rescale", 0.4,
         "BatchTopK exports as JumpReLU with one global threshold per latent (SAELens' inference form)"),
        ("zero_threshold_batchtopk", "batchtopk", "constant_norm_rescale", None,
         "BatchTopK whose threshold was never estimated: exported threshold 0 (plain ReLU)"),
        ("topk_cnr", "topk", "constant_norm_rescale", None, "TopK, k in activation_fn_kwargs.k"),
        ("topk_centred", "topk", "centred_constant_norm_rescale", None, "TopK with the centred rescale (FR-057.6)"),
    ]
    by_id = {}
    for i, (cid, arch, norm, thr, note) in enumerate(specs):
        sae = _model(arch, norm, seed=10 + i, threshold=thr)
        cfg, weights = _export(sae, arch, norm)
        # An un-estimated BatchTopK threshold makes the in-memory model fall back to batch top-k in eval; the
        # export states threshold 0 (ReLU), which is what the file and every reader encode.
        check = None if cid == "zero_threshold_batchtopk" else sae
        c = _case(cid, cfg, weights, _inputs(10 + i), note, model=check)
        cases.append(c)
        by_id[cid] = c
    cases += [
        _variant(by_id["standard_cnr"], "standard_no_activation_fn",
                 "SAELens form: activation_fn_str absent, read as the architecture's own (ReLU)",
                 drop=("activation_fn_str",)),
        _variant(by_id["topk_cnr"], "standard_activation_topk",
                 "SAELens form: architecture standard with a TopK activation", set_={"architecture": "standard"}),
        _variant(by_id["jumprelu_cnr"], "jumprelu_activation_relu",
                 "SAELens form: architecture jumprelu with activation_fn_str relu, read as JumpReLU",
                 set_={"activation_fn_str": "relu"}),
        _variant(by_id["jumprelu_cnr"], "jumprelu_no_activation_fn", "SAELens form: JumpReLU, activation absent",
                 drop=("activation_fn_str",)),
        _variant(by_id["topk_cnr"], "topk_no_activation_fn", "SAELens form: TopK, activation absent",
                 drop=("activation_fn_str",)),
    ]
    # Gemma Scope's own convention, written by hand: JumpReLU, no normalisation, b_dec NOT subtracted.
    g = _model("jumprelu", "none", seed=40)
    _, gw = _export(g, "jumprelu", "none")
    gemma_cfg = {"architecture": "jumprelu", "activation_fn_str": "jumprelu", "apply_b_dec_to_input": False,
                 "normalize_activations": "none", "d_in": D, "d_sae": W, "hook_name": "blocks.3.hook_resid_post",
                 "hook_point": "blocks.3.hook_resid_post", "hook_point_layer": 3,
                 "model_name": "tiny-cases-model", "dtype": "float32"}
    gx = _inputs(40)
    cases.append(_case("gemma_scope_style", gemma_cfg, gw, gx,
                       "Gemma Scope's published convention: apply_b_dec_to_input false, no normalisation, "
                       "JumpReLU; codes computed with no centring"))
    tensors = {k: torch.tensor(v, dtype=torch.float32) for k, v in gw.items()}
    assert fold_uncentred_encoder(dict(gemma_cfg), tensors)
    folded_cfg = dict(gemma_cfg, apply_b_dec_to_input=True)
    folded = {k: _r(t, 6) for k, t in tensors.items()}
    re = _case("gemma_scope_folded_reexport", folded_cfg, folded, gx,
               "The same SAE as miWorkbench stores it: b_enc' = b_enc + b_dec @ W_enc and "
               "apply_b_dec_to_input true; same x, same z")
    assert np.allclose(re["z"], cases[-1]["z"], atol=TOLERANCE["atol"], rtol=TOLERANCE["rtol"])
    cases.append(re)
    cases += _exact_cases(by_id)
    return {
        "version": 1,
        "about": ("Golden SAE encode cases (miWorkbench 057, FTDD 4.1). Owner miWorkbench; consumer miServer 049, "
                  "which vendors this file byte for byte. Rule per token x in R^d: (1) normalise: none -> x; "
                  "constant_norm_rescale -> x*sqrt(d)/max(|x|,1e-6); centred_constant_norm_rescale -> "
                  "y = x - mean(x), y*sqrt(d)/max(|y|,1e-6); (2) centre, u = x_n - b_dec, when apply_b_dec_to_input is true OR the cfg "
                  "carries miWorkbench's training-id stamp key, the cfg key ending _training_id that each case's cfg shows (present, "
                  "whatever its value, null included; no other key counts: "
                  "every miWorkbench export writes it and subtracts b_dec, and those before 057 wrote false); else u = x_n; (3) p = u @ W_enc + b_enc; (4) relu -> max(p,0); jumprelu -> p*[p > threshold]; "
                  "topk -> keep the k largest of max(p,0), ties to the lower index; (5) codes are in the SAE's "
                  "training-normalised basis (activation_basis). Weights in community layout: W_enc [d, d_sae], "
                  "b_enc [d_sae], W_dec [d_sae, d], b_dec [d], threshold [d_sae] (JumpReLU only, a weight "
                  "tensor). A value passes when |got - expected| <= atol + rtol*|expected| in float32; runners "
                  "read tolerance from this file. Generated by backend/tests/support/make_sae_encode_cases.py."),
        "encoder": "mi" + "studio.sae-encode/1",
        "tolerance": dict(TOLERANCE),
        "path_kinds": {
            "full_width": "every latent encoded: miServer monitoring and per-request activations; miWorkbench's "
                          "encoder",
            "member_slice": "only a member subset encoded: miServer cluster sensing, edge sensing and the probe "
                            "SAE slice; TopK cannot rank every feature from a slice and is refused",
        },
        "cases": cases,
        "refusals": _refusals(by_id),
    }


def _exact_cases(by_id: dict) -> list:
    """Hand-written cases that pin the rule's edges, and the pre-057 upload export (057 review H2, L1)."""
    out = []
    # A miWorkbench file whose flag says false (every export before 057; the HF-upload path wrote a null training
    # id): it carries miWorkbench's keys, so it is centred.
    base = by_id["standard_none"]
    cfg = {k: v for k, v in base["cfg"].items() if not k.startswith("mi" + "studio_")}
    cfg.update(apply_b_dec_to_input=False, activation_basis=None, **{"mi" + "studio_training_id": None})
    out.append(_case("pre057_upload_export", cfg, base["weights"], base["x"],
                     "an export written before 057 through the HF-upload path: apply_b_dec_to_input false and a "
                     "null training id, but the training-id key is present (X117), so b_dec IS subtracted (the SAE did)"))
    zeros_dec = {"W_dec": [[0.0] * D for _ in range(W)], "b_dec": [0.0] * D}
    x = [[1.0] + [0.0] * (D - 1), [2.0] + [0.0] * (D - 1), [0.0, 1.0] + [0.0] * (D - 2), [0.5] + [0.0] * (D - 1)]
    w_enc = [[0.0] * W for _ in range(D)]
    w_enc[0][1], w_enc[0][3], w_enc[0][7], w_enc[0][9] = 0.75, 0.5, 0.5, 0.5
    w_enc[1][2] = 0.25
    out.append(_case("topk_tie_lower_index", dict(by_id["topk_cnr"]["cfg"], normalize_activations="none"),
                     {"W_enc": w_enc, "b_enc": [0.0] * W, **zeros_dec}, x,
                     "k = 3 with latents 3, 7 and 9 tied below latent 1: the two lower indices (3, 7) are kept"))
    w_enc = [[0.0] * W for _ in range(D)]
    for j in range(4):
        w_enc[0][j] = 0.5
    thr = [0.5] * W
    thr[1] = 0.25
    out.append(_case("jumprelu_at_threshold", dict(by_id["jumprelu_cnr"]["cfg"], normalize_activations="none"),
                     {"W_enc": w_enc, "b_enc": [0.0] * W, **zeros_dec, "threshold": thr}, x,
                     "p == threshold exactly (0.5 at x = 1) gives 0: the gate is p > threshold, strictly"))
    return out


def _refusals(by_id: dict) -> list:
    std, jr, tk = by_id["standard_cnr"], by_id["jumprelu_cnr"], by_id["topk_cnr"]

    def r(rid, base, reason, note, *, drop=(), set_=None, weights="keep", extra=None):
        cfg = copy.deepcopy(base["cfg"])
        for k in drop:
            cfg.pop(k, None)
        cfg.update(set_ or {})
        out = {"id": rid, "cfg": cfg}
        if weights == "keep":
            out["weights"] = base["weights"]
        elif weights is not None:
            out["weights"] = weights
        refused = {"outcome": "refused", "code": "SAE_ENCODE_UNSUPPORTED", "reason": reason}
        out["expect"] = {"full_width": dict(refused), "member_slice": dict(refused)}
        out.update(extra or {})
        out["note"] = note
        return out

    no_thr = {k: v for k, v in jr["weights"].items() if k != "threshold"}
    mw_keys = tuple(k for k in std["cfg"] if k.startswith("mi" + "studio_"))

    def mw_refused(reason):
        return {"miworkbench": {"outcome": "refused", "code": "sae_config_incomplete", "reason": reason}}

    def mw_served(why):
        return {"miworkbench": {"outcome": "served", "note": why}}

    hook_note = ("miWorkbench's loader builds the SAE whatever its hook; each miWorkbench consumer checks the hook "
                 "and layer against what it reads (057 FTASKS 5.3)")
    return [
        r("architecture_unknown", std, "architecture_unknown", "architecture gated is not served",
          set_={"architecture": "gated"}, extra=mw_refused("architecture_unknown")),
        r("activation_fn_unknown", std, "activation_fn_unknown", "activation_fn_str softplus is not served",
          set_={"activation_fn_str": "softplus"}, extra=mw_refused("activation_fn_unknown")),
        r("normalization_unknown", std, "normalization_unknown", "normalize_activations layer_norm is not served",
          set_={"normalize_activations": "layer_norm"}, extra=mw_refused("normalization_unknown")),
        r("threshold_missing", jr, "threshold_missing", "JumpReLU with no threshold tensor", weights=no_thr,
          extra=mw_refused("threshold_missing")),
        r("topk_k_missing", tk, "topk_k_missing", "TopK with no k: activation_fn_kwargs absent",
          drop=("activation_fn_kwargs",), set_={"extra_metadata": {}}, extra=mw_refused("topk_k_missing")),
        r("centring_unstated", std, "centring_unstated",
          "no encode marker, no miWorkbench key at all and no apply_b_dec_to_input: whether b_dec is subtracted is "
          "unstated",
          drop=mw_keys + ("apply_b_dec_to_input", "activation_basis"),
          extra=mw_served("miWorkbench centres a file that states nothing (its own convention); miServer refuses")),
        r("hook_point_not_residual", std, "hook_point_not_residual", "an MLP-output hook is not a residual hook",
          set_={"hook_name": "blocks.3.hook_mlp_out", "hook_point": "blocks.3.hook_mlp_out"},
          extra=mw_served("miWorkbench trains and reads MLP and attention SAEs; " + hook_note)),
        r("hook_layer_mismatch", std, "hook_layer_mismatch",
          "blocks.3.hook_resid_pre is the output of block 2: served at layer 2, refused when attaching at the "
          "requested_layer 3 (miServer 049 FR-049.9; the refusal names resolved_layer 2)",
          set_={"hook_name": "blocks.3.hook_resid_pre", "hook_point": "blocks.3.hook_resid_pre",
                "hook_point_layer": 3},
          extra={"requested_layer": 3, "resolved_layer": 2, **mw_served(hook_note)}),
        r("layer_conflict", std, "layer_conflict",
          "hook_name says block 2 (blocks.2.hook_resid_post) while hook_point_layer says 3 (miServer 049 FTDD 8)",
          set_={"hook_name": "blocks.2.hook_resid_post", "hook_point": "blocks.2.hook_resid_post",
                "hook_point_layer": 3}, extra=mw_served(hook_note)),
        r("hook_point_unparseable", std, "hook_point_unparseable",
          "a hook name with no block index (miServer 049 FTDD 8)",
          set_={"hook_name": "resid_stream", "hook_point": "resid_stream"}, extra=mw_served(hook_note)),
        r("orientation_ambiguous", std, "orientation_ambiguous",
          "shape only: d_in == d_sae and the encoder weight is stored under a key that does not fix its "
          "orientation (miServer N-2); no values are given",
          set_={"d_in": D, "d_sae": D}, weights=None,
          extra={"weight_shapes": {"W": [D, D], "b_enc": [D], "W_dec": [D, D], "b_dec": [D]},
                 "miworkbench": {"outcome": "not_applicable",
                                 "note": "miWorkbench reads only community keys (W_enc, W_dec), which fix orientation"}}),
    ]


def render(doc: dict) -> str:
    return json.dumps(doc, indent=2, sort_keys=False) + "\n"
