"""ENH-019 071 FTASKS 0.1: the LINEAR weight-space path is byte-for-byte what it was before 071 (FR-071.1 SC-2).

Recorded at miWorkbench `cafe610f0` (the 071 base, before any 071 change) with THIS file, and compared on every later
tree: `tests/fixtures/wsp_linear_goldens_2026-12-28.json` holds, for one real linear probe on the tiny pipeline
(`wsp_pipeline`):

* `manifest` — the bundle manifest;
* `score` — one probe-kind score answer (`parent`, a one-entry `candidate`, and every `baseline:<kind>`);
* `import` — the import's answer for that candidate, and the derived probe's written safetensors file: its tensor
  names, dtypes, shapes and values, and its metadata.

NORMALISED before comparing (they change on every run, never with the code): every id (`pm_`, `pmd_`, `pmr_`, `pmp_`,
`wac_`, `wsb_`, `wbl_`, `wsc_`, `wsm_`, `wsp_`, `wsr_`, `m_` + 12 hex, and UUIDs) inside any string, ISO timestamps,
absolute paths, and every 64-hex digest. Each becomes `<kind:n>`, numbered by first appearance in a walk with sorted
keys, so which values are EQUAL to which is still pinned (a digest that stops matching its twin turns red).

COMPARED: every key, list order, string, int and bool exactly; floats at rel 1e-5 / abs 1e-6 (memory
`goldens-need-cross-CPU-tolerance`: CI's CPU differs from the recording host in the last digits of a trained head).
On ANOTHER host, the figures counted at a bar (`metrics`, `excluded` per head) are compared for their keys and types
only: the parent is trained in the fixture, a borderline row sits within a float32 step of its bar, and the recording
itself saw `false_alarms_at_bar` move 3 → 2 with the torch thread count (counts and the rates made from them cannot be
held to a float tolerance). Everything else — names, order, editability, kinds, function block, tensors — still is.
On a host whose arithmetic record equals the recording's (`wsp_score.arithmetic_record`, the scorer's own fingerprint:
kernel family, torch and numpy versions), the digests are compared EXACTLY as well: the RFC 8785 digest of each
normalised document, every manifest tensor's `sha256`, and the written safetensors file's `sha256`.

Record with the suite's own runner (`-n 2 --dist loadfile`, so one torch thread, as CI runs it):
`MIWORKBENCH_WRITE_WSP_LINEAR_GOLDENS=1`; `MIWORKBENCH_WSP_GOLDENS_DUMP=<path>` writes this tree's figures beside it. Control (071 controls record): swap two entries of
`ml.probe_architectures.LINEAR_WSP_ORDER` → red.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, List

import pytest

pytest.importorskip("datasets")

from tests.support.wsp_candidate import head_body, make_candidate  # noqa: E402
from tests.support.wsp_pipeline import (  # noqa: E402,F401 (fixtures)
    arrow_dataset,
    heldout_arrow,
    monkeypatch_module,
    new_bundle,
    pipeline_db,
    tiny_lm,
    tiny_tokenizer,
    wsp_captures,
    wsp_data_dir,
    wsp_probe,
    wsp_world,
)

GOLDEN = Path(__file__).resolve().parents[1] / "fixtures" / "wsp_linear_goldens_2026-12-28.json"
WRITE = os.environ.get("MIWORKBENCH_WRITE_WSP_LINEAR_GOLDENS") == "1"
REL, ABS = 1e-5, 1e-6

_ID = re.compile(r"\b(?:pm|pmd|pmr|pmp|wac|wsb|wbl|wsc|wsm|wsp|wsr|m)_[0-9a-f]{12}\b"
                 r"|\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_TIMESTAMP = re.compile(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}")


class _Normaliser:
    def __init__(self) -> None:
        self.seen: Dict[str, Dict[str, int]] = {}

    def tag(self, kind: str, value: str) -> str:
        table = self.seen.setdefault(kind, {})
        return f"<{kind}:{table.setdefault(value, len(table) + 1)}>"

    def __call__(self, value: Any) -> Any:
        if isinstance(value, dict):
            return {key: self(value[key]) for key in sorted(value)}
        if isinstance(value, (list, tuple)):
            return [self(v) for v in value]
        if isinstance(value, str):
            if _HEX64.match(value):
                return self.tag("hex", value)
            if _TIMESTAMP.match(value):
                return "<time>"
            if value.startswith("/"):
                return "<path>"
            return _ID.sub(lambda m: self.tag("id", m.group(0)), value)
        return value


def _jcs_sha256(document: Any) -> str:
    import rfc8785

    return hashlib.sha256(rfc8785.dumps(document)).hexdigest()


def _fingerprint() -> Dict[str, Any]:
    """The scorer's arithmetic record plus torch's thread count in this process (the parent probe is TRAINED in the
    fixture, and a training reduction's bits move with the thread count: 1 under xdist, the core count without)."""
    import torch

    from src.services.wsp_score import arithmetic_record

    record = dict(arithmetic_record(1))
    record.pop("scorer_threads", None)
    record["torch_threads"] = int(torch.get_num_threads())
    # The CPU itself (PR #21 CI, 2026-12-28): a CI runner matched every field above yet produced other bytes, because
    # torch's own kernels (the fixture TRAINS the parent) are picked by the CPU's instruction set, which MKL's family
    # does not cover. "Same host" now means the same capability and the same CPU model; any other host compares at
    # the cross-CPU tolerance (memory: goldens need cross-CPU tolerance).
    record["torch_cpu_capability"] = str(torch.backends.cpu.get_cpu_capability())
    record["cpu_model"] = _cpu_model()
    return record


def _cpu_model() -> str:
    """The CPU's model name from /proc/cpuinfo, or `platform.processor()` where there is none."""
    import platform

    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


@pytest.fixture(scope="module")
def observed(pipeline_db, wsp_probe, wsp_captures, tiny_tokenizer):
    """Build, score and import once, exactly as production does; return the raw documents."""
    from safetensors import safe_open

    from src.core import runtime_settings
    from src.core.config import settings
    from src.models.probe_monitor import ProbeMonitor
    from src.schemas.wsp_scoring import BASELINE_KINDS, WspScoreRequest
    from src.services import wsp_import, wsp_score
    from src.services.wsp_bundle import build_bundle

    runtime_settings.reset()
    bundle = new_bundle(pipeline_db, wsp_probe)
    build_bundle(pipeline_db, bundle, tokenizer=tiny_tokenizer, max_seconds=120)
    pipeline_db.refresh(bundle)
    assert bundle.status == "ready", bundle.error
    candidate = make_candidate(bundle, entries=[13])
    available = list(bundle.manifest.get("baselines_available") or [])
    body = {"kind": "miworkbench.wsp-score-request/v1", "bundle_id": bundle.id,
            "bundle_sha256": bundle.bundle_sha256,
            "run_ref": {"miforge_run_id": candidate.run["run_id"],
                        "patch_sha256": candidate.manifest["patch_sha256"], "max_changed_entries": None},
            "heldout_ref": json.loads(json.dumps(bundle.manifest["heldout_ref"])),
            "heads": ([{"label": "parent", "tensors": None}, head_body("candidate", candidate.edited)]
                      + [{"label": f"baseline:{k}", "tensors": None} for k in BASELINE_KINDS if k in available]),
            "primary_sets": []}
    score = wsp_score.score(pipeline_db, WspScoreRequest.model_validate(body))
    done = wsp_import.import_candidate(pipeline_db, run_document=candidate.run, patch_manifest=candidate.manifest,
                                       edit_npz=candidate.npz)
    pipeline_db.expire_all()
    derived = pipeline_db.get(ProbeMonitor, done["probe_id"])
    path = Path(settings.resolve_data_path(derived.weights_path))
    with safe_open(str(path), framework="np") as handle:
        names = list(handle.keys())
        tensors = {name: handle.get_tensor(name) for name in names}
        metadata = handle.metadata() or {}
    # The bias travels as text in the metadata; it is a trained number, so it is compared as one (at tolerance).
    metadata = {k: (float(v) if k == "bias" else v) for k, v in metadata.items()}
    written = {"names": names, "metadata": dict(sorted(metadata.items())),
               "tensors": {name: {"dtype": str(a.dtype), "shape": list(a.shape),
                                  "values": [float(v) for v in a.reshape(-1).tolist()]}
                           for name, a in tensors.items()}}
    digests = {"manifest_tensors": {t["name"]: t["sha256"] for t in bundle.manifest["tensors"]},
               "written_file": hashlib.sha256(path.read_bytes()).hexdigest()}
    return {"manifest": bundle.manifest, "score": score, "import": done, "written": written, "digests": digests}


def _golden_of(observed: Dict[str, Any]) -> Dict[str, Any]:
    documents = {key: _Normaliser()(observed[key]) for key in ("manifest", "score", "import", "written")}
    return {
        "recorded_at": "miWorkbench cafe610f0 (071 base), 2026-12-28",
        "fingerprint": _fingerprint(),
        "documents": documents,
        "exact": {"documents_rfc8785_sha256": {k: _jcs_sha256(v) for k, v in documents.items()},
                  **observed["digests"]},
    }


#: The per-head figures counted at a bar: compared for keys and types only on a host whose arithmetic differs.
AT_THE_BAR = (".metrics.", ".excluded.")


def _differences(want: Any, got: Any, where: str = "$", loose: bool = False) -> List[str]:
    if loose and any(part in where for part in AT_THE_BAR) and isinstance(want, (int, float)) \
            and isinstance(got, (int, float)) and not isinstance(want, bool) and not isinstance(got, bool):
        return []
    if isinstance(want, float) or isinstance(got, float):
        if isinstance(want, bool) or isinstance(got, bool) or not isinstance(want, (int, float)) \
                or not isinstance(got, (int, float)):
            return [f"{where}: {want!r} != {got!r}"]
        if math.isnan(want) and math.isnan(got):
            return []
        return [] if math.isclose(want, got, rel_tol=REL, abs_tol=ABS) else [f"{where}: {want!r} != {got!r}"]
    if type(want) is not type(got):
        return [f"{where}: {type(want).__name__} {want!r} != {type(got).__name__} {got!r}"]
    if isinstance(want, dict):
        if list(want) != list(got):
            return [f"{where}: keys {list(want)} != {list(got)}"]
        return [d for key in want for d in _differences(want[key], got[key], f"{where}.{key}", loose)]
    if isinstance(want, list):
        if len(want) != len(got):
            return [f"{where}: length {len(want)} != {len(got)}"]
        return [d for i, (a, b) in enumerate(zip(want, got)) for d in _differences(a, b, f"{where}[{i}]", loose)]
    return [] if want == got else [f"{where}: {want!r} != {got!r}"]


def test_linear_goldens_unchanged(observed):
    now = _golden_of(observed)
    if os.environ.get("MIWORKBENCH_WSP_GOLDENS_DUMP"):   # diagnosis: what this tree produced, beside the golden
        Path(os.environ["MIWORKBENCH_WSP_GOLDENS_DUMP"]).write_text(json.dumps(now, indent=1) + "\n")
    if WRITE:
        GOLDEN.write_text(json.dumps(now, indent=1, sort_keys=False) + "\n")
        pytest.skip(f"recorded {GOLDEN.name}")
    golden = json.loads(GOLDEN.read_text())
    same_host = golden["fingerprint"] == now["fingerprint"]
    differences = _differences(golden["documents"], now["documents"], loose=not same_host)
    assert differences == [], differences[:20]
    if same_host:
        assert now["exact"] == golden["exact"], "same arithmetic as the recording host, different bytes"
