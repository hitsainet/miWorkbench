"""The single SEMANTIC case, read from the published readout cases file (051 FR-051.5a, R9). INFORMATIONAL since
ENH-016 B3 (contract v2): the acceptance verdict is `jlens_pass_at_k.gate_check` (multihop pass@10 vs the logit lens);
this case is run and recorded beside it, never deciding it.

`docs/schemas/jlens-readout-cases.json` is the producer's file; the image reads its package copy under
`src/schemas/vendored/` (the backend build context is `backend/`), pinned byte-equal by
`tests/unit/test_jlens_readout_cases.py`. miServer runs the same case for the same model, so the prompt the check
runs is the file's, never a constant here.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

CASES_PATH = Path(__file__).resolve().parents[1] / "schemas" / "vendored" / "jlens-readout-cases.json"


@dataclass(frozen=True)
class SemanticCase:
    prompt: str
    expected_intermediate: str
    control_prompt: str
    source: str  # "default" or "per_model:<model_repo>"

    def probe(self) -> Dict[str, str]:
        """The `probe` dict `jlens_fit_tasks._run_semantic_check` takes."""
        return {"prompt": self.prompt, "expected_intermediate": self.expected_intermediate,
                "control_prompt": self.control_prompt}


@lru_cache(maxsize=4)
def _load(path: str) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def semantic_case(model_repo: Optional[str], path: Optional[Path] = None) -> SemanticCase:
    """The per-model case whose `model_repo` equals `model_repo` exactly, else the default case."""
    semantic = _load(str(path or CASES_PATH))["semantic"]
    for entry in semantic.get("per_model", []):
        if model_repo is not None and entry["model_repo"] == model_repo:
            return SemanticCase(entry["prompt"], entry["expected_intermediate"], entry["control_prompt"],
                                f"per_model:{model_repo}")
    d = semantic["default"]
    return SemanticCase(d["prompt"], d["expected_intermediate"], d["control_prompt"], "default")
