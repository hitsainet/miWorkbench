"""Model loads must never use Hugging Face Hub kernels; GPU containers need a writable Triton cache.

2026-12-23 (task ba79f680): transformers 5.27 defaults ``from_pretrained`` to hub kernels, so a
J-Lens intervention ran Llama with a downloaded Liger RMSNorm in place of the model's own, and
crashed when Triton tried to write its cache under an unwritable $HOME. ``src/__init__.py``
switches the kernels off; the manifests point the caches at /data.
"""

import os
import subprocess
import sys
from pathlib import Path

import yaml

BACKEND = Path(__file__).resolve().parents[2]
REPO = BACKEND.parent

_PROBE = """
import os
import src  # every entry point imports the package first
from transformers.utils import ENV_VARS_TRUE_VALUES
# transformers 5.27: `use_kernels=None` becomes True unless this variable parses as true-false.
value = os.environ.get("USE_HUB_KERNELS", "YES")
print("ENABLED" if value.upper() in ENV_VARS_TRUE_VALUES else "DISABLED")
"""


def test_importing_the_backend_turns_hub_kernels_off_even_when_inherited_on():
    env = {**os.environ, "USE_HUB_KERNELS": "YES"}
    out = subprocess.run(
        [sys.executable, "-c", _PROBE], cwd=BACKEND, env=env, capture_output=True, text=True, timeout=300
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == "DISABLED"


def _gpu_containers(doc):
    for c in doc.get("spec", {}).get("template", {}).get("spec", {}).get("containers", []) or []:
        env = {e["name"]: e.get("value") for e in c.get("env", []) or []}
        if env.get("NVIDIA_VISIBLE_DEVICES") not in (None, "void", "none", ""):
            yield c["name"], env


def test_every_gpu_container_sets_a_writable_triton_cache():
    seen = []
    for path in sorted((REPO / "k8s" / "base").glob("*.yaml")):
        for doc in yaml.safe_load_all(path.read_text()):
            if not doc or doc.get("kind") not in ("Deployment", "StatefulSet", "Job"):
                continue
            for name, env in _gpu_containers(doc):
                seen.append(name)
                for var in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
                    assert (env.get(var) or "").startswith("/data/"), f"{path.name}:{name} {var}={env.get(var)}"
    assert {"backend", "celery-worker", "celery-gpu-workers"} <= set(seen), seen


def test_compose_gpu_services_set_a_writable_triton_cache():
    for fname in ("docker-compose.yml", "docker-compose.hub.yml"):
        services = yaml.safe_load((REPO / fname).read_text())["services"]
        gpu = [
            n for n, s in services.items()
            if any(d.get("driver") == "nvidia"
                   for d in (((s.get("deploy") or {}).get("resources") or {}).get("reservations") or {}).get("devices", []))
        ]
        assert gpu, fname
        for n in gpu:
            env = services[n].get("environment") or {}
            assert str(env.get("TRITON_CACHE_DIR", "")).startswith("/data/"), f"{fname}:{n}"
