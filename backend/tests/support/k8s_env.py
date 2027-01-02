"""A container's environment as Kubernetes builds it from `k8s/base`: every `envFrom` ConfigMap's data, then the
container's own `env` entries over it (the apiserver's order). The sibling URLs live in one ConfigMap
(`k8s/base/sibling-urls.yaml`) taken by `envFrom`, so a reader of `env` alone would see none of them.

Parsed YAML, never a regex. A ConfigMap a container names that `k8s/base` does not hold is an error, not an empty map.
"""
from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import yaml

BASE = Path(__file__).resolve().parents[3] / "k8s" / "base"


@functools.lru_cache(maxsize=None)
def _config_maps(base: str = str(BASE)) -> dict[str, dict[str, str]]:
    maps: dict[str, dict[str, str]] = {}
    for path in sorted(Path(base).glob("*.yaml")):
        for doc in yaml.safe_load_all(path.read_text(encoding="utf-8")):
            if isinstance(doc, dict) and doc.get("kind") == "ConfigMap":
                maps[doc["metadata"]["name"]] = {k: str(v) for k, v in (doc.get("data") or {}).items()}
    return maps


def container_env(container: dict[str, Any], *, literal_only: bool = False, base: Path = BASE) -> dict[str, Any]:
    """`{name: value}`: `envFrom` ConfigMap data first, then `env` (a `valueFrom` entry maps to its `valueFrom`, or is
    left out with `literal_only`)."""
    maps = _config_maps(str(base))
    env: dict[str, Any] = {}
    for source in container.get("envFrom") or []:
        ref = source.get("configMapRef")
        if ref is None:
            continue
        if ref["name"] not in maps:
            raise AssertionError(f"envFrom names ConfigMap {ref['name']!r}, which {base} does not hold")
        env.update(maps[ref["name"]])
    for e in container.get("env") or []:
        if "value" in e:
            env[e["name"]] = e["value"]
        elif not literal_only:
            env[e["name"]] = e.get("valueFrom")
    return env
