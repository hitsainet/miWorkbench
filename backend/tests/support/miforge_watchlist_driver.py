"""Run INSIDE miForge's interpreter by `test_jlens_handoff_exports.py` (cross-repo, BR-135 (5)).

It serves the bytes miWorkbench's two export routes actually returned, at the routes' real paths, and calls
miForge's own `services.watchlist_source.pin` on them: the consumer reads the producer's real shapes, not a fixture
built to agree with it. Prints one JSON line: what was pinned, or the refusal.

Arguments: <miforge backend dir> <response dir> <handoff route> <lens route> <watchlist name>.
The response dir holds `document.body`, `lens.body` and `headers.json` exactly as the routes served them.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def main() -> int:
    backend, responses, handoff_route, lens_route, name = sys.argv[1:6]
    sys.path[:0] = [str(Path(backend) / "src"), backend]
    os.environ["ACTIVATION_SOURCE_BASE_URL"] = "http://miworkbench.invalid:8000"
    import httpx

    from schemas.run_definition import WatchlistBlock
    from services import watchlist_source

    root = Path(responses)
    headers = json.loads((root / "headers.json").read_text())
    served = {handoff_route: ("document.body", headers["document"]), lens_route: ("lens.body", headers["lens"])}
    seen: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.url.path in served:
            body, hdrs = served[request.url.path]
            return httpx.Response(200, content=(root / body).read_bytes(), headers=hdrs)
        return httpx.Response(404, json={"detail": "Not Found"})

    block = WatchlistBlock(handoff_route=handoff_route, lens_route=lens_route, watchlist=name,
                           sample={"part_id": "part-1", "split": None, "size": 3, "seed": 11}, cadence="test")
    try:
        pinned = watchlist_source.pin(block, transport=httpx.MockTransport(handle))
    except Exception as exc:  # a refusal is reported, not raised: the caller asserts on it
        print(json.dumps({"refused": getattr(exc, "code", type(exc).__name__), "message": str(exc)[:500],
                          "requests": seen}))
        return 0
    print(json.dumps({"handoff_id": getattr(pinned, "handoff_id", None), "lens_sha256": getattr(pinned, "lens_sha256", None),
                      "layers": list(getattr(pinned, "layers", ()) or ()), "kind": type(pinned).__name__,
                      "requests": seen}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
