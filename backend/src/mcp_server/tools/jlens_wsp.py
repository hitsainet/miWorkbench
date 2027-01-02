"""J-Lens weight-space programming bundles (category `wsp`; 056 tasks 1.3, 2.2; FR-1, FR-2).

`build_jlens_wsp_bundle` cuts a lens's layers (`jlens_layers`) or a 054 watchlist version (`jlens_watchlist`) into
miForge 025's bundle, `capture_jlens_wsp_heldout` captures its held-out sets for the scorer, and
`fit_jlens_wsp_baseline` fits a `jlens_layers` bundle's refit baseline (053's fit, into the bundle directory). All three load
the lens's model on a card. Their routes carry a GPU approval gate (`build_jlens_wsp_bundle`, `capture_jlens_wsp_heldout`,
`fit_jlens_artifact`) that FILES an approval for an agent calling the REST route directly; the MCP pod is exempt (045
FR-13, as for fit_jlens_artifact and the pass@k run), so from this server each is a plain post that QUEUES AT ONCE, with
no approval step (G-I, 2026-12-21: the descriptions said they waited, and live calls ran directly).
"""
from __future__ import annotations

from typing import Annotated, Any, Optional

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from ..client import MiWorkbenchClient
from ..config import MCPSettings
from .jlens import GPU_PARAMETER


def register(mcp: MCPServer, client: MiWorkbenchClient, settings: MCPSettings) -> None:
    @mcp.tool()
    async def build_jlens_wsp_bundle(
        slug: Annotated[str, Field(min_length=1, max_length=255, description="The lens id (list_jlens_artifacts) to cut the bundle from")],
        layers: Annotated[list[int], Field(min_length=1, max_length=256, description="0-based model layers to bundle as lens_layer.<n>; each must be fitted by the lens")],
        watchlist_version_id: Annotated[Optional[str], Field(max_length=36, description="A 054 watchlist version of this lens: builds a jlens_watchlist bundle instead of jlens_layers")] = None,
        calibration_source: Annotated[Optional[dict[str, Any]], Field(description="REQUIRED with watchlist_version_id: the version's calibration rows as its calibration named them ({kind: inline, rows} | {kind: dataset, dataset_id, split} | {kind: midataworks, version_id}); the thresholds are re-cut on them in the bundle's units")] = None,
        heldout_sets: Annotated[Optional[list[str]], Field(min_length=1, max_length=32, description="The evaluation sets the bundle holds out (its heldout_ref; capture_jlens_wsp_heldout captures them). Omit for the default multihop, multilingual, poetry_heldout. A practice set (association, order_ops, poetry, typo) or an unknown name is refused 422 with the choices listed")] = None,
        gpu: Annotated[str, Field(description=GPU_PARAMETER)] = "auto",
    ) -> Any:
        """Build a J-Lens WSP bundle for miForge (056; GPU). From this server the build QUEUES AT ONCE, with no
        approval step (the MCP pod is exempt from the route's GPU gate; an agent calling the REST route directly
        files a `build_jlens_wsp_bundle` approval and waits for the operator).

        `jlens_layers`: the named layers' lens matrices as stored (editable), the unembedding and the model's final
        norm (read-only), and practice residuals from the vendored evaluation sets (multihop, multilingual and
        the public-domain poetry_heldout stay held out by default; `heldout_sets` names another choice, recorded in
        the bundle's heldout_ref and read back by list_jlens_wsp_bundles). `jlens_watchlist`: the version's concept directions and thresholds (editable) beside the lens;
        the thresholds are RE-CUT in miForge's units (a token's largest d.h over the bundled layers) on the
        version's calibration rows (`calibration_source`) at the version's per-concept target, and those rows
        become the bundle's labelled calibration set.
        Answers `{bundle_id, task_id, status: "building"}`; poll get_task_status. Then capture its held-out sets
        with capture_jlens_wsp_heldout before miForge scores a candidate."""
        body: dict[str, Any] = {"layers": layers, "gpu": gpu}
        if watchlist_version_id is not None:
            body["watchlist_version_id"] = watchlist_version_id
        if calibration_source is not None:
            body["calibration_source"] = calibration_source
        if heldout_sets is not None:
            body["heldout_sets"] = heldout_sets
        return await client.post(f"/jlens/artifacts/{slug}/wsp-bundles", json_body=body)

    @mcp.tool()
    async def capture_jlens_wsp_heldout(
        bundle_id: Annotated[str, Field(min_length=1, max_length=64, description="A ready J-Lens WSP bundle (wsb_…)")],
        gpu: Annotated[str, Field(description=GPU_PARAMETER)] = "auto",
    ) -> Any:
        """Capture a J-Lens WSP bundle's held-out sets (GPU): each token's residual at the bundled layers and the
        model's own next-token top-k, kept beside the bundle and never served. The scorer refuses `capture_not_ready`
        until this has run. From this server the capture QUEUES AT ONCE, with no approval step (the MCP pod is exempt
        from the route's GPU gate; an agent calling the REST route directly files a `capture_jlens_wsp_heldout`
        approval and waits for the operator). Unlike the probe capture_wsp_heldout, which always waits. Answers
        `{bundle_id, task_id, status: "capturing"}`; poll get_task_status."""
        return await client.post(f"/jlens/wsp-bundles/{bundle_id}/heldout-capture", json_body={"gpu": gpu})

    @mcp.tool()
    async def fit_jlens_wsp_baseline(
        bundle_id: Annotated[str, Field(min_length=1, max_length=64, description="A ready jlens_layers WSP bundle (wsb_…)")],
        n_prompts: Annotated[Optional[int], Field(ge=100, le=20000, description="The corpus budget (prompts drawn from the default fit corpus); default: as many as the lens was fitted on")] = None,
        corpus_offset: Annotated[int, Field(ge=0, description="Where the draw starts in the default corpus stream")] = 0,
        gpu: Annotated[str, Field(description=GPU_PARAMETER)] = "auto",
    ) -> Any:
        """Fit a jlens_layers bundle's REFIT BASELINE (GPU; QUEUES AT ONCE from this server, as fit_jlens_artifact
        does: an agent calling the REST route directly files a `fit_jlens_artifact` approval instead): a fresh fit of the bundle's layers on the same corpus budget, run by the fit task with the bundle's
        directory as its output, never staged or published as a lens. The scorer refuses baseline_not_available until
        it has run; list_jlens_wsp_bundles shows `refit_baseline: ready`. Answers `{bundle_id, task_id, status:
        "fitting"}`; poll get_task_status."""
        body: dict[str, Any] = {"corpus_offset": corpus_offset, "gpu": gpu}
        if n_prompts is not None:
            body["n_prompts"] = n_prompts
        return await client.post(f"/jlens/wsp-bundles/{bundle_id}/refit-baseline", json_body=body)

    @mcp.tool()
    async def list_jlens_wsp_bundles(
        slug: Annotated[str, Field(min_length=1, max_length=255, description="The lens id")],
    ) -> Any:
        """A lens's J-Lens WSP bundles, newest first: kind, status, layers, held-out capture state (no file names)."""
        return await client.get(f"/jlens/artifacts/{slug}/wsp-bundles")
