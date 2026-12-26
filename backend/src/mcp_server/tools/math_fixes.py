"""ENH-018 math corrections (feature 057; category: read).

``get_l1_advice`` (FR-057.1) relays ``GET /training/l1-advice``: the one λ table the framework default, the validator
and the Training panel's help also read. ``list_math_fixes``, ``list_math_rerun_items`` and ``get_math_fix_stamps``
(FR-057.39) relay ``GET /math-fixes``, ``/math-fixes/rerun-list`` and ``/math-fixes/stamps``: the Settings "Re-run list"
panel and the "computed before" chip read the same routes.
"""

from typing import Annotated, Any, Optional

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from ..client import MiWorkbenchClient
from ..config import MCPSettings


def register(mcp: MCPServer, client: MiWorkbenchClient, settings: MCPSettings) -> None:
    @mcp.tool()
    async def get_l1_advice(
        architecture: Annotated[str, Field(description=(
            "The L1 framework: standard_anthropic, standard_saelens, skip or transcoder ('standard' reads as "
            "standard_saelens). topk, batchtopk and jumprelu have no λ and are refused."))],
        d_model: Annotated[int, Field(description="Input width at the hook (the model's hidden size), at least 1",
                                      ge=1)],
        latent_dim: Annotated[int, Field(description="SAE width (number of latents), at least 1", ge=1)],
    ) -> Any:
        """The advised L1 sparsity weight (λ, `l1_alpha`) for an SAE training, with its warning bars and formula.

        `architecture` is an L1 framework: `standard_anthropic` (λ = 5 / d_model: the paper's 5 is on the summed
        squared error, this loss is the element mean), or `standard_saelens`, `skip`, `transcoder`
        (λ = 5e-4 · sqrt(16384 / latent_dim)). `d_model` is the input width at the hook, `latent_dim` the SAE width.
        Answers {default, warn_below, warn_above, formula, source, ...}; a training that omits `l1_alpha` uses
        `default`. Other architectures (topk, batchtopk, jumprelu) have no λ and are refused (422)."""
        return await client.get("/training/l1-advice", architecture=architecture, d_model=d_model,
                                latent_dim=latent_dim)

    @mcp.tool()
    async def list_math_fixes() -> Any:
        """Every ENH-018 math correction (feature 057) with how many stored artifacts were computed before it.

        Answers {fixes: [{id, findings, kinds, label, applies_to, count, unchecked_kinds}], counted_at}. A stored
        number is never recomputed: an artifact computed before a fix keeps its value and carries the fix's label.
        `list_math_rerun_items` names those artifacts and the tool that re-runs each."""
        return await client.get("/math-fixes")

    @mcp.tool()
    async def list_math_rerun_items(
        fix_id: Annotated[Optional[str], Field(description="One fix id (from list_math_fixes); omit for every fix")] = None,
        limit: Annotated[int, Field(description="Items per fix, 0 to 500", ge=0, le=500)] = 50,
        offset: Annotated[int, Field(description="Items to skip per fix", ge=0)] = 0,
    ) -> Any:
        """Stored artifacts computed before each ENH-018 fix, with the MCP tool and arguments that re-run each.

        Answers {fixes: [{id, findings, label, count, items: [{kind, id, name, created_at, rerun: {tool, args} |
        null}], unchecked_kinds}], counted_at}; `count` is the total, `items` one page. `rerun` null means label
        only. Re-running is your call: nothing here starts work. An unknown fix id is refused (422)."""
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if fix_id is not None:
            params["fix_id"] = fix_id
        return await client.get("/math-fixes/rerun-list", **params)

    @mcp.tool()
    async def get_math_fix_stamps(
        kind: Annotated[str, Field(description="Artifact kind, e.g. training, circuit_run, probe_run, cluster_profile")],
        artifact_id: Annotated[str, Field(description="The artifact's id")],
    ) -> Any:
        """Which ENH-018 fixes one stored artifact was computed with, and which it was computed before.

        Answers {kind, id, stamps: [fix id], missing: [{id, label, findings}]}; each `missing` entry is the
        "computed before ENH-018 fix ..." label the interface shows beside the number. Unknown kind: 422."""
        return await client.get("/math-fixes/stamps", kind=kind, artifact_id=artifact_id)
