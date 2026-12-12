"""MCP server configuration (env prefix ``MCP_``)."""

import logging
import os

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.core import legacy_names

logger = logging.getLogger(__name__)

# HAND-MAINTAINED, and therefore a second registry that can disagree with the
# real one in `tools/__init__.py`. It cannot be derived here: `tools` imports
# this module, so importing it back would be a cycle. A category missing from
# this set is REFUSED at startup even though it is fully registered, which
# looks exactly like the tools not existing.
#
# `test_reachability.py::TestTheCategoryListsAgree` pins the two together
# (VALID == set(all_categories()), DEFAULT ⊆ VALID, no external category in
# DEFAULT). That class was cited here for a year before anyone wrote it; it
# exists since Feature 034. Add a category in BOTH places or neither.
VALID_CATEGORIES = {
    "read", "groups", "steering", "labeling", "experiments", "profiles", "circuits",
    "jlens", "jobs", "models", "probe_monitors",
    # ENH-014 D11 (train W-7): `admin` is retired; a manifest still naming it is warned about and the name dropped.
    # ENH-010 044 (FR-15): weight-space programming (capture_wsp_heldout, import_wsp_candidate).
    "wsp",
    # ENH-014 PW3a (FR-3.0.4, Q-D1 (a)): the SAE lifecycle (feature extraction, SAEs, training, checkpoints, Neuronpedia).
    "saes",
    # ENH-014 PW3b (Q-D1 (a)): the four preset families and their read, and the non-secret settings writes.
    "presets", "settings",
    # Unified MCP (miServer Feature 9): opt-in, functional only with
    # MISERVER_API_URL set — never in DEFAULT_CATEGORIES.
    "miserver_runtime", "miserver_clusters", "miserver_sensing", "miserver_circuits",
    "miserver_models", "miserver_probes",
    # Feature 034 (FR-16): opt-in like every external category.
    "miserver_inference",
    # ENH-016 051 (FR-051.16): miServer's J-Lens mount and readout (contract v1.37), opt-in like every external category.
    "miserver_jlens",
    # Feature 034 (FR-8): the miDataworks proxy; functional only with MIDATAWORKS_API_URL set.
    "dataworks",
}
DEFAULT_CATEGORIES = (
    "read,groups,steering,labeling,experiments,profiles,circuits,jlens,jobs,models,"
    "probe_monitors,wsp,saes,presets,settings"
)


class MCPSettings(BaseSettings):
    """Runtime configuration for the miWorkbench MCP server."""

    model_config = SettingsConfigDict(env_prefix="MCP_", extra="ignore")

    auth_token: str = Field(default="", description="Bearer token required on the HTTP transport")
    allow_anonymous: bool = Field(
        default=False, description="Permit startup without a token (stdio/localhost dev only)"
    )
    host: str = Field(default="0.0.0.0", description="Bind host (LAN-reachable by default)")
    port: int = Field(default=8765)
    tool_categories: str = Field(default=DEFAULT_CATEGORIES)
    steering_max_concurrent: int = Field(default=2, ge=1)
    #: Feature 039 (FR-15, D3 (a)): how long `miserver_recalibrate_probe` reuses miServer's OpenAPI
    #: document to decide whether `ProbeRecalibrationRequest` advertises `decision_digest` /
    #: `decision_revision`. Per process, keyed by miServer's URL. 0 disables the cache (one extra GET
    #: per push).
    #: ENH-009 P9 (043, P9-D7): read as `MCP_MISERVER_OPENAPI_TTL_SECONDS`, and under the old name
    #: `MCP_MILLM_OPENAPI_TTL_SECONDS` for one release (FTASKS 8.1 removes it).  # p9: keep, old operator name read for one release (P9-D7)
    miserver_openapi_ttl_seconds: int = Field(
        default=60, ge=0,
        validation_alias=AliasChoices("miserver_openapi_ttl_seconds", "MCP_MISERVER_OPENAPI_TTL_SECONDS",
                                      "MCP_MILLM_OPENAPI_TTL_SECONDS"))  # p9: keep, old operator name read for one release (P9-D7)
    steering_max_new_tokens: int = Field(default=512, ge=1, le=2048)
    steering_approval: bool = Field(
        default=False, description="Route agent steering through operator approval"
    )
    # ENH-008 (D1, 2026-10-28): `millm_load_approval` (MCP_MILLM_LOAD_APPROVAL) is GONE. miServer now  # p9: keep, an old variable name, still read or refused by name
    # gates every agent model load in its own approval queue, unconditionally, as miDataworks and
    # miForge do; miWorkbench's proxies relay its pending answer and have nothing to switch.
    #: 2026-10-19 (MCP gap closure): an agent's probe TRAINING RUN or probe EVALUATION holds a GPU
    #: for minutes to hours, and every other GPU job queues behind it. Caller-executed approval,
    #: the `millm_load_model` shape. FAILS CLOSED — `True` in code and in `k8s/base/mcp.yaml`.
    probe_gpu_approval: bool = Field(
        default=True,
        description="Route agent probe training runs and evaluations through operator approval",
    )

    # Backend base URL — not MCP_-prefixed; matches worker convention.
    @property
    def api_url(self) -> str:
        # 042 FR-042.8: MIWORKBENCH_API_URL (the old MISTUDIO_API_URL is retired since ENH-009 P7: never read).  # p9: keep, an old variable name, still read or refused by name
        return (legacy_names.env("MIWORKBENCH_API_URL") or "http://localhost:8000").rstrip("/")

    #: Per-instance override for `miserver_api_url`, so a caller that needs the
    #: miserver_* categories to register can say so WITHOUT touching os.environ.
    #: MIS-E2E-115: the howto tool used `os.environ.setdefault` for this, a
    #: permanent process mutation — after any agent read the docs, the
    #: unauthenticated `/health` endpoint advertised the placeholder URL as the
    #: real configuration for the life of the process.
    miserver_api_url_override: str = Field(
        default="",
        description="Overrides MISERVER_API_URL for this settings object only",
    )

    # miServer base URL (Unified MCP, Feature 9). Empty = miserver_* categories
    # are skipped at registration even when requested (logged once).
    @property
    def miserver_api_url(self) -> str:
        if self.miserver_api_url_override:
            return self.miserver_api_url_override.rstrip("/")
        # 042 FR-042.8: MISERVER_API_URL (the old MILLM_API_URL is retired since ENH-009 P7: never read).  # p9: keep, an old variable name, still read or refused by name
        # Renamed from `millm_api_url` with the product row at the P3 cut (FTASKS 12.19).  # p9: keep, rename history
        return (legacy_names.env("MISERVER_API_URL") or "").rstrip("/")

    #: Per-instance override for `midataworks_api_url` (Feature 034, FR-6), the
    #: same shape as `miserver_api_url_override` and for the same MIS-E2E-115 reason.
    midataworks_api_url_override: str = Field(
        default="",
        description="Overrides MIDATAWORKS_API_URL for this settings object only",
    )

    # miDataworks base URL (Feature 034). Empty = the `dataworks` category is
    # skipped at registration even when requested (logged once). NOT
    # `DATAWORKS_API_URL`: that is the variable miDataworks' OWN MCP server
    # reads (miDataworks ADR-016) — a different process with a different job.
    @property
    def midataworks_api_url(self) -> str:
        if self.midataworks_api_url_override:
            return self.midataworks_api_url_override.rstrip("/")
        return os.environ.get("MIDATAWORKS_API_URL", "").rstrip("/")

    #: Per-instance override for `miforge_api_url` (MCP gap G9), the `miserver_api_url_override` shape.
    miforge_api_url_override: str = Field(
        default="",
        description="Overrides MIFORGE_API_URL for this settings object only",
    )

    # miForge base URL (MCP gap G9, 2026-10-21). Read ONLY by `gpu_preflight`, which lists
    # miForge's active training runs beside miWorkbench's jobs. Empty = reported as "not
    # configured", never an error: miWorkbench stands alone without miForge.
    @property
    def miforge_api_url(self) -> str:
        if self.miforge_api_url_override:
            return self.miforge_api_url_override.rstrip("/")
        return os.environ.get("MIFORGE_API_URL", "").rstrip("/")

    def categories_given(self) -> bool:
        """Was MCP_TOOL_CATEGORIES given (an environment value or an argument), and not blank?

        ENH-014 PW1 Q-A6 (operator decision ENH014-FPRD-ALL, 2026-11-29): when it is NOT given, an external
        product's categories are on exactly when that product's address is set (`_default_categories`). A blank
        value counts as not given, so compose's `${MCP_TOOL_CATEGORIES:-}` means "the defaults"."""
        return "tool_categories" in self.model_fields_set and bool(self.tool_categories.strip())

    def _default_categories(self) -> set[str]:
        """`DEFAULT_CATEGORIES`, plus every category of each external product whose address is set (Q-A6).

        `DEFAULT_CATEGORIES` itself holds no external category (TestTheCategoryListsAgree): a product's tools
        answer `unavailable` on every call where that product is not deployed, so they come on with its ADDRESS,
        never by a constant. The product map is `tools.EXTERNAL_PRODUCTS`, read at call time: `tools` imports this
        module, so a module-level import would be a cycle."""
        from .tools import EXTERNAL_PRODUCTS

        out = {c.strip() for c in DEFAULT_CATEGORIES.split(",") if c.strip()}
        for product in EXTERNAL_PRODUCTS:
            if getattr(self, product.spec.url_attr):
                out |= set(product.categories)
        return out

    def requested_categories(self) -> set[str]:
        """What MCP_TOOL_CATEGORIES asked for, recognised or not, each name mapped through
        `legacy_names.CATEGORY_ALIASES` first (042 TPD-5). The map is empty since ENH-009 P7: an old
        `millm_*` key is an unknown category (test_legacy_retired.py::test_old_category_keys_unknown).  # p9: keep, retired category key, named as retired

        Not given (Q-A6): the defaults plus the external categories whose product's address is set."""
        if not self.categories_given():
            return self._default_categories()
        return {legacy_names.map_category(c.strip()) for c in self.tool_categories.split(",") if c.strip()}

    def unknown_categories(self) -> set[str]:
        """Requested names this BUILD does not recognise.

        Surfaced on /health so an unrecognised name is visible rather than
        silent — it is dropped, not honoured, and something has to say so.
        """
        return self.requested_categories() - VALID_CATEGORIES

    def enabled_categories(self) -> set[str]:
        """The recognised categories, with unknown names WARNED AND DROPPED.

        This used to raise, which turned every category addition into a
        guaranteed crashloop window. The manifest and the image ship on
        DIFFERENT SCHEDULES: ArgoCD syncs `k8s/base/mcp.yaml` within minutes
        and the backend image takes about nine, so for that gap the new
        manifest runs against an image whose VALID_CATEGORIES predates it.
        Adding `models` and `miserver_models` did exactly this — six restarts, and
        only the rolling update kept a healthy pod serving. Had the old pod
        been evicted in that window the MCP server would have been down
        outright, for a config that becomes valid on its own minutes later.

        Dropping the raise costs nothing for the case it was defending. A typo
        in the deployed manifest is caught in CI by
        `test_every_deployed_category_is_VALID`, which reads the manifest and
        checks it against these names — so the startup crash was a redundant
        second line of defence with an outage attached. What remains for an
        operator setting the variable by hand somewhere else is this warning
        plus `unknown_categories` on /health.

        FAIL-CLOSED IS PRESERVED WHERE IT MATTERS: an unrecognised name enables
        nothing. It is dropped, never honoured.
        """
        requested = self.requested_categories()
        unknown = requested - VALID_CATEGORIES
        if unknown:
            logger.warning(
                "Ignoring unknown MCP tool categories: %s (valid: %s). "
                "Expected transiently while a manifest change leads its image; "
                "if it persists, it is a typo and those tools are OFF.",
                sorted(unknown), sorted(VALID_CATEGORIES),
            )
        return requested & VALID_CATEGORIES
