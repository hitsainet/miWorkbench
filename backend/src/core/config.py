"""Configuration management using Pydantic Settings.

This module provides typed configuration loaded from environment variables.
All settings are validated at startup to fail fast if misconfigured.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, PostgresDsn, RedisDsn, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _runner_floor(name: str) -> int:
    """The vendored runner contract's floor for one limit (Feature 040 S4): the default of a `code_rule_*` setting."""
    from ..rule_runner.contract import floor

    return floor()[name]


@dataclass(frozen=True)
class LegacySettingsRow:
    """One renamed environment variable that maps to a `Settings` field (042 FTID §3.2)."""

    new: str            # the variable an operator sets now
    old: str            # the variable it replaces (read as a fallback, recorded)
    field: str          # the Settings field
    key_forms: tuple[str, ...]  # every key the field can arrive under in the validator's input
    #: Key forms the OLD name still outranks unless the NEW variable itself is in the environment. The
    #: PIN bypass documented `MISTUDIO_BYPASS_PIN` as winning over the field name `BYPASS_SETTINGS_PIN`;  # p9: keep, an old variable name, still read or refused by name
    #: pydantic-settings hands the latter in under the first alias, so without this the field name would
    #: newly beat the old documented name (and could switch the bypass ON). Precedence: new > old > field.
    old_outranks: tuple[str, ...] = ()


#: 042 FR-042.8 / PD-2: the `legacy_names.ENV` rows that are Settings fields. The other rows are read
#: directly through `legacy_names.env()` where they are used.
LEGACY_SETTINGS_ROWS: tuple[LegacySettingsRow, ...] = (
    LegacySettingsRow("MISERVER_API_URL", "MILLM_API_URL", "miserver_api_url", ("miserver_api_url",)),  # p9: keep, an old variable name, still read or refused by name
    LegacySettingsRow("MIWORKBENCH_BYPASS_PIN", "MISTUDIO_BYPASS_PIN", "bypass_settings_pin",  # p9: keep, an old variable name, still read or refused by name
                      ("MIWORKBENCH_BYPASS_PIN", "bypass_settings_pin"),
                      old_outranks=("MIWORKBENCH_BYPASS_PIN",)),
)


def apply_legacy_env(data: object, rows: tuple[LegacySettingsRow, ...] = LEGACY_SETTINGS_ROWS) -> object:
    """The `Settings` before-validator's logic (042 FTID §3.2, measured key forms; TI-1).

    pydantic-settings hands a `mode="before"` validator an aliased field under its FIRST alias, a plain
    field under its lower-case name, an init keyword under the field name, and an OLD name kept in the
    `.env` file under its lower-case name (even with `extra="ignore"`). So, for each row: the field is
    PRESENT when any of its key forms is in `data` (case-insensitively); when absent, the old value comes
    from `data[old.lower()]` (dotenv) or `os.environ[old]`, the use is recorded, and the field is set; the
    new value always wins. `old.lower()` is popped in every case (it is not a field).
    `test_settings_validator_key_forms.py` pins the forms against the installed library.
    """
    if not isinstance(data, dict):
        return data
    from . import legacy_names

    lowered = {str(k).lower(): k for k in data}
    environ_upper = {k.upper() for k, v in os.environ.items() if v}
    for row in rows:
        dotenv_key = lowered.get(row.old.lower())
        dotenv_value = data.pop(dotenv_key) if dotenv_key is not None else None
        if legacy_names.is_retired(row.new):
            # ENH-009 P7 (042 FTASKS 18.4): a retired old name is never read. Still set (in the `.env` file or
            # the environment), it is reported in `retired_but_set` so S001's sampler sees the leftover.
            from_env = next((v for k, v in os.environ.items() if k.upper() == row.old.upper() and v), None)
            if dotenv_value not in (None, "") or from_env is not None:
                legacy_names.mark_retired_but_set(row.old)
            continue
        # A key form holding an EMPTY value is absent (FTID §3.2: the new name wins when set AND non-empty), as
        # `legacy_names.env()` reads it in the MCP pod (review rev-mistudio-p0 F6: `MISERVER_API_URL=""` with  # p9: keep, rename history
        # `MILLM_API_URL` set left the backend unconnected while the MCP pod used the old address).  # p9: keep, an old variable name, still read or refused by name
        present = [form for form in row.key_forms
                   if form.lower() in lowered and data[lowered[form.lower()]] not in (None, "")]
        if present and row.old_outranks and row.new.upper() not in environ_upper \
                and all(form in row.old_outranks for form in present):
            present = []  # only the field name arrived (under the alias key): the old name still outranks it
        if present:
            continue
        # Case-insensitively, as pydantic-settings reads every field here (`case_sensitive=False`).
        from_env = next((v for k, v in os.environ.items() if k.upper() == row.old.upper() and v), None)
        value = dotenv_value if dotenv_value not in (None, "") else from_env
        if value is not None:
            # In force for the process's life: a dotenv value never shows in `os.environ`, so `refresh()` must
            # re-stamp it by this mark (review rev-mistudio-p0 F7).  # p9: keep, rename history
            legacy_names.record_in_force("env", row.old, row.new)
            for form in row.key_forms:
                data.pop(lowered.get(form.lower(), form), None)
            data[row.field] = value
    return data


#: Feature 040 S4 Review R2 debt D2 / D5: the CEILING the deployed rule runner enforces on each request limit
#: (`RUNNER_MAX_*`: the runner refuses a request asking more, `limit_above_ceiling`, and every code rule would read
#: pending). Setting -> (ceiling, the runner's variable). It is the runner's `RunnerConfig` read with the environment
#: `k8s/base/rule-runner.yaml` gives it — `test_review_r2_s4_debt.py` derives it from both and fails on any drift —
#: so a manifest change moves this table in the same commit. `RUNNER_MAX_MEMORY_BYTES` is set in the manifest so
#: that every lane slot at the ceiling fits the pod's memory limit (D5).
CODE_RULE_RUNNER_CEILINGS: dict[str, tuple[int, str]] = {
    "code_rule_call_fuel": (1 << 35, "RUNNER_MAX_CALL_FUEL"),
    "code_rule_load_fuel": (1 << 31, "RUNNER_MAX_LOAD_FUEL"),
    "code_rule_prelude_fuel": (1 << 31, "RUNNER_MAX_PRELUDE_FUEL"),
    "code_rule_memory_bytes": (256 << 20, "RUNNER_MAX_MEMORY_BYTES"),
    "code_rule_input_code_points": (1 << 20, "RUNNER_MAX_INPUT_CODE_POINTS"),
    "code_rule_output_bytes": (1 << 16, "RUNNER_MAX_OUTPUT_BYTES"),
    "code_rule_wall_ms": (60_000, "RUNNER_MAX_WALL_MS"),
}


#: miForge's `ENVIRONMENT` words and ours (debt 6, one `.env` shared by both apps).
_SIBLING_ENVIRONMENT_WORDS: dict[str, str] = {"dev": "development", "prod": "production", "ci": "test"}


class Settings(BaseSettings):
    """Application settings loaded from environment variables.

    All settings are loaded from .env file or environment variables.
    Validation happens at startup to ensure proper configuration.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Database Configuration
    database_url: PostgresDsn = Field(
        description="Async PostgreSQL connection URL (postgresql+asyncpg://...)"
    )

    # Redis Configuration
    redis_url: RedisDsn = Field(description="Redis connection URL")

    # Celery Configuration
    celery_broker_url: RedisDsn = Field(description="Celery broker URL (Redis)")
    celery_result_backend: RedisDsn = Field(description="Celery result backend URL (Redis)")
    # Multi-GPU Phase 3 (0xcc/plans/Multi-GPU-Plan.md). "per_card": one solo
    # worker per GPU (workers/gpu_supervisor.py), GPU jobs dispatched to
    # gpu.<uuid> / gpu.auto and run under a GPU lease. "single": one worker
    # consumes every GPU queue, as before Phase 3 (docker-compose, development).
    gpu_worker_mode: Literal["single", "per_card"] = Field(
        default="single",
        description="GPU worker topology: 'single' (one worker) or 'per_card' (one per GPU)",
    )

    # Data Storage Paths
    data_dir: Path = Field(default=Path("/data"), description="Root data directory")
    backend_dir: Path = Field(
        default=Path("/app"), description="Backend application directory (where src/ lives)"
    )

    # CORS Configuration
    allowed_origins: list[str] = Field(
        default=[
            "http://localhost:3000",
            "http://localhost",
            # THE DEPLOYED HOSTNAMES MUST BE HERE.
            #
            # This list gained a second consumer in MIS-E2E-105: Socket.IO's
            # `cors_allowed_origins` moved from "*" to this setting. Nothing had
            # depended on it before, so it still listed only localhost — and
            # every browser on a real hostname got **403 on the WebSocket
            # upgrade**. socket.io then falls back to polling forever, which
            # LOOKS connected: REST works, the page renders, and only pushed
            # events silently never arrive. Reported 2026-08-25 as "progress
            # only updates when I refresh".
            #
            # A CLI client sends no Origin header and is allowed, so probing
            # with curl or python-socketio does not reproduce it. Only a browser
            # does.
            # ENH-009 P7 (042 FTASKS 18.8): the deployed names since the rebrand. Until P7 this default
            # still listed only the OLD names (k8s overrides it, so production never read it).
            "http://k8s-miworkbench.hitsai.local",
            "https://k8s-miworkbench.hitsai.local",
            "http://miworkbench.hitsai.net",
            "https://miworkbench.hitsai.net",
        ],
        description=(
            "Allowed CORS origins. Consumed by Socket.IO's cors_allowed_origins "
            "as well as HTTP CORS — an origin missing here cannot upgrade to a "
            "WebSocket and silently degrades to polling-only."
        ),
    )

    # Security
    secret_key: str = Field(
        min_length=32, description="Secret key for signing tokens (min 32 characters)"
    )
    # THE DOCUMENTED NAME IS THE PRIMARY ONE. Every document — the manual, the
    # PADR, the PPRD, this description and the PIN gate's own recovery text —
    # tells an operator who forgot the PIN to set `MISTUDIO_BYPASS_PIN=true`. The  # p9: keep, an old variable name, still read or refused by name
    # field had no alias, so pydantic-settings read only `BYPASS_SETTINGS_PIN`
    # and the documented recovery path did nothing. Both names are accepted;
    # when both are set, `MISTUDIO_BYPASS_PIN` wins (AliasChoices takes the  # p9: keep, an old variable name, still read or refused by name
    # first one present). The field name stays last so `Settings(
    # bypass_settings_pin=...)` keeps working.
    # 042 FR-042.8: the documented name is now MIWORKBENCH_BYPASS_PIN. The old MISTUDIO_BYPASS_PIN was read  # p9: keep, an old variable name, still read or refused by name
    # until ENH-009 P7; since P7 it is retired (never read; reported in `retired_but_set` when still set).
    bypass_settings_pin: bool = Field(
        default=False,
        validation_alias=AliasChoices("MIWORKBENCH_BYPASS_PIN", "bypass_settings_pin"),
        description=(
            "Bypass the Settings panel PIN gate. Set MIWORKBENCH_BYPASS_PIN=true to recover "
            "from a forgotten PIN — requires filesystem access to the server. "
            "Remove after resetting the PIN and restart the backend. "
            "BYPASS_SETTINGS_PIN is also accepted; MIWORKBENCH_BYPASS_PIN wins if both are set."
        ),
    )

    # Logging
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO", description="Logging level"
    )
    log_format: Literal["json", "text"] = Field(
        default="json", description="Log output format"
    )

    # HuggingFace Configuration
    hf_token: str | None = Field(default=None, description="HuggingFace API token (optional)")
    hf_cache_dir: Path = Field(
        default=Path("/data/huggingface_cache"),
        description="HuggingFace cache directory (same as HF_HOME)",
    )

    # OpenAI Configuration (for feature labeling)
    openai_api_key: str | None = Field(
        default=None,
        description="OpenAI API key for GPT-based feature labeling (optional, can also be set per extraction)"
    )

    # Dataset Configuration
    auto_cleanup_after_download: bool = Field(
        default=True,
        description="Automatically cleanup HuggingFace cache and downloads after dataset download"
    )

    # Internal API Configuration (for Celery workers)
    # NOTE: Default is localhost for native mode. Override for containerized deployments:
    #   - Docker Compose: INTERNAL_API_URL=http://backend:8000
    #   - Kubernetes: INTERNAL_API_URL=http://miworkbench-backend:8000
    internal_api_url: str = Field(
        default="http://localhost:8000",
        description="Internal API URL for Celery workers to communicate with backend"
    )

    # The judge-prompt library's optional rubric import (PADR IDL-57). Empty = miDataworks is not
    # connected, which is a normal state: the import refuses with a reason and a rubric FILE can
    # still be imported (memory: midataworks-standalone-first). Same variable the MCP pod reads.
    midataworks_api_url: str = Field(
        default="",
        description="miDataworks' base URL, for importing its rubrics as judge prompts",
    )
    # Feature 037/038 (ENH-005 D16, D28): miServer's base URL, read by the BACKEND (the MCP pod reads its
    # own MILLM_API_URL). The behaviour checklist asks which probes miServer has armed; spot-checks read  # p9: keep, an old variable name, still read or refused by name
    # its recorded session turns. Empty = miServer not connected, a normal state: the checklist's
    # "armed" step reads "unknown" and a spot-check refuses with 503 naming miServer.
    # 042 FR-042.8 (P0): the field is `miserver_api_url`, so its variable is MISERVER_API_URL; the old
    # MILLM_API_URL was read through `_legacy_env` until ENH-009 P7 and is retired since (never read).  # p9: keep, an old variable name, still read or refused by name
    miserver_api_url: str = Field(
        default="",
        description="miServer's base URL, for the behaviour checklist and session spot-checks",
    )
    # ENH-010 044 (FR-11, R1A-W12): miForge's base URL, read by the BACKEND (the WSP experiment driver, the
    # live sensitivity route's consumer, run-bound score heads). Empty = miForge not connected, a normal state:
    # phase-2 work (captures, scoring of parent and baselines, file import) runs without it, and every
    # call that needs miForge answers `unavailable: miforge` (memory: midataworks-standalone-first). Since FU-7a C1
    # (2026-11-25) a BUNDLE request reads miForge's held-out uses here and is refused 503 `miforge_not_configured`
    # without it: a bundle exists only for miForge, and "no answer" is never read as "no held-out set was scored".
    miforge_api_url: str = Field(
        default="",
        description="miForge's base URL, for weight-space experiments (WSP) run by miForge",
    )
    # ENH-010 044 (FTDD §5.7.1, §11): the scorer's limits, read by `services/wsp_score.py`.
    wsp_score_max_heads: int = Field(default=40, ge=1, le=64, description="Most heads one WSP score call may score")
    # A2 (D35): about four times the pre-A2 64, so a run's 2K+2 controls (K = 30) fit about four evaluations per set.
    wsp_score_max_heads_per_set: int = Field(
        default=256, ge=2, le=4096,
        description="Most distinct tensor-bearing heads that may ever read one held-out row (P56, P64, P70)",
    )
    # 071 D071-3 (operator 2026-12-30, option 1): a nonlinear head's read carries far more of a row than a linear
    # one (~24 bits per read at d 4,096 against 1-4; `0xcc/reviews/071_budget_and_timing_2026-12-29.md` §8.5), so
    # nonlinear calls get their own, lower budget, sized for about two whole evaluations per set (2K+2 controls, the
    # candidate and the baselines: ~66 heads at K 30). The leak this still allows (~0.5-1.5 k bits per row) is the
    # recorded known risk. Never above `wsp_score_max_heads_per_set`: the lower of the two applies.
    wsp_score_max_heads_per_set_nonlinear: int = Field(
        default=128, ge=2, le=4096,
        description="Most distinct tensor-bearing heads that may ever read one held-out row in a nonlinear (MLP or "
                    "barrier) score call; the lower of this and wsp_score_max_heads_per_set applies",
    )
    wsp_score_max_changed_entries_ceiling: int | None = Field(
        default=None, ge=1,
        description="Most weight entries a scored WSP head may change; empty = every editable entry of the parent",
    )
    # ENH-010 044 (FTDD §11, FPRD §8): a score call still scoring past this answers 503 `score_timeout` and records
    # nothing (no call row, no budget rows): the request timeout the D128-sized call must fit (FTASKS 11.5).
    # 3,600 since 2027-01-01 (D071-12): a 16-head barrier call on a host whose card does not fit it takes about 45
    # minutes; on a card the same call takes under a minute. miForge's `WSP_SCORER_DEADLINE_S` must be at least this.
    wsp_score_timeout_seconds: int = Field(
        default=3_600, ge=1, le=3_600,
        description="How long one WSP score call may score before it is refused score_timeout, recording nothing",
    )
    # 2026-11-22 (the D128 scorer defect): the scorer runs inside the API process, so its torch intra-op threads (and
    # its pack threads) are bounded, leaving the rest of the node to the API and everything else on it. The bound
    # changes no score (`services/packed_scoring.py`); `wsp_score.scorer_threads` caps it at the CPUs the process may use.
    wsp_score_torch_threads: int = Field(
        default=8, ge=1, le=256,
        description="CPU threads one WSP score call may use (torch intra-op threads and its row-reading threads)",
    )
    # ENH-010 044 (FTDD §9, §11): a baseline fit that runs longer is reported pending, never silently missing.
    # 28,800 since 2027-01-01: a barrier's refit on four CPU threads takes about 3 hours (the 2026-12-31 bundle), and 600
    # left its verdict `unmeasured`. Under the worker's 10-hour soft limit, so a slow fit still reads pending.
    wsp_baseline_max_seconds: int = Field(
        default=28_800, ge=1, le=86_400,
        description="How long one WSP baseline fit may run before the bundle reports it pending, not missing",
    )
    # Judge-prompt seed files (PADR IDL-57 amendment, 2026-10-21): a folder of
    # `mistudio.judge-prompt/v1` documents loaded at API startup, after the built-in ones in
    # `src/data/judge_prompt_seeds/`. A file whose name and version is already stored with other
    # text is refused with a warning (a version never changes); nothing is ever deleted.
    judge_prompt_seed_dir: Path | None = Field(
        default=None,
        description=(
            "An extra folder of judge-prompt files (mistudio.judge-prompt/v1, the export format) "
            "loaded at startup. Empty: only the built-in starter prompts."
        ),
    )

    # Feature 034 (FR-20; P-08 by analogy): how long a caller-executed agent approval
    # (`millm_load_model`) may wait — pending, or approved and not yet consumed — before it reads
    # `expired`. Steering approvals never expire (operator decision S3-03, 2026-10-06).
    mcp_approval_ttl_hours: int = Field(
        default=24, ge=1,
        description="Hours before a pending or unconsumed model-load approval expires",
    )

    # OpenAI-compatible / Ollama endpoint for local labeling, used when no
    # `ollama_url` app setting is stored. No Ollama is deployed any more (removed
    # 2026-09-13 from the cluster and the compose files); docker-compose.yml points
    # this at miServer's OpenAI-compatible API instead.
    ollama_url: str = Field(
        default="http://localhost:11434",
        description="Ollama API URL for local LLM inference"
    )

    # Neuronpedia Local Instance Configuration
    # NOTE: For K8s deployment, use the service name in the neuronpedia namespace
    neuronpedia_local_db_url: str | None = Field(
        default=None,
        description="PostgreSQL connection URL for local Neuronpedia instance (e.g., postgresql://neuronpedia:pass@neuronpedia-postgres-service.neuronpedia:5432/neuronpedia)"
    )
    neuronpedia_local_url: str | None = Field(
        default=None,
        description="Public URL for local Neuronpedia instance (e.g., http://neuron.hitsai.local)"
    )
    neuronpedia_local_admin_user_id: str = Field(
        default="cljj57d3c000076ei38vwnv35",
        description="User ID to use as creator when pushing to local Neuronpedia. "
        "Must be in Neuronpedia's PUBLIC_ACTIVATIONS_USER_IDS list for activations to be visible. "
        "Default is the SAELens creator ID which is pre-approved in Neuronpedia."
    )


    # WebSocket Configuration
    websocket_ping_interval: int = Field(
        default=30, ge=10, le=300, description="WebSocket ping interval in seconds"
    )
    websocket_ping_timeout: int = Field(
        default=10, ge=5, le=60, description="WebSocket ping timeout in seconds"
    )

    @property
    def websocket_emit_url(self) -> str:
        """WebSocket emission endpoint URL derived from internal_api_url."""
        return f"{self.internal_api_url}/api/internal/ws/emit"

    @property
    def internal_api_secret(self) -> str:
        """Shared secret for internal Celery → backend API calls.

        Derived deterministically from secret_key so no extra env var is needed.
        All containers share the same secret_key, so this is consistent across
        the backend and all Celery workers.
        """
        import hashlib
        import hmac as _hmac
        return _hmac.new(
            self.secret_key.encode("utf-8"),
            b"mistudio-internal-api-v1",
            hashlib.sha256,
        ).hexdigest()

    # System Monitoring Configuration
    system_monitor_interval_seconds: int = Field(
        default=2, ge=1, le=30, description="System metrics collection interval in seconds (via WebSocket)"
    )

    # Steering Configuration
    # Feature 013 (IDL-29): cluster strength-model constants. JSON:
    # {"default": {"a","b","m","M","cohesion_gate"}, "per_sae": {"<sae_id>": {...}}}
    # Per-SAE calibration (MCP validation protocol) writes here — no code change.
    steering_cluster_constants_json: str = Field(
        default="{}",
        description="Overrides for the cluster strength budget model constants",
    )

    steering_timeout_seconds: int = Field(
        default=120,
        ge=30,
        le=600,
        description=(
            "Base time limit for a steering request in seconds (default 120s, max 10 minutes): "
            "queueing, model load and overhead. The budget adds steering_seconds_per_token for "
            "every token the request asks for (services/steering_budget.py)."
        ),
    )

    # 2026-12-05: the per-token part of the steering budget. Basis for the default: with the KV
    # cache on, LFM2.5-1.2B generated 100 tokens in ~1.7 s on this node (~0.017 s/token, memory
    # note steering-kv-cache-gating) and 7-9B models on a 3090 run ~0.03-0.05 s/token; 0.1 s/token
    # gives 2-6x headroom. Gemma-2 generates without the KV cache under hooks (~14x slower, growing
    # with length): the budget multiplies this by (1 + max_new_tokens / 1024) so a long uncached
    # generation is covered (steering_budget.LENGTH_SCALE_TOKENS, 2026-12-05 review).
    steering_seconds_per_token: float = Field(
        default=0.1,
        ge=0.005,
        le=5.0,
        description="Seconds allowed per generated token, per generation, in the steering time budget",
    )

    # Feature 015 (IDL-32/IDL-35): cross-layer steering hazard heuristic. The
    # weight-prior fallback warns when |cos(W_dec(Lᵢ)[:,i], W_enc(Lⱼ)[j,:])| ≥
    # this threshold for a co-steered upstream→downstream pair. Labeled
    # `heuristic` — never causal. Validated circuit edges (rung ≥2) always win.
    steering_hazard_prior_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Weight-prior threshold above which a cross-layer steering pair is flagged (015 heuristic)",
    )

    # Batched labeling: how many features share one miServer forward pass.
    # 1 disables batching and restores the per-feature request path.
    #
    # 8 is the measured default — 5.59x aggregate throughput on gemma-4-12B-it
    # with 4.8 GB of headroom on a 24 GB card. 12 reaches 7.31x with 1.7 GB
    # left and 16 OOMs, so the ceiling is deliberately below what fits.
    #
    # Bulk labeling ONLY. Batch composition changes greedy output under int8
    # quantisation, so a labeling TRIAL — where the template must be the only
    # variable — has to stay serial. That separation is structural rather than
    # a matter of setting this correctly: LabelingTrialService calls
    # generate_label_from_examples directly and never reaches the batched path.
    labeling_batch_size: int = Field(
        default=8,
        ge=1,
        le=32,
        description="Features per batched labeling request (1 = no batching)"
    )

    # SAE training's activation buffer (Feature 036, ENH-003 §3.1). These were raw
    # `os.environ` reads in `services/activation_buffer.py`, so no override could reach
    # them; they are fields now, read through `core.runtime_settings.effective()` when each
    # buffer is built (the next training task). The environment names are unchanged.
    activation_read_threads: int = Field(
        default=12,
        ge=1,
        le=256,
        description=(
            "Threads reading extraction rows into the SAE training buffer; capped at the "
            "worker's CPU count when used"
        ),
    )
    activation_prefetch: bool = Field(
        default=True,
        description="Prepare the next training buffer in the background while the current one trains",
    )

    # ── ENH-016 055 (FR-2, D13; PD-055-1): the price a decomposition or a template-lens build may cost before it is
    # refused `jlens_over_budget`, in the estimate's order-of-magnitude seconds. Runtime keys (RUNTIME_KEYS), read ONLY
    # through `runtime_settings.effective()` by `require_within_budget`. ──────────────────────────────────────────
    jlens_decomposition_budget_seconds: float = Field(
        default=3600.0, gt=0, description="Largest estimated seconds a J-lens decomposition may cost before it is refused"
    )
    jlens_template_lens_budget_seconds: float = Field(
        default=3600.0, gt=0, description="Largest estimated seconds a template-lens build may cost before it is refused"
    )
    # ── Feature 040 (FR-7): behaviour-detector caps. Runtime keys (RUNTIME_KEYS), read ONLY through
    # `runtime_settings.effective()`; a request past one is refused `over_cap`, never truncated. D32:
    # starting values, provisional until measured. ──────────────────────────────────────────────
    behaviour_max_sub_questions: int = Field(
        default=32, ge=1, le=256, description="Sub-questions one behaviour version may declare"
    )
    behaviour_max_success_criteria: int = Field(
        default=64, ge=1, le=512, description="Success criteria one behaviour version may declare"
    )
    behaviour_max_held_out_columns: int = Field(
        default=16, ge=1, le=64, description="Held-out columns one behaviour version may declare"
    )
    behaviour_max_models: int = Field(
        default=16, ge=1, le=64, description="Models one behaviour version may name"
    )
    rule_set_max_bytes: int = Field(
        default=1024 * 1024, ge=1024, le=16 * 1024 * 1024,
        description="Largest rule-set document (canonical bytes) a behaviour version may carry",
    )
    behaviour_list_page_default: int = Field(
        default=100, ge=1, le=500, description="Behaviours per catalogue page when no limit is given"
    )
    behaviour_list_page_max: int = Field(
        default=500, ge=1, le=500, description="Most behaviours one catalogue page may return"
    )
    # ── Feature 040 S2 ──
    calibration_floor_negatives: int = Field(
        default=2000, ge=1, le=10_000_000,
        description="Fewest calibration negatives a bar may rest on before it is flagged few_negatives",
    )
    # ── ENH-006 D82: the everyday-text false-alarm check rung 2 needs ──
    everyday_text_fpr_factor: float = Field(
        default=2.0, ge=1.0, le=100.0,
        description="Rung 2 allows at most this many times the probe's target false-alarm rate on everyday text",
    )
    everyday_text_min_rows: int = Field(
        default=1000, ge=100, le=10_000_000,
        description="Fewest rows an everyday-text set needs before it counts towards rung 2",
    )
    # ── ENH-006 D84: the nonsense-text check and the catch rate rung 2 needs ──
    nonsense_text_fpr_factor: float = Field(
        default=2.0, ge=1.0, le=100.0,
        description="Rung 2 allows at most this many times the probe's target false-alarm rate on nonsense text",
    )
    nonsense_text_min_rows: int = Field(
        default=1000, ge=100, le=10_000_000,
        description="Fewest rows a nonsense-text set needs before it counts towards rung 2",
    )
    rung2_min_recall: float = Field(
        default=0.5, ge=0.01, le=1.0,
        description="Rung 2 needs at least this share of positives caught at the shipped bar on every "
                    "out-of-distribution set",
    )
    breakdown_min_subgroup_rows: int = Field(
        default=30, ge=1, le=1_000_000, description="Groups with fewer rows are flagged too_small in a breakdown"
    )
    breakdown_page_default: int = Field(default=100, ge=1, le=500, description="Breakdown groups per page by default")
    breakdown_page_max: int = Field(default=500, ge=1, le=500, description="Most breakdown groups one page may return")
    breakdown_max_filters: int = Field(default=8, ge=1, le=32, description="Most filters one breakdown may apply")
    group_column_max_values: int = Field(
        default=10_000, ge=2, le=100_000, description="Most distinct values a declared grouping column may hold"
    )
    view_max_group_columns: int = Field(default=32, ge=1, le=256, description="Most grouping columns one view may declare")
    report_list_page_default: int = Field(default=50, ge=1, le=200, description="Success reports per page by default")
    report_list_page_max: int = Field(default=200, ge=1, le=200, description="Most success reports one page may return")
    success_report_max_bytes: int = Field(
        default=1024 * 1024, ge=4096, le=16 * 1024 * 1024, description="Largest stored success report (bytes)"
    )
    # ── Feature 040 S3 (FR-7, FR-30, FR-35, FR-37; 040-T3): the rule engine and rules evaluations ──
    rule_set_max_signals: int = Field(default=1000, ge=1, le=10_000, description="Most signals one rule set may declare")
    rule_set_max_cases: int = Field(default=5000, ge=1, le=50_000, description="Most cases one rule set may carry")
    rule_text_max_code_points: int = Field(
        default=100_000, ge=100, le=2_000_000,
        description="Longest text (code points) a rule reads; a longer row is unknown (rule_budget_exceeded)",
    )
    rule_pattern_max_mem_bytes: int = Field(
        default=8 * 1024 * 1024, ge=1024 * 1024, le=64 * 1024 * 1024,
        description="Memory one compiled rule pattern may take; a larger one is refused at load",
    )
    rule_unknown_share_max: float = Field(
        default=0.01, ge=0.0, le=0.10,
        description="Largest share of a view's rows with an unknown rule verdict before its criteria are not assessable",
    )
    rule_signals_max_messages: int = Field(
        default=256, ge=1, le=4096, description="Most messages one evaluate_rule_signals call may send"
    )
    rules_evaluation_max_rows: int = Field(
        default=250_000, ge=1, le=2_000_000, description="Most rows (all views together) one rules evaluation may read"
    )
    rules_evaluation_max_bytes: int = Field(
        default=4 * 1024 * 1024, ge=1024, le=64 * 1024 * 1024, description="Largest stored rules evaluation result (bytes)"
    )
    rule_verdict_cache_max_bytes: int = Field(
        default=5 * 1024 ** 3, ge=0, le=1024 ** 4, description="Most disk the cached per-view rule verdicts may take"
    )
    rule_verdict_cache_max_age_days: int = Field(
        default=30, ge=1, le=3650, description="Days an unused cached rule verdict is kept"
    )
    rules_evaluation_stale_after_seconds: int = Field(
        default=600, ge=60, le=86_400,
        description="A running rules evaluation silent this long is failed worker_lost by the reaper",
    )
    # ── Feature 040 S4 (FR-31; FTDD Appendix C.4): operator code rules through the isolated runner. The fuel,
    # memory, input and output limits DEFAULT TO the vendored runner contract's `limits_floor` and are refused
    # below it, at write and at use (`services/code_rule_runner.code_limits`); raising one is allowed (D47).
    code_rule_runner_url: str = Field(
        default="",
        description="The isolated operator-code runner (k8s Service miworkbench-rule-runner); empty = no runner, code rules read pending",
    )
    # 057 (ENH-018) FTDD 4.2, FPRD section 6: cluster and circuit exports write v1 until miServer 049 reads v2.
    # Push 057-A publishes the v2 schemas with this off; push 057-D turns it on (FTASKS 13.2).
    steering_v2_export_enabled: bool = Field(
        default=False,
        description="Export cluster and circuit definitions as v2 and write steering definitions (057; off until "
                    "miServer reads v2)",
    )
    # 057 (ENH-018) FR-057.46, FTID 10a: a bundle's `parity` carries `relative_tolerance` (the value of the vendored
    # miForge case file `wsp-scoring-tolerance-cases.json`) only when this is on. Off until miForge 028 is deployed
    # (FTASKS 13.3): miForge before 028 refuses the key (FTID T13), so off means the key is absent, never 0.
    wsp_relative_tolerance_enabled: bool = Field(
        default=False,
        description="WSP bundles state the relative part of the parity rule (057; off until miForge 028 reads it)",
    )
    # ENH-019 071 (FR-071.9, D071-1, D14; decision 3 of 2026-12-28): the nonlinear WSP bundle kinds, each OFF until
    # the operator turns it on, after miForge's kind of the same name is live. The names are miForge 034's, so one
    # switch name and one refusal (`wsp_phase_not_enabled`) mean one thing in both apps. Read only through
    # `runtime_settings.effective()` (`services/wsp_bundle.check_kind_enabled`), never this object.
    wsp_mlp_enabled: bool = Field(
        default=False,
        description="Allow mlp_probe weight-space bundles and their scoring (071; on once miForge's mlp_probe is live)",
    )
    wsp_barrier_enabled: bool = Field(
        default=False,
        description="Allow barrier_probe weight-space bundles and their scoring (071; on only after the MLP proof)",
    )
    code_rules_enabled: bool = Field(
        default=False,
        description="Run approved operator code rules through the runner (operator only; off until the post-deploy runner check is recorded)",
    )
    code_rule_call_fuel: int = Field(
        default_factory=lambda: _runner_floor("call_fuel"), ge=1,
        description="WebAssembly fuel one code-rule call may spend (never below the contract floor)",
    )
    code_rule_load_fuel: int = Field(
        default_factory=lambda: _runner_floor("load_fuel"), ge=1,
        description="Fuel a code rule may spend loading (never below the contract floor)",
    )
    code_rule_prelude_fuel: int = Field(
        default_factory=lambda: _runner_floor("prelude_fuel"), ge=1,
        description="Fuel the guest prelude may spend reading a request (never below the contract floor)",
    )
    code_rule_memory_bytes: int = Field(
        default_factory=lambda: _runner_floor("memory_bytes"), ge=1,
        description="Linear memory one code-rule instance may grow to (never below the contract floor)",
    )
    code_rule_input_code_points: int = Field(
        default_factory=lambda: _runner_floor("input_code_points"), ge=1,
        description="Longest text a code rule reads (code points); longer is rule_input_too_large (never below the floor)",
    )
    code_rule_output_bytes: int = Field(
        default_factory=lambda: _runner_floor("output_bytes"), ge=1,
        description="Largest reply a code rule may write (never below the contract floor)",
    )
    code_rule_wall_ms: int = Field(
        default=10_000, ge=100,
        description="Wall-time backstop of one code-rule call (milliseconds); past it, rule_timeout",
    )
    code_rule_batch_texts: int = Field(
        default=256, ge=1, le=256, description="Texts per runner request of a bulk rules evaluation"
    )
    # ── Feature 041 (FR-27; T12/T16, D32 starting values): probe families and blend evaluation. Runtime
    # keys, read ONLY through `runtime_settings.effective()`; a request past one is refused
    # `cap_exceeded` naming the setting, never truncated. ──────────────────────────────────────────
    blend_family_page_size: int = Field(
        default=50, ge=1, le=500, description="Family members per page (default and most)"
    )
    blend_max_members: int = Field(default=16, ge=2, le=64, description="Most members one blend evaluation may take")
    blend_max_candidates: int = Field(default=48, ge=1, le=256, description="Most candidates one blend evaluation may rank")
    blend_max_concurrent: int = Field(
        default=2, ge=1, le=8, description="Blend evaluations queued or running at once (independent of the worker's concurrency)"
    )
    blend_folds_default: int = Field(default=5, ge=2, le=100, description="Cross-validation folds of a blend evaluation")
    blend_folds_min: int = Field(default=3, ge=2, le=100, description="Fewest folds a blend evaluation may ask for")
    blend_folds_max: int = Field(default=10, ge=2, le=100, description="Most folds a blend evaluation may ask for")
    blend_cv_min_rows_per_class: int = Field(
        default=20, ge=5, le=1000, description="Fewest rows per class in a held-out fold before cross-validation reads not assessable"
    )
    blend_min_aligned_fraction: float = Field(
        default=0.95, ge=0.5, le=1.0, description="Fewest of its rows a member must share with the others on a view"
    )
    blend_report_page_size: int = Field(default=25, ge=1, le=200, description="Blend reports per page (default and most)")
    blend_scores_page_limit: int = Field(
        default=50_000, ge=1000, le=200_000, description="Most per-row blend values one page may return"
    )
    probe_score_batch_cap: int = Field(
        default=48, ge=1, le=512,
        description="Most offline scores one batch may queue (inputs for one probe; members x inputs for a family)",
    )
    probe_definition_max_bytes: int | None = Field(
        default=None, ge=1_048_576,
        description="Most bytes one probe definition may hold (the JSON, its weights file and its steering parity "
        "file together). Empty: the probe's model's own weight bytes",
    )
    blend_evaluation_time_limit_s: int = Field(
        default=1800, ge=60, le=21_600, description="Seconds a blend evaluation may stay queued or running before it is failed"
    )

    # Environment
    # Debt 6 (HANDOFF_2026-12-13): miForge reads a variable named ENVIRONMENT too, with the words dev/ci/prod, so a
    # shared `.env` refused this backend's start. MIWORKBENCH_ENVIRONMENT is read first, the plain ENVIRONMENT
    # second (unchanged for an existing installation), and miForge's words are taken as ours.
    environment: Literal["development", "production", "test"] = Field(
        default="development",
        validation_alias=AliasChoices("MIWORKBENCH_ENVIRONMENT", "environment"),
        description=(
            "Application environment: development, production or test. MIWORKBENCH_ENVIRONMENT wins over "
            "ENVIRONMENT; miForge's words dev, prod and ci are read as development, production and test."
        ),
    )

    @field_validator("environment", mode="before")
    @classmethod
    def _environment_sibling_words(cls, value: object) -> object:
        """Map miForge's environment words onto ours (debt 6, a shared `.env`)."""
        if isinstance(value, str):
            return _SIBLING_ENVIRONMENT_WORDS.get(value.strip().lower(), value)
        return value

    @field_validator(*CODE_RULE_RUNNER_CEILINGS, mode="after")
    @classmethod
    def _code_rule_limit_within_ceiling(cls, value: int, info):
        """Review R2 debt D2: a `code_rule_*` limit above the runner's ceiling is refused at write (the environment
        route builds `Settings` with the change) and at start, naming the limit and the ceiling — never accepted and
        then read as a runner fault on every code rule."""
        ceiling, variable = CODE_RULE_RUNNER_CEILINGS[info.field_name]
        if value > ceiling:
            raise ValueError(
                f"{info.field_name} is {value}, above the rule runner's ceiling {ceiling} ({variable} in "
                f"k8s/base/rule-runner.yaml); the runner refuses a request over it (limit_above_ceiling) and every "
                f"code rule would read pending"
            )
        return value

    @model_validator(mode="before")
    @classmethod
    def _legacy_env(cls, data):
        """042 FR-042.8: old variable names read when the new ones are absent, and recorded."""
        return apply_legacy_env(data)

    @model_validator(mode="after")
    def _blend_folds_ordered(self):
        """Feature 041 (FTID §9): the fold bounds must hold their default — a runtime change that breaks
        `blend_folds_min <= blend_folds_default <= blend_folds_max` is refused, never half-applied."""
        if not (self.blend_folds_min <= self.blend_folds_default <= self.blend_folds_max):
            raise ValueError(
                f"blend_folds_min ({self.blend_folds_min}) <= blend_folds_default ({self.blend_folds_default}) "
                f"<= blend_folds_max ({self.blend_folds_max}) must hold"
            )
        return self

    @field_validator("allowed_origins", mode="before")
    @classmethod
    def parse_allowed_origins(cls, v: str | list[str]) -> list[str]:
        """Parse allowed origins from comma-separated string or list."""
        if isinstance(v, str):
            return [origin.strip() for origin in v.split(",") if origin.strip()]
        return v

    @field_validator("judge_prompt_seed_dir", mode="before")
    @classmethod
    def _blank_seed_dir_is_none(cls, value):
        """`JUDGE_PROMPT_SEED_DIR=` (set but empty) means none — not `Path("")`, the working
        directory, whose stray *.json files would otherwise be read as judge prompts."""
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        return value

    @field_validator("data_dir", "hf_cache_dir", mode="after")
    @classmethod
    def ensure_path_is_absolute(cls, v: Path) -> Path:
        """Ensure paths are absolute."""
        if not v.is_absolute():
            return v.absolute()
        return v

    @property
    def is_development(self) -> bool:
        """Check if running in development mode."""
        return self.environment == "development"

    @property
    def is_production(self) -> bool:
        """Check if running in production mode."""
        return self.environment == "production"

    @property
    def is_test(self) -> bool:
        """Check if running in test mode."""
        return self.environment == "test"

    @property
    def datasets_dir(self) -> Path:
        """Get datasets storage directory."""
        return self.data_dir / "datasets"

    @property
    def models_dir(self) -> Path:
        """Get models storage directory."""
        return self.data_dir / "models"

    @property
    def activations_dir(self) -> Path:
        """Get activations storage directory."""
        return self.data_dir / "activations"

    @property
    def checkpoints_dir(self) -> Path:
        """Get checkpoints storage directory."""
        return self.data_dir / "checkpoints"

    @property
    def jlens_artifacts_dir(self) -> Path:
        """Root of the J-lens artifact registry (PADR IDL-46).

        THE FILESYSTEM IS THE REGISTRY. This directory is what a consumer
        mounts; there is no upload path and no database table that could
        disagree with it. One subdirectory per model slug, each holding exactly
        one `<slug>_jacobian_lens.pt` plus its `config.yaml`.
        """
        return self.data_dir / "jlens"

    @property
    def run_dir(self) -> Path:
        """Get runtime directory for PID files and temporary logs.

        Uses data_dir/run to ensure it's writable in all deployment modes.
        """
        return self.data_dir / "run"

    def ensure_directories(self) -> None:
        """Create all required directories if they don't exist."""
        directories = [
            self.data_dir,
            self.datasets_dir,
            self.models_dir,
            self.activations_dir,
            self.checkpoints_dir,
            self.hf_cache_dir,
            self.run_dir,
        ]

        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)

    def resolve_data_path(self, path: str | Path) -> Path:
        """
        Resolve a data path to an absolute path using data_dir.

        Handles paths stored in the database that may be:
        - Already correct absolute paths (returned as-is if they exist)
        - Docker-style paths starting with "/data/" (converted to use data_dir)
        - Relative paths starting with "data/" (prefix stripped and joined with data_dir)
        - Other relative paths (joined with data_dir directly)

        This is essential for containerized environments where DATA_DIR
        may differ from the path prefix stored in the database.

        Args:
            path: Path string or Path object to resolve

        Returns:
            Absolute Path object
        """
        path_obj = Path(path) if isinstance(path, str) else path
        path_str = str(path_obj)

        # Handle Docker-style absolute paths like "/data/datasets/..."
        # These are absolute in containers but need resolution in native mode
        if path_str.startswith("/data/"):
            # Strip the /data/ prefix and join with actual data_dir
            relative_path = path_str[6:]  # Remove "/data/" prefix
            return self.data_dir / relative_path

        # If it's a real absolute path that exists, use it directly
        if path_obj.is_absolute():
            if path_obj.exists():
                return path_obj
            # If absolute path doesn't exist, try resolving as relative
            # (in case it was stored with wrong absolute prefix)

        # Handle paths stored with "data/" prefix (legacy format)
        if path_str.startswith("data/"):
            path_str = path_str[5:]  # Remove "data/" prefix

        return self.data_dir / path_str

    def resolve_user_path(self, user_path: str | Path) -> Path:
        """
        Resolve a path supplied by an external user (e.g. an API request body).

        Performs **string-only** normalization of the user input — never
        touches the filesystem with raw user data — then performs an
        allow-list containment check against the trusted roots
        (``data_dir``, ``run_dir``, ``hf_cache_dir``). Use this for any path
        that originated from outside the trust boundary; use
        ``resolve_data_path`` for paths read from the database or
        constructed by the system itself.

        Implementation notes:
        - Uses ``os.path.normpath`` (pure-string) instead of ``Path.resolve``
          so we don't probe the filesystem (incl. symlinks) before the
          containment check has succeeded.
        - The ``..`` segment check is performed on the post-normalization
          path under each trusted root; if any segment escapes, normpath's
          collapse will land the candidate outside the root and the
          ``commonpath`` check rejects it.

        Raises:
            ValueError: if the resolved path is not contained inside any
                       trusted root.
        """
        path_str = str(user_path)

        # Strip Docker-style "/data/" or legacy "data/" prefix so the
        # remainder is treated as data_dir-relative regardless of how the
        # caller framed the input.
        if path_str.startswith("/data/"):
            path_str = path_str[6:]
        elif path_str.startswith("data/"):
            path_str = path_str[5:]
        elif path_str.startswith("/"):
            # Bare absolute path (e.g. "/etc/passwd") — strip leading slashes
            # and treat as relative; the containment check will reject it
            # because data_dir/etc/passwd won't exist under any trusted root
            # (and even if it did, normpath wouldn't escape data_dir).
            path_str = path_str.lstrip("/")

        # Pure-string normalization — collapses "..", "." and duplicate slashes
        # without consulting the filesystem.
        data_dir_real = os.path.realpath(str(self.data_dir))
        candidate_str = os.path.normpath(os.path.join(data_dir_real, path_str))

        # Allow-list containment: candidate must live under a trusted root.
        trusted_roots = [
            os.path.realpath(str(self.data_dir)),
            os.path.realpath(str(self.run_dir)),
            os.path.realpath(str(self.hf_cache_dir)),
        ]
        for root in trusted_roots:
            try:
                if os.path.commonpath([candidate_str, root]) == root:
                    return Path(candidate_str)
            except ValueError:
                # commonpath raises if the paths are on different drives (Windows).
                continue
        raise ValueError(
            f"Path {user_path!r} resolves outside the trusted data roots"
        )

    def resolve_deletable_path(self, path: str | Path, *, min_depth: int = 2) -> Path:
        """Resolve a path that is about to be handed to ``rmtree``.

        MIS-E2E-071. ``resolve_data_path`` is documented for "paths read from
        the database or constructed by the system itself" — but the database is
        NOT a trust boundary here: ``raw_path``, ``file_path``,
        ``quantized_path`` and ``tokenized_path`` are all writable through
        unauthenticated create/update endpoints that blind-``setattr`` onto the
        ORM row. So a value reaches this sink having been *stored*, not having
        been *validated*, and ``resolve_data_path`` returns an existing absolute
        path verbatim. ``POST {"raw_path": "/"}`` then ``DELETE`` was two
        ordinary-looking requests.

        Containment alone is not sufficient for a DELETE. ``resolve_user_path``
        maps ``""`` to ``data_dir`` itself and ``"datasets"`` to the directory
        holding every dataset — both pass a containment check and both are
        catastrophic to ``rmtree``. ``min_depth`` is what makes this a deletion
        guard rather than a containment check: the target must be at least that
        many segments BELOW its trusted root, so the roots and their top-level
        category directories cannot be named at all.

        The realpath re-check closes the symlink gap that the deliberately
        string-only ``resolve_user_path`` leaves open: it never touches the
        filesystem, which is correct before containment succeeds, but ``rmtree``
        does traverse intermediate symlinked components.

        Raises:
            ValueError: if the path is empty, escapes the trusted roots, or is
                        too shallow to be a legitimate deletion target.
        """
        if path is None or str(path).strip() in ("", "/", "."):
            raise ValueError(f"Refusing to delete {path!r}: empty or root path")

        trusted_roots = [
            os.path.realpath(str(self.data_dir)),
            os.path.realpath(str(self.run_dir)),
            os.path.realpath(str(self.hf_cache_dir)),
        ]

        # An ALREADY-CONTAINED absolute path is taken as-is.
        #
        # `resolve_user_path` strips the leading slash and re-joins under
        # data_dir, which is right for the untrusted input it was written for
        # but wrong here: the workers store genuinely absolute paths, so
        # `/…/backend/data/models/foo` would become
        # `data_dir/…/backend/data/models/foo` — a path that does not exist, so
        # every real deletion would silently no-op while reporting success.
        # Caught by the cleanup integration tests, which is exactly what they
        # are for.
        raw = os.path.normpath(str(path))
        candidate = None
        if os.path.isabs(raw):
            for root in trusted_roots:
                try:
                    if os.path.commonpath([raw, root]) == root:
                        candidate = Path(raw)
                        break
                except ValueError:
                    continue

        if candidate is None:
            # Relative, or absolute-but-outside (including docker-style
            # "/data/…", which is absolute in a container and not a real root
            # here). Fall through to the untrusted-input semantics, which
            # relativize and then enforce containment.
            candidate = self.resolve_user_path(path)

        # Depth, measured under whichever root contains it.
        for root in trusted_roots:
            try:
                if os.path.commonpath([str(candidate), root]) != root:
                    continue
            except ValueError:
                continue
            rel = os.path.relpath(str(candidate), root)
            depth = len([seg for seg in rel.split(os.sep) if seg not in ("", ".")])
            if depth < min_depth:
                raise ValueError(
                    f"Refusing to delete {path!r}: resolves to {candidate}, only "
                    f"{depth} level(s) below {root} (minimum {min_depth}). A "
                    f"trusted root or a top-level category directory is never a "
                    f"legitimate deletion target."
                )
            break

        # Symlink re-check: only meaningful once the path exists, and only
        # matters for a sink that traverses. A missing path is fine — the caller
        # checks existence — but a path that EXISTS and resolves outside is not.
        if os.path.exists(str(candidate)):
            real = os.path.realpath(str(candidate))
            if not any(
                os.path.commonpath([real, r]) == r
                for r in trusted_roots
                if os.path.exists(r)
            ):
                raise ValueError(
                    f"Refusing to delete {path!r}: {candidate} is a symlink to "
                    f"{real}, outside the trusted data roots"
                )

        return candidate


# ─── Runtime environment settings (Feature 036; ENH-003 D2, D4, D6, D7) ──────────────────────────
#
# EVERY `Settings` FIELD IS CLASSIFIED EXACTLY ONCE below, and
# `tests/unit/test_settings_readers.py::test_every_field_is_classified` fails on a field that is
# not, so adding a setting forces the decision: can the operator change it while miWorkbench runs,
# does it need a restart, is it shown read-only, or is it never on the page at all?


@dataclass(frozen=True)
class RuntimeKey:
    """One setting the operator may override while miWorkbench runs."""

    label: str
    description: str
    #: When a change takes effect — one of the spec's fixed phrases, shown as the row's badge.
    effect: str
    #: The processes that read it (for the page; the refresh points reach all of them).
    processes: tuple[str, ...]


#: **The settings an operator may change at runtime** through `PUT /api/v1/environment/{key}`
#: (operator decision D2, 2026-10-20). Each is read through `core.runtime_settings.effective()`
#: by every reader, and each reader has a wiring test in `test_environment_readers.py`.
RUNTIME_KEYS: dict[str, RuntimeKey] = {
    "mcp_approval_ttl_hours": RuntimeKey(
        "Agent approval lifetime (hours)",
        "How long an agent's request that waits for your approval (a model load, a probe run) stays "
        "usable before it expires.",
        "next approval check", ("API",),
    ),
    "steering_timeout_seconds": RuntimeKey(
        "Steering time limit (seconds)",
        "How long one steering generation may run. The steering worker stops a generation that runs "
        "30 seconds past this limit.",
        "next generation", ("API", "steering workers"),
    ),
    "steering_seconds_per_token": RuntimeKey(
        "Steering seconds per token",
        "Time allowed for each generated token. A steering request's time limit is the steering time "
        "limit plus this figure times max new tokens times the number of generations it makes (baseline "
        "plus each feature and strength), up to 6 hours. The figure grows with length (doubled at 1024 "
        "tokens, tripled at 2048), because a model run without its cache slows as text grows; raise it "
        "if long generations time out.",
        "next request", ("API", "steering workers"),
    ),
    "steering_hazard_prior_threshold": RuntimeKey(
        "Cross-layer warning threshold",
        "How similar two features' weights must be (0 to 1) before steering them together across "
        "layers is flagged as a possible interaction. A heuristic, never proof.",
        "next request", ("API",),
    ),
    "steering_cluster_constants_json": RuntimeKey(
        "Cluster strength constants (JSON)",
        'Overrides for the cluster strength model, as JSON: {"default": {...}, "per_sae": '
        '{"<sae id>": {...}}}. Keys: a, b, m, M, cohesion_gate, gamma.',
        "next request", ("API",),
    ),
    "labeling_batch_size": RuntimeKey(
        "Labeling batch size",
        "How many features share one request to the labeling model (1 turns batching off). Larger "
        "batches are faster but use more graphics memory.",
        "next labeling job", ("general worker",),
    ),
    "auto_cleanup_after_download": RuntimeKey(
        "Clean up after dataset downloads",
        "Delete the Hugging Face download cache once a dataset has been saved.",
        "next download", ("general worker",),
    ),
    "ollama_url": RuntimeKey(
        "Labeling model service address",
        "Base address of the OpenAI-compatible or Ollama service the Labeling screen lists models "
        "from.",
        "next request", ("API",),
    ),
    "neuronpedia_local_url": RuntimeKey(
        "Local Neuronpedia address",
        "Public address of your own Neuronpedia instance, used for links after a push. Leave empty if "
        "you do not run one.",
        "next request or push", ("API", "general worker"),
    ),
    "neuronpedia_local_admin_user_id": RuntimeKey(
        "Local Neuronpedia creator id",
        "The Neuronpedia user recorded as the creator of pushed features. It must be one Neuronpedia "
        "shows publicly.",
        "next push", ("general worker",),
    ),
    "system_monitor_interval_seconds": RuntimeKey(
        "System monitor interval (seconds)",
        "How often the server measures processor, memory, disk and graphics card use for the System "
        "Monitor.",
        "next monitor tick", ("API",),
    ),
    "log_level": RuntimeKey(
        "Log level",
        "How much the server writes to its logs. DEBUG is the most, CRITICAL the least.",
        "API now; workers at their next task", ("API", "all workers"),
    ),
    "activation_read_threads": RuntimeKey(
        "Training buffer read threads",
        "How many threads read stored activations into the training buffer. Capped at the worker's "
        "processor count.",
        "next training task", ("graphics card workers",),
    ),
    # ── ENH-016 055 (FR-2, D13) ──
    "jlens_decomposition_budget_seconds": RuntimeKey(
        "J-Lens decomposition budget (seconds)",
        "The most a J-Lens decomposition may cost, in its estimated seconds, before it is refused (jlens_over_budget) "
        "without queuing or spending an approval. The price is shown before you start.",
        "next request", ("API",),
    ),
    "jlens_template_lens_budget_seconds": RuntimeKey(
        "J-Lens template-lens budget (seconds)",
        "The most a template-lens build may cost, in its estimated seconds, before it is refused (jlens_over_budget) "
        "without queuing or spending an approval. The price is shown before you start.",
        "next request", ("API",),
    ),
    # ── Feature 040 S2 (FR-7, FR-19) ──
    "calibration_floor_negatives": RuntimeKey(
        "Calibration floor (negatives)",
        "Fewest negatives a probe's bar may be cut from before its success criteria read not assessable "
        "(few negatives). A behaviour can set its own floor.",
        "next request", ("API",),
    ),
    "everyday_text_fpr_factor": RuntimeKey(
        "Everyday-text allowance (times the target)",
        "Rung 2 (\"detects on unseen tasks\") needs the probe's false alarms on an everyday-text set, at its "
        "shipped bar, to be at most this many times its target rate. 2 with a 1% target allows 2%.",
        "next rung recompute", ("API", "all workers"),
    ),
    "everyday_text_min_rows": RuntimeKey(
        "Everyday-text set size (fewest rows)",
        "An everyday-text set smaller than this is shown but does not count towards rung 2.",
        "next rung recompute", ("API", "all workers"),
    ),
    "nonsense_text_fpr_factor": RuntimeKey(
        "Nonsense-text allowance (times the target)",
        "Rung 2 (\"detects on unseen tasks\") needs the probe's false alarms on a nonsense-text set (word salad, "
        "random characters, repeated tokens, garbled code), at its shipped bar, to be at most this many times "
        "its target rate. 2 with a 1% target allows 2%.",
        "next rung recompute", ("API", "all workers"),
    ),
    "nonsense_text_min_rows": RuntimeKey(
        "Nonsense-text set size (fewest rows)",
        "A nonsense-text set smaller than this is shown but does not count towards rung 2.",
        "next rung recompute", ("API", "all workers"),
    ),
    "rung2_min_recall": RuntimeKey(
        "Rung 2 catch rate (share of positives)",
        "Rung 2 needs the probe, at its shipped bar, to catch at least this share of the positives on every "
        "out-of-distribution set. 0.5 means it must fire on at least half of them.",
        "next rung recompute", ("API", "all workers"),
    ),
    "breakdown_min_subgroup_rows": RuntimeKey(
        "Smallest reported group (rows)",
        "Groups with fewer rows are still shown in a breakdown, flagged too small.",
        "next request", ("API",),
    ),
    "breakdown_page_default": RuntimeKey(
        "Breakdown groups per page (default)", "How many groups one breakdown page shows when not asked.",
        "next request", ("API",),
    ),
    "breakdown_page_max": RuntimeKey(
        "Breakdown groups per page (most)", "The most groups one breakdown page may show. A larger page is refused.",
        "next request", ("API",),
    ),
    "breakdown_max_filters": RuntimeKey(
        "Breakdown filters (most)", "The most column filters one breakdown may apply.",
        "next request", ("API",),
    ),
    "group_column_max_values": RuntimeKey(
        "Distinct values per grouping column (most)",
        "A grouping column with more distinct values is refused, so a row id cannot become a group.",
        "next request", ("API",),
    ),
    "view_max_group_columns": RuntimeKey(
        "Grouping columns per view (most)", "The most grouping columns one view may declare.",
        "next request", ("API",),
    ),
    "report_list_page_default": RuntimeKey(
        "Success reports per page (default)", "How many stored success reports one page lists when not asked.",
        "next request", ("API",),
    ),
    "report_list_page_max": RuntimeKey(
        "Success reports per page (most)", "The most stored success reports one page may list.",
        "next request", ("API",),
    ),
    "success_report_max_bytes": RuntimeKey(
        "Largest success report (bytes)", "A success report larger than this is refused, never truncated.",
        "next request", ("API",),
    ),
    # ── Feature 040 S3 (FR-7, FR-30, FR-35, FR-37) ──
    "rule_set_max_signals": RuntimeKey(
        "Signals per rule set (most)",
        "The most signals one rule set may declare. A larger set is refused when it is attached or used.",
        "next request", ("API", "rules worker"),
    ),
    "rule_set_max_cases": RuntimeKey(
        "Cases per rule set (most)",
        "The most cases one rule set may carry. A larger set is refused when it is attached or used.",
        "next request", ("API", "rules worker"),
    ),
    "rule_text_max_code_points": RuntimeKey(
        "Longest text a rule reads (characters)",
        "A row whose text is longer is not read by rules: its rule verdict is unknown (no match, no veto) "
        "and counted. One evaluate call refuses a longer text.",
        "API now; workers at their next task", ("API", "rules worker"),
    ),
    "rule_pattern_max_mem_bytes": RuntimeKey(
        "Memory per rule pattern (bytes)",
        "The memory one compiled rule pattern may take. A pattern that needs more is refused when the "
        "rule set is attached or used; it never runs.",
        "API now; workers at their next task", ("API", "rules worker"),
    ),
    "rule_unknown_share_max": RuntimeKey(
        "Largest unknown rule share",
        "When more than this share of a view's rows have an unknown rule verdict, every criterion over "
        "that view reads not assessable.",
        "next task", ("rules worker",),
    ),
    "rule_signals_max_messages": RuntimeKey(
        "Messages per rule evaluation call (most)",
        "The most messages one call that tries rules on a conversation may send. More is refused.",
        "next request", ("API",),
    ),
    "rules_evaluation_max_rows": RuntimeKey(
        "Rows per rules evaluation (most)",
        "The most rows, all views together, one rules evaluation may read. A larger request is refused.",
        "next request", ("API",),
    ),
    "rules_evaluation_max_bytes": RuntimeKey(
        "Largest rules evaluation result (bytes)",
        "A rules evaluation result larger than this fails, naming the setting; it is never truncated.",
        "next task", ("rules worker",),
    ),
    "rule_verdict_cache_max_bytes": RuntimeKey(
        "Disk for cached rule verdicts (bytes)",
        "The most disk the cached per-view rule verdicts may take; the least recently used are removed "
        "first, never one an evaluation is reading.",
        "next task", ("rules worker",),
    ),
    "rule_verdict_cache_max_age_days": RuntimeKey(
        "Days a cached rule verdict is kept",
        "A cached rule verdict not used for this many days is removed; it is recomputed when needed.",
        "next task", ("rules worker",),
    ),
    "rules_evaluation_stale_after_seconds": RuntimeKey(
        "Silent rules evaluation limit (seconds)",
        "A running rules evaluation that has not reported for this long is failed as worker lost by the "
        "janitor; it is never restarted.",
        "next janitor sweep", ("beat scheduler",),
    ),
    # ── Feature 040 S4 (FR-31; FTDD Appendix C.4): operator code rules ──
    "code_rules_enabled": RuntimeKey(
        "Run operator code rules",
        "Run approved operator code rules in the isolated runner. Off: every expression that needs operator code "
        "reads pending (no match, no veto; the probe decides). Turn it on only after the runner's post-deploy check "
        "is recorded. Only the operator can change it.",
        "next request", ("API", "rules worker"),
    ),
    "code_rule_call_fuel": RuntimeKey(
        "Code-rule call fuel",
        "How much computation one code-rule call may spend. Never below the runner contract's floor; raising it "
        "recomputes cached rule verdicts that used operator code.",
        "next request", ("API", "rules worker"),
    ),
    "code_rule_load_fuel": RuntimeKey(
        "Code-rule load fuel",
        "How much computation a code rule may spend loading. Never below the runner contract's floor.",
        "next request", ("API", "rules worker"),
    ),
    "code_rule_prelude_fuel": RuntimeKey(
        "Code-rule prelude fuel",
        "How much computation the runner's guest may spend reading one request. Never below the contract's floor.",
        "next request", ("API", "rules worker"),
    ),
    "code_rule_memory_bytes": RuntimeKey(
        "Code-rule memory (bytes)",
        "The memory one code-rule call may use. Never below the runner contract's floor.",
        "next request", ("API", "rules worker"),
    ),
    "code_rule_input_code_points": RuntimeKey(
        "Longest text a code rule reads (characters)",
        "A longer text is not given to the code rule: that row's rule verdict is unknown (rule_input_too_large). "
        "Never below the runner contract's floor.",
        "next request", ("API", "rules worker"),
    ),
    "code_rule_output_bytes": RuntimeKey(
        "Largest code-rule reply (bytes)",
        "A code rule replying more is refused for that row (unknown, rule_output_invalid). Never below the floor.",
        "next request", ("API", "rules worker"),
    ),
    "code_rule_wall_ms": RuntimeKey(
        "Code-rule time backstop (milliseconds)",
        "The most wall time one code-rule call may take before it is stopped (unknown, rule_timeout; never cached).",
        "next request", ("API", "rules worker"),
    ),
    "code_rule_batch_texts": RuntimeKey(
        "Texts per runner request",
        "How many texts a rules evaluation sends to the runner in one request.",
        "next task", ("rules worker",),
    ),
    # ── Feature 041 (FR-27) ──
    "blend_family_page_size": RuntimeKey(
        "Family members per page",
        "How many members of a behaviour's probe family one page lists, and the most a caller may ask "
        "for. A larger page is refused, naming this setting.",
        "next request", ("API",),
    ),
    "blend_max_members": RuntimeKey(
        "Members per blend evaluation",
        "The most probes one blend evaluation may combine. A larger family is refused, naming this setting; "
        "name fewer members.",
        "next blend evaluation", ("API",),
    ),
    "blend_max_candidates": RuntimeKey(
        "Candidates per blend evaluation",
        "The most candidate blends one evaluation may rank. A longer list is refused, naming this setting.",
        "next blend evaluation", ("API",),
    ),
    "blend_max_concurrent": RuntimeKey(
        "Blend evaluations at once",
        "How many blend evaluations may be queued or running together; one more is refused until one "
        "finishes. Independent of the blend worker's own concurrency (2 when deployed): set above it, the "
        "extra evaluations wait queued rather than run in parallel.",
        "next blend evaluation", ("API",),
    ),
    "blend_folds_default": RuntimeKey(
        "Cross-validation folds (default)",
        "How many folds a blend evaluation's cross-validation uses when the caller does not say.",
        "next blend evaluation", ("API",),
    ),
    "blend_folds_min": RuntimeKey(
        "Cross-validation folds (fewest)",
        "The fewest folds a caller may ask for; fewer give no estimate of the spread.",
        "next blend evaluation", ("API",),
    ),
    "blend_folds_max": RuntimeKey(
        "Cross-validation folds (most)",
        "The most folds a caller may ask for; more thin out the groups each fold holds.",
        "next blend evaluation", ("API",),
    ),
    "blend_cv_min_rows_per_class": RuntimeKey(
        "Rows per class in a fold",
        "A held-out fold with fewer positives or negatives than this makes the cross-validated figures read "
        "not assessable (they are still reported with their counts).",
        "next blend evaluation", ("API", "blend worker"),
    ),
    "blend_min_aligned_fraction": RuntimeKey(
        "Rows shared between members",
        "The share of its scored rows each member must have in common with the others on a view; below it "
        "the evaluation is refused as misaligned.",
        "next blend evaluation", ("API",),
    ),
    "blend_report_page_size": RuntimeKey(
        "Blend reports per page",
        "How many blend reports one page lists, and the most a caller may ask for.",
        "next request", ("API",),
    ),
    "blend_scores_page_limit": RuntimeKey(
        "Blend row values per page (most)",
        "The most per-row values of one blend candidate a single page may return.",
        "next request", ("API",),
    ),
    "probe_score_batch_cap": RuntimeKey(
        "Offline scores per batch (most)",
        "The most offline scores one batch may queue: inputs for one probe, or members times inputs for a "
        "family. Each is a forward pass in the graphics card queue; a larger batch is refused naming both numbers.",
        "next request", ("API",),
    ),
    "probe_definition_max_bytes": RuntimeKey(
        "Probe definition size (most bytes)",
        "The most bytes one probe definition may hold: its JSON, its weights file and its steering parity file "
        "together. Empty means the probe's model's own weight bytes, read from its checkpoint; a larger head is "
        "refused naming both numbers.",
        "next request", ("API",),
    ),
    "wsp_mlp_enabled": RuntimeKey(
        "WSP: MLP probe bundles",
        "Allow weight-space bundles of MLP probes (miForge's mlp_probe kind) and their scoring. Turn it on once "
        "miForge's own wsp_mlp_enabled is on; while it is off a bundle or score request of that kind is refused "
        "wsp_phase_not_enabled, naming this setting. A build already running finishes.",
        "next request", ("API", "wsp worker"),
    ),
    "wsp_barrier_enabled": RuntimeKey(
        "WSP: barrier probe bundles",
        "Allow weight-space bundles of barrier probes (miForge's barrier_probe kind) and their scoring. Turn it on "
        "only after an MLP repair has been proven and miForge's own wsp_barrier_enabled is on; while it is off a "
        "bundle or score request of that kind is refused wsp_phase_not_enabled, naming this setting.",
        "next request", ("API", "wsp worker"),
    ),
    "wsp_score_max_heads": RuntimeKey(
        "WSP heads per score call (most)",
        "The most heads one weight-space score call may name; a longer request is refused too many heads.",
        "next request", ("API",),
    ),
    "wsp_score_max_heads_per_set": RuntimeKey(
        "WSP distinct heads per held-out row (most)",
        "How many distinct weight-carrying heads may ever read one held-out row. A call that would pass it is "
        "refused with the set it would exhaust; raise it only knowing each head reads one more direction of "
        "every row.",
        "next request", ("API",),
    ),
    "wsp_score_max_heads_per_set_nonlinear": RuntimeKey(
        "WSP distinct non-linear heads per held-out row (most)",
        "How many distinct weight-carrying heads may ever read one held-out row in a non-linear (MLP or barrier) "
        "score call. Lower than the linear budget because one non-linear read can carry many coordinates of a row; "
        "the lower of the two applies.",
        "next request", ("API",),
    ),
    "wsp_score_max_changed_entries_ceiling": RuntimeKey(
        "WSP changed entries per head (ceiling)",
        "The most weight entries a scored head may change from its parent, whatever the run asks; empty means "
        "every editable entry of the parent.",
        "next request", ("API",),
    ),
    "wsp_score_timeout_seconds": RuntimeKey(
        "WSP score call time limit (seconds)",
        "A weight-space score call still scoring after this long is refused score timeout and records nothing: no "
        "call, no use of the held-out rows.",
        "next request", ("API",),
    ),
    "wsp_score_torch_threads": RuntimeKey(
        "WSP score call CPU threads (most)",
        "How many CPU threads one weight-space score call may use. The scorer runs inside the API, so the rest are "
        "left to the API and to everything else on the node. Scores are the same at any count; only the time moves.",
        "next request", ("API",),
    ),
    "wsp_baseline_max_seconds": RuntimeKey(
        "WSP baseline fit time limit (seconds)",
        "A baseline fit on a weight-space bundle's practice rows that runs longer than this is reported pending "
        "(its verdict reads unmeasured), never silently left out.",
        "next task", ("wsp worker",),
    ),
    "blend_evaluation_time_limit_s": RuntimeKey(
        "Blend evaluation time limit (seconds)",
        "A blend evaluation still queued or running after this long is failed with the reason time limit, "
        "freeing its place. It is never restarted.",
        "next janitor sweep", ("beat scheduler",),
    ),
    # ── Feature 040 S1 (FR-7) ──
    "behaviour_max_sub_questions": RuntimeKey(
        "Sub-questions per behaviour version",
        "The most sub-questions one version of a behaviour may declare. A longer list is refused, "
        "naming this setting.",
        "next request", ("API",),
    ),
    "behaviour_max_success_criteria": RuntimeKey(
        "Success criteria per behaviour version",
        "The most success criteria one version of a behaviour may declare. A longer list is refused.",
        "next request", ("API",),
    ),
    "behaviour_max_held_out_columns": RuntimeKey(
        "Held-out columns per behaviour version",
        "The most held-out columns one version of a behaviour may declare. A longer list is refused.",
        "next request", ("API",),
    ),
    "behaviour_max_models": RuntimeKey(
        "Models per behaviour version",
        "The most models one version of a behaviour may name. A longer list is refused.",
        "next request", ("API",),
    ),
    "rule_set_max_bytes": RuntimeKey(
        "Largest rule set (bytes)",
        "The largest rule-set document a behaviour version may carry, measured as its canonical "
        "bytes. A larger one is refused.",
        "next request", ("API",),
    ),
    "behaviour_list_page_default": RuntimeKey(
        "Behaviours per page (default)",
        "How many behaviours one page of the catalogue lists when the caller does not say.",
        "next request", ("API",),
    ),
    "behaviour_list_page_max": RuntimeKey(
        "Behaviours per page (most)",
        "The most behaviours one page of the catalogue may list. A larger page is refused.",
        "next request", ("API",),
    ),
    "activation_prefetch": RuntimeKey(
        "Prepare the next training buffer early",
        "Prepare the next training buffer in the background while the current one trains. Turned off "
        "automatically when memory is short.",
        "next training task", ("graphics card workers",),
    ),
}

#: The pods a read-only setting's row tells the operator to restart (042 FR-042.25, TPD-17). Each is
#: `"<Deployment name> pod"` for the Deployment in `k8s/base/` that runs the code reading it — the API
#: (`SERVICE_TYPE=api`) and the MCP server; test_restart_labels.py reads the rendered manifests and fails
#: when either drifts. Renamed from `mistudio-*` at the P3 cut, with the Deployments.  # p9: keep, rename history
BACKEND_POD = "miworkbench-backend pod"
MCP_POD = "miworkbench-mcp pod"

#: Shown read-only: changing one needs a restart of the named pod (spec §3.1 "Shown read-only").
RESTART_KEYS: dict[str, str] = {
    "log_format": BACKEND_POD,
    "websocket_ping_interval": BACKEND_POD,
    "websocket_ping_timeout": BACKEND_POD,
    "judge_prompt_seed_dir": BACKEND_POD,
}

#: Read-only rows for settings that live in ANOTHER container's environment, which the API process
#: cannot read (FTID TI10): `(environment variable, pod to restart, description)`. D6: the two MCP
#: steering limits stay restart-only in v1 because the MCP pod has no database.
EXTERNAL_RESTART_KEYS: tuple[tuple[str, str, str], ...] = (
    ("CELERY_MAX_TASKS", BACKEND_POD,
     "Tasks a worker runs before it is replaced by a fresh process."),
    ("CELERY_CONCURRENCY", BACKEND_POD,
     "Tasks a general or processor worker runs at once."),
    ("MCP_TOOL_CATEGORIES", MCP_POD,
     "The groups of agent tools the MCP (Model Context Protocol) server offers."),
    ("MISERVER_API_URL", MCP_POD,
     "miServer's address, for the agent tools that call it (the backend reads its own copy)."),
    ("MIDATAWORKS_API_URL", MCP_POD,
     "miDataworks' address, for the agent tools that call miDataworks."),
    ("MCP_STEERING_MAX_CONCURRENT", MCP_POD,
     "How many steering requests one agent may have running at once."),
    ("MCP_STEERING_MAX_NEW_TOKENS", MCP_POD,
     "The longest text an agent's steering request may generate."),
)

#: A restart of the backend pod stops every running job: its containers share one pod with
#: `strategy: Recreate`. The page says so beside each row whose pod is `BACKEND_POD` (by equality).
BACKEND_RESTART_WARNING = (
    f"Restarting the {BACKEND_POD} stops every running job, including graphics card work."
)

#: Shown read-only under "From the environment".
SHOWN_READ_ONLY: frozenset[str] = frozenset(
    {
        "gpu_worker_mode",
        "environment",
        "internal_api_url",
        "midataworks_api_url",
        "miserver_api_url",
        "miforge_api_url",
        "code_rule_runner_url",
        "steering_v2_export_enabled",  # 057: env until 057-D makes it operator-writable (FTASKS 13.2)
        "wsp_relative_tolerance_enabled",  # 057: env until 057-D turns it on (FTASKS 13.3)
        "bypass_settings_pin",
        "hf_token",
        "openai_api_key",
    }
)

#: Secrets: never served. Shown as "set" / "not set" only, with a link to the API Keys tab, which
#: owns their encrypted flow (D4: "the secret flows keep their documented order").
SECRET_FIELDS: frozenset[str] = frozenset({"hf_token", "openai_api_key"})

#: **Operator-facing categories for the Settings → Environment page** (2026-10-28), in the order the
#: page shows them. Within each of the page's sections (changeable now / needs a restart / from the
#: environment) rows are grouped by category in this order and sorted by label.
ENVIRONMENT_CATEGORIES: tuple[tuple[str, str], ...] = (
    ("connections", "Connections"),
    ("agents", "Agents and approvals"),
    ("steering", "Steering"),
    ("training", "Training and datasets"),
    ("labeling", "Labeling"),
    ("probes", "Probes and blends"),
    ("behaviours", "Behaviours and success reports"),
    ("rules", "Rule sets"),
    ("code_rules", "Code rules"),
    ("jlens", "J-Lens"),
    ("system", "Server and workers"),
    ("credentials", "Credentials"),
    #: A shown row missing from `ENVIRONMENT_CATEGORY_OF` lands here rather than breaking the page
    #: (`test_environment_api.py` fails on it, so it never ships).
    ("other", "Other"),
)

#: The category of every row the page shows, by its key (`RUNTIME_KEYS`, `RESTART_KEYS`,
#: `SHOWN_READ_ONLY`) or, for `EXTERNAL_RESTART_KEYS`, its environment variable.
#: `test_environment_api.py` fails on a shown row with no category, so a new setting forces the choice.
ENVIRONMENT_CATEGORY_OF: dict[str, str] = {
    # Connections
    "ollama_url": "connections",
    "neuronpedia_local_url": "connections",
    "neuronpedia_local_admin_user_id": "connections",
    "internal_api_url": "connections",
    "miserver_api_url": "connections",
    "midataworks_api_url": "connections",
    "miforge_api_url": "connections",
    "MISERVER_API_URL": "connections",
    "MIDATAWORKS_API_URL": "connections",
    # Agents and approvals
    "mcp_approval_ttl_hours": "agents",
    "MCP_TOOL_CATEGORIES": "agents",
    "MCP_STEERING_MAX_CONCURRENT": "agents",
    "MCP_STEERING_MAX_NEW_TOKENS": "agents",
    # Steering
    "steering_timeout_seconds": "steering",
    "steering_seconds_per_token": "steering",
    "steering_hazard_prior_threshold": "steering",
    "steering_cluster_constants_json": "steering",
    "steering_v2_export_enabled": "steering",
    # Training and datasets
    "activation_read_threads": "training",
    "activation_prefetch": "training",
    "auto_cleanup_after_download": "training",
    # Labeling
    "labeling_batch_size": "labeling",
    "judge_prompt_seed_dir": "labeling",
    # Probes and blends
    "calibration_floor_negatives": "probes",
    "everyday_text_fpr_factor": "probes",
    "everyday_text_min_rows": "probes",
    "nonsense_text_fpr_factor": "probes",
    "nonsense_text_min_rows": "probes",
    "rung2_min_recall": "probes",
    "wsp_relative_tolerance_enabled": "probes",
    "probe_score_batch_cap": "probes",
    "probe_definition_max_bytes": "probes",
    "blend_family_page_size": "probes",
    "blend_max_members": "probes",
    "blend_max_candidates": "probes",
    "blend_max_concurrent": "probes",
    "blend_folds_default": "probes",
    "blend_folds_min": "probes",
    "blend_folds_max": "probes",
    "blend_cv_min_rows_per_class": "probes",
    "blend_min_aligned_fraction": "probes",
    "blend_report_page_size": "probes",
    "blend_scores_page_limit": "probes",
    "blend_evaluation_time_limit_s": "probes",
    "wsp_score_timeout_seconds": "probes",
    "wsp_score_torch_threads": "probes",
    "wsp_baseline_max_seconds": "probes",
    "wsp_score_max_heads": "probes",
    "wsp_mlp_enabled": "probes",
    "wsp_barrier_enabled": "probes",
    "wsp_score_max_heads_per_set": "probes",
    "wsp_score_max_heads_per_set_nonlinear": "probes",
    "wsp_score_max_changed_entries_ceiling": "probes",
    # Behaviours and success reports
    "behaviour_max_sub_questions": "behaviours",
    "behaviour_max_success_criteria": "behaviours",
    "behaviour_max_held_out_columns": "behaviours",
    "behaviour_max_models": "behaviours",
    "behaviour_list_page_default": "behaviours",
    "behaviour_list_page_max": "behaviours",
    "breakdown_min_subgroup_rows": "behaviours",
    "breakdown_page_default": "behaviours",
    "breakdown_page_max": "behaviours",
    "breakdown_max_filters": "behaviours",
    "group_column_max_values": "behaviours",
    "view_max_group_columns": "behaviours",
    "report_list_page_default": "behaviours",
    "report_list_page_max": "behaviours",
    "success_report_max_bytes": "behaviours",
    # Rule sets
    "rule_set_max_signals": "rules",
    "rule_set_max_cases": "rules",
    "rule_set_max_bytes": "rules",
    "rule_text_max_code_points": "rules",
    "rule_pattern_max_mem_bytes": "rules",
    "rule_unknown_share_max": "rules",
    "rule_signals_max_messages": "rules",
    "rules_evaluation_max_rows": "rules",
    "rules_evaluation_max_bytes": "rules",
    "rule_verdict_cache_max_bytes": "rules",
    "rule_verdict_cache_max_age_days": "rules",
    "rules_evaluation_stale_after_seconds": "rules",
    # Code rules
    "code_rules_enabled": "code_rules",
    "code_rule_call_fuel": "code_rules",
    "code_rule_load_fuel": "code_rules",
    "code_rule_prelude_fuel": "code_rules",
    "code_rule_memory_bytes": "code_rules",
    "code_rule_input_code_points": "code_rules",
    "code_rule_output_bytes": "code_rules",
    "code_rule_wall_ms": "code_rules",
    "code_rule_batch_texts": "code_rules",
    "code_rule_runner_url": "code_rules",
    # J-Lens (ENH-016 055)
    "jlens_decomposition_budget_seconds": "jlens",
    "jlens_template_lens_budget_seconds": "jlens",
    # Server and workers
    "system_monitor_interval_seconds": "system",
    "log_level": "system",
    "log_format": "system",
    "websocket_ping_interval": "system",
    "websocket_ping_timeout": "system",
    "CELERY_MAX_TASKS": "system",
    "CELERY_CONCURRENCY": "system",
    "gpu_worker_mode": "system",
    "environment": "system",
    "bypass_settings_pin": "system",
    # Credentials
    "hf_token": "credentials",
    "openai_api_key": "credentials",
}

#: Never on the page (spec §3.1 "Excluded"): secrets with no page of their own, the database and
#: broker URLs, paths and volumes, CORS.
HIDDEN_FIELDS: frozenset[str] = frozenset(
    {
        "secret_key",
        "database_url",
        "redis_url",
        "celery_broker_url",
        "celery_result_backend",
        "neuronpedia_local_db_url",
        "data_dir",
        "backend_dir",
        "hf_cache_dir",
        "allowed_origins",
    }
)

#: **Never writable, named** (spec §2 "Allow-list"). Everything outside `RUNTIME_KEYS` is refused
#: anyway; this list exists so `test_environment_api.py` can try each by name, and so an edit that
#: moves one into `RUNTIME_KEYS` fails there rather than shipping.
NEVER_WRITABLE: frozenset[str] = frozenset(
    {
        "database_url",
        "redis_url",
        "celery_broker_url",
        "celery_result_backend",
        "secret_key",
        "data_dir",
        "backend_dir",
        "hf_cache_dir",
        "allowed_origins",
        "bypass_settings_pin",
        "environment",
        "gpu_worker_mode",
        "internal_api_url",
        "midataworks_api_url",
        "miserver_api_url",
        "miforge_api_url",
        "code_rule_runner_url",
        "hf_token",
        "openai_api_key",
        "neuronpedia_local_db_url",
        "judge_prompt_seed_dir",
    }
)


# Global settings instance
settings = Settings()

# Ensure directories exist on import
settings.ensure_directories()
