"""
API v1 router.

This module aggregates all v1 API endpoints into a single router.
"""

from fastapi import APIRouter

from .endpoints import jlens, datasets, models, workers, extraction_templates, training_templates, prompt_templates, system, trainings, task_queue, features, labeling, labeling_prompt_templates, saes, steering, neuronpedia, settings, version, enhanced_labeling, feature_groups, mcp_approvals, cluster_profiles, circuits, circuit_discovery, circuit_validation, probe_monitors, probe_judge_prompts, environment
from .endpoints import gpu_starts

api_router = APIRouter(prefix="/v1")

# Include all endpoint routers
api_router.include_router(datasets.router)
api_router.include_router(models.router)
api_router.include_router(workers.router)
api_router.include_router(extraction_templates.router)
api_router.include_router(training_templates.router)
api_router.include_router(prompt_templates.router)
api_router.include_router(system.router)
api_router.include_router(trainings.router)
# 057 FR-057.1: λ advice, GET /training/l1-advice (singular prefix, as the FPRD names it).
from .endpoints import training_advice  # noqa: E402
api_router.include_router(training_advice.router)
# 057 FR-057.39: the fix registry, re-run list and stamps chip.
from .endpoints import math_fixes  # noqa: E402
api_router.include_router(math_fixes.router)
api_router.include_router(task_queue.router, prefix="/task-queue", tags=["task-queue"])
api_router.include_router(features.router, tags=["features"])
api_router.include_router(labeling.router, tags=["labeling"])
api_router.include_router(labeling_prompt_templates.router)
api_router.include_router(saes.router)
api_router.include_router(steering.router)
api_router.include_router(neuronpedia.router)
api_router.include_router(settings.router)
api_router.include_router(version.router)
api_router.include_router(enhanced_labeling.router, tags=["enhanced-labeling"])
api_router.include_router(feature_groups.router, tags=["feature-groups"])
api_router.include_router(cluster_profiles.router)
api_router.include_router(circuits.router)
api_router.include_router(circuit_discovery.router)
api_router.include_router(jlens.router)
# 054 (ENH-016): saved watchlists, swap demonstrations, judge-label import; same /jlens prefix.
from .endpoints import jlens_records  # noqa: E402
api_router.include_router(jlens_records.router)
# 056 (ENH-016): J-Lens WSP bundles (build, held-out capture, list); same /jlens prefix.
from .endpoints import jlens_wsp  # noqa: E402
api_router.include_router(jlens_wsp.router)
api_router.include_router(circuit_validation.router)
api_router.include_router(probe_monitors.router)
# The judge-prompt library (PADR IDL-57): its own router under the same prefix.
api_router.include_router(probe_judge_prompts.router)
api_router.include_router(mcp_approvals.router)
api_router.include_router(gpu_starts.router)
# Feature 036: runtime environment settings (D3). Removing this line fails
# test_environment_api.py::test_the_routes_are_served.
api_router.include_router(environment.router)

# MCP gap G9 (2026-10-21): every active job of every kind, and live per-card GPU state.
# Removing this line fails test_operations_api.py::test_the_routes_are_served.
from .endpoints import operations  # noqa: E402

api_router.include_router(operations.router)

# Feature 037: the behaviour catalogue (PADR IDL-58). Removing this line fails
# test_behaviour_catalogue.py::test_behaviour_routes_in_openapi.
from .endpoints import behaviours  # noqa: E402

api_router.include_router(behaviours.router)


# Feature 038: session spot-checks (PADR IDL-59). Removing this line fails
# test_probe_spot_check.py::test_spot_check_routes_in_openapi.
from .endpoints import probe_spot_checks  # noqa: E402

api_router.include_router(probe_spot_checks.router)

# Feature 040 S2: behaviour-detector reports (PADR IDL-61). Removing this line fails
# test_behaviour_detectors_api.py::test_routes_in_openapi.
from .endpoints import behaviour_detectors  # noqa: E402

api_router.include_router(behaviour_detectors.router)

# Feature 040 S3: rule sets and rules ∪ probe evaluations (PADR IDL-61). Removing this line fails
# test_rule_sets_api.py::test_routes_in_openapi.
from .endpoints import rule_sets  # noqa: E402

api_router.include_router(rule_sets.router)

# Feature 040 S4: operator code rules — documents, approval requests, the operator's revoke / re-approve (FTDD
# Appendix C.6). Removing this line fails test_code_rules_api.py::test_routes_in_openapi.
from .endpoints import code_rules  # noqa: E402

api_router.include_router(code_rules.router)

# Feature 041 S2: blend reports (FR-6, FR-16 – FR-19). Removing this line fails
# test_blend_reports_routes.py::test_routes_in_openapi.
from .endpoints import probe_blends  # noqa: E402

api_router.include_router(probe_blends.router)

# ENH-010 044: weight-space programming (captures, bundles, the scorer, imports). Removing this line fails
# test_wsp_bundle_routes.py::test_routes_in_openapi.
from .endpoints import wsp  # noqa: E402

api_router.include_router(wsp.router)

# ENH-010 044 phase 3 (train W-2, 2026-11-28): WSP experiments through miForge (FR-12 – FR-14). Removing this line
# fails test_wsp_experiment_routes.py::test_routes_in_openapi.
from .endpoints import wsp_experiments  # noqa: E402

api_router.include_router(wsp_experiments.router)

# ENH-016 056 FR-3: importing a miForge-repaired J-Lens (`POST /jlens/wsp/candidates/import`). Removing this line fails
# test_jlens_wsp_import_wiring.py::test_route_is_served.
from .endpoints import jlens_wsp_import  # noqa: E402

api_router.include_router(jlens_wsp_import.router)

# ENH-015 FR-14 – FR-17 (FTDD 049 §2.5): Connected clients, operator only. Removing this line fails
# test_mcp_oauth_wiring.py::test_every_oauth_route_is_served and the conformance cases that revoke or issue keys.
from .endpoints import mcp_clients  # noqa: E402

api_router.include_router(mcp_clients.router)
