"""The SAE lifecycle as family tools (category `saes`, new in ENH-014 PW3a; FR-3a.3 to FR-3a.7, decision Q-D1 (a)).

Feature extraction, the SAE catalogue (download, preview, import, upload, delete), SAE training, its checkpoints and
Neuronpedia. Every route here is one the UI already uses; none had a tool before PW3a (sweep rows B 11 to 15, 84, 86 to
93, 131 to 138). Each action's D14 class is in `tool_classes.ACTION_CLASSES`. GPU work, a Hub or Neuronpedia publish and
an unrecoverable delete wait for the operator IN THE ROUTE (Q-C1 (a)): the first call answers `pending_approval` and
nothing runs; the re-call with the same arguments and `approval_request_id` runs it once.

The Hub is read anonymously and published with the operator's stored token: no action takes a token (IDL-64 A17,
A28), and `options` refuses one (`families.SECRET_KEYS`).
"""
from __future__ import annotations

from typing import Annotated, Any, Literal, Optional

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from .. import families
from ..client import BackendError, MiWorkbenchClient
from ..config import MCPSettings

ApprovalId = Annotated[Optional[str], Field(description=families.APPROVAL_ID_DESCRIPTION)]
Options = Annotated[Optional[dict[str, Any]], Field(description=families.OPTIONS_DESCRIPTION)]
Permanent = Annotated[Optional[bool], Field(description="Must be true where the action cannot be undone")]


def register(mcp: MCPServer, client: MiWorkbenchClient, settings: MCPSettings) -> None:
    @mcp.tool()
    async def manage_feature_extraction(
        action: Annotated[Literal["start", "start_batch", "cancel", "preflight"], Field(
            description="start one SAE's feature extraction (GPU: waits for approval), start_batch several SAEs' (GPU: "
                        "waits for approval), cancel a running one, preflight (read a start's preconditions with the "
                        "start's arguments; sae_ids for a batch; files nothing)")],
        sae_id: Annotated[Optional[str], Field(description="start, cancel: the SAE")] = None,
        sae_ids: Annotated[Optional[list[str]], Field(description="start_batch: the SAEs", min_length=1)] = None,
        dataset_id: Annotated[Optional[str], Field(description="start: optional dataset (query); start_batch: required")] = None,
        options: Options = None,
        approval_request_id: ApprovalId = None,
    ) -> Any:
        """Extract an SAE's features (top activating examples, labels' raw material) over a dataset, for one SAE or a
        batch, or cancel a running extraction. Starts wait for the operator (GPU). `options` carries the route's
        configuration fields (evaluation_samples, top_k_examples, the token filters, context_prefix_tokens,
        context_suffix_tokens, dataset_ids, dataset_weights, auto_nlp, gpu; start also layer_index, hook_type,
        batch_size). Poll list_extractions. A start whose preconditions fail (no READY tokenization of the dataset for
        the SAE's model, an SAE or dataset not ready, more memory than any card holds) is refused before an approval is
        filed, with `next` naming the remedy (manage_tokenization create); `preflight` reads the same answer first."""
        given = {"sae_id": sae_id, "sae_ids": sae_ids, "dataset_id": dataset_id, "options": options,
                 "approval_request_id": approval_request_id}
        refused = families.check("manage_feature_extraction", action, given)
        if refused:
            return refused
        h = families.headers(approval_request_id)
        try:
            if action == "start":
                answer = await client.post(f"/saes/{sae_id}/extract-features", json_body=dict(options or {}),
                                           headers=h, dataset_id=dataset_id)
            elif action == "start_batch":
                answer = await client.post("/saes/batch-extract-features",
                                           json_body={"sae_ids": sae_ids, "dataset_id": dataset_id, **(options or {})},
                                           headers=h)
            elif action == "preflight":
                opts = dict(options or {})
                args = {**opts, "dataset_id": dataset_id} if dataset_id else opts
                body = ({"action": "batch_extract_features", "args": {**args, "sae_ids": sae_ids}} if sae_ids
                        else {"action": "extract_features", "args": {**args, "sae_id": sae_id}})
                answer = await client.post("/gpu-starts/preflight", json_body=body)
            else:
                answer = await client.post(f"/saes/{sae_id}/cancel-extraction")
        except BackendError as exc:
            return families.refused_recall("manage_feature_extraction", approval_request_id, exc)
        return families.relayed("manage_feature_extraction", answer)

    @mcp.tool()
    async def manage_sae(
        action: Annotated[Literal["download", "preview", "import_file", "import_training", "rename", "upload", "delete"],
                            Field(
            description="download an SAE from the Hub (anonymous), preview a Hub repo's SAE files, import_file from "
                        "a path under the data roots, import_training (a finished training's SAEs), rename (name, "
                        "or options.use_suggested_name; options.description), upload to the Hub (a publish: waits "
                        "for approval), delete (waits for approval)")],
        sae_id: Annotated[Optional[str], Field(description="rename, upload, delete: the SAE")] = None,
        repo_id: Annotated[Optional[str], Field(description="download, preview, upload: the Hub repo id")] = None,
        filepath: Annotated[Optional[str], Field(
            description="download, upload: the path inside the repo: a file, or an SAE directory (a "
                        "dictionary_learning trainer directory such as resid_post_layer_19/trainer_1; preview lists "
                        "them in sae_files with sae_format, architecture, hook_point and any import_blocker)")] = None,
        file_path: Annotated[Optional[str], Field(description="import_file: a server path inside the trusted data roots")] = None,
        name: Annotated[Optional[str], Field(
            description="import_file, rename: the SAE's display name (import_file without one: the at-a-glance "
                        "name, the SAE's suggested_name)")] = None,
        training_id: Annotated[Optional[str], Field(description="import_training: the training")] = None,
        delete_files: Annotated[Optional[bool], Field(description="delete: also remove its files (route default)")] = None,
        force: Annotated[Optional[bool], Field(description="delete: unbind the cluster profiles bound to it (else 409 PROFILES_BOUND)")] = None,
        options: Options = None,
        approval_request_id: ApprovalId = None,
    ) -> Any:
        """miWorkbench's SAE catalogue. `download` and `preview` read the Hub anonymously (no token); `import_file`
        takes a path the server holds; `import_training` turns a finished training into SAEs; `upload` publishes to the
        Hub with the operator's stored token and waits for approval; `rename` changes an SAE's name or description (every
        SAE answer carries `suggested_name`, the at-a-glance name built from its fields: model · layer site · architecture
        · width · source; options.use_suggested_name applies it); `delete` removes an SAE (trained weights may exist
        nowhere else) and waits for approval. `options`: download (name, description, revision, model_name,
        model_id), import_file (description, format, model_name, layer), rename (description, use_suggested_name), import_training (name, description,
        import_all, layers, hook_types), upload (create_repo, private, commit_message). Published layouts
        (dictionary_learning BatchTopKSAE/JumpReluAutoEncoder trainer directories, Goodfire `*-SAE-l<N>.pth`) are
        converted on import; an unsupported class is refused `sae_format_unsupported`, and an SAE trained on another
        model than `model_id`'s is refused `sae_model_mismatch`."""
        given = {"sae_id": sae_id, "repo_id": repo_id, "filepath": filepath, "file_path": file_path, "name": name,
                 "training_id": training_id, "delete_files": delete_files, "force": force, "options": options,
                 "approval_request_id": approval_request_id}
        refused = families.check("manage_sae", action, given)
        if refused:
            return refused
        h = families.headers(approval_request_id)
        try:
            if action == "download":
                answer = await client.post("/saes/download",
                                           json_body={"repo_id": repo_id, "filepath": filepath, **(options or {})})
            elif action == "preview":
                answer = await client.post("/saes/hf/preview", json_body={"repo_id": repo_id})
            elif action == "import_file":
                answer = await client.post("/saes/import/file",
                                           json_body={"file_path": file_path, "name": name, **(options or {})})
            elif action == "import_training":
                answer = await client.post("/saes/import/training",
                                           json_body={"training_id": training_id, **(options or {})})
            elif action == "rename":
                answer = await client.patch(f"/saes/{sae_id}",
                                            json_body={**({"name": name} if name else {}), **(options or {})})
            elif action == "upload":
                answer = await client.post("/saes/upload", json_body={"sae_id": sae_id, "repo_id": repo_id,
                                                                      "filepath": filepath, **(options or {})},
                                           headers=h)
            else:
                answer = await client.delete(f"/saes/{sae_id}", headers=h, delete_files=delete_files, force=force)
        except BackendError as exc:
            return families.refused_recall("manage_sae", approval_request_id, exc)
        return families.relayed("manage_sae", answer)

    @mcp.tool()
    async def manage_sae_training(
        action: Annotated[Literal["start", "control", "evaluate", "finalize", "delete"], Field(
            description="start a training (GPU: waits for approval), control a running one (resume waits for "
                        "approval), evaluate it (GPU: waits for approval), finalize (export), delete (waits for "
                        "approval)")],
        training_id: Annotated[Optional[str], Field(description="control, evaluate, finalize, delete: the training")] = None,
        model_id: Annotated[Optional[str], Field(description="start: the model")] = None,
        dataset_ids: Annotated[Optional[list[str]], Field(description="start: the datasets", min_length=1)] = None,
        hyperparameters: Annotated[Optional[dict[str, Any]], Field(description="start: the route's TrainingHyperparameters. architecture_type: standard_saelens, "
                                                                       "standard_anthropic, jumprelu, topk, batchtopk, skip or transcoder; "
                                                                       "topk and batchtopk need top_k (the UI default is 64); batchtopk "
                                                                       "also takes threshold_beta (default 0.999) and threshold_start_step "
                                                                       "(default 1000) and exports as jumprelu with one shared threshold")] = None,
        control: Annotated[Optional[Literal["pause", "resume", "stop", "stop_and_finalize"]], Field(
            description="control: what to do; resume restarts GPU work and waits for approval")] = None,
        checkpoint_step: Annotated[Optional[int], Field(description="finalize: the checkpoint to export (default the best)")] = None,
        allow_failed: Annotated[Optional[bool], Field(description="finalize: export a failed training's checkpoint")] = None,
        force: Annotated[Optional[bool], Field(description="finalize: overwrite an existing export (needs acknowledge_permanent)")] = None,
        options: Options = None,
        acknowledge_permanent: Permanent = None,
        approval_request_id: ApprovalId = None,
    ) -> Any:
        """SAE training. `start` (options: extraction_id, extraction_ids, gpu), `evaluate` (options: token_budget, gpu,
        force) and `control` with resume hold a GPU and wait for the operator; pause, stop and stop_and_finalize run
        at once. `finalize` exports a checkpoint in community format; with `force` it overwrites the existing export,
        so it needs `acknowledge_permanent=true`. `delete` removes the training and its trained weights and waits for
        the operator. Poll get_training."""
        given = {"training_id": training_id, "model_id": model_id, "dataset_ids": dataset_ids,
                 "hyperparameters": hyperparameters, "control": control, "checkpoint_step": checkpoint_step,
                 "allow_failed": allow_failed, "force": force, "options": options,
                 "acknowledge_permanent": acknowledge_permanent, "approval_request_id": approval_request_id}
        refused = families.check("manage_sae_training", action, given)
        if refused:
            return refused
        h = families.headers(approval_request_id)
        try:
            if action == "start":
                answer = await client.post("/trainings", json_body={"model_id": model_id, "dataset_ids": dataset_ids,
                                                                    "hyperparameters": hyperparameters,
                                                                    **(options or {})}, headers=h)
            elif action == "control":
                answer = await client.post(f"/trainings/{training_id}/control", json_body={"action": control},
                                           headers=h)
            elif action == "evaluate":
                answer = await client.post(f"/trainings/{training_id}/evaluate", headers=h, **(options or {}))
            elif action == "finalize":
                answer = await client.post(f"/trainings/{training_id}/finalize", checkpoint_step=checkpoint_step,
                                           allow_failed=allow_failed, force=force)
            else:
                answer = await client.delete(f"/trainings/{training_id}", headers=h)
        except BackendError as exc:
            return families.refused_recall("manage_sae_training", approval_request_id, exc)
        return families.relayed("manage_sae_training", answer)

    @mcp.tool()
    async def manage_training_checkpoints(
        action: Annotated[Literal["prune", "prune_all", "delete"], Field(
            description="prune one training's checkpoints, prune_all trainings', delete one checkpoint; each waits "
                        "for approval")],
        training_id: Annotated[Optional[str], Field(description="prune, delete: the training")] = None,
        checkpoint_id: Annotated[Optional[str], Field(description="delete: the checkpoint")] = None,
        allow_best: Annotated[Optional[bool], Field(description="delete: allow deleting the best checkpoint")] = None,
        approval_request_id: ApprovalId = None,
    ) -> Any:
        """Remove trained checkpoints, which exist nowhere else, so every action waits for the operator. The routes'
        own guards stay: never the best checkpoint unless `allow_best`, never the newest `checkpoint_prune_keep_last`,
        and `checkpoint_prune_dry_run` honoured (a dry run deletes nothing)."""
        given = {"training_id": training_id, "checkpoint_id": checkpoint_id, "allow_best": allow_best,
                 "approval_request_id": approval_request_id}
        refused = families.check("manage_training_checkpoints", action, given)
        if refused:
            return refused
        h = families.headers(approval_request_id)
        try:
            if action == "prune":
                answer = await client.post(f"/trainings/{training_id}/checkpoints/prune", headers=h)
            elif action == "prune_all":
                answer = await client.post("/trainings/checkpoints/prune-all", headers=h)
            else:
                answer = await client.delete(f"/trainings/{training_id}/checkpoints/{checkpoint_id}", headers=h,
                                             allow_best=allow_best)
        except BackendError as exc:
            return families.refused_recall("manage_training_checkpoints", approval_request_id, exc)
        return families.relayed("manage_training_checkpoints", answer)

    @mcp.tool()
    async def manage_neuronpedia(
        action: Annotated[Literal["export", "cancel_export", "delete_export", "push_local", "compute_dashboard_data"],
                          Field(description="export an SAE as a Neuronpedia archive (GPU: waits for approval), "
                                            "cancel_export, delete_export (its archive), push_local to the local "
                                            "Neuronpedia (a publish: waits for approval), compute_dashboard_data "
                                            "(GPU: waits for approval)")],
        sae_id: Annotated[Optional[str], Field(description="export, push_local, compute_dashboard_data: the SAE")] = None,
        job_id: Annotated[Optional[str], Field(description="cancel_export, delete_export: the export job")] = None,
        feature_indices: Annotated[Optional[list[int]], Field(description="push_local, compute_dashboard_data: only these features (default all)")] = None,
        options: Options = None,
        acknowledge_permanent: Permanent = None,
        approval_request_id: ApprovalId = None,
    ) -> Any:
        """Neuronpedia: build an export archive, cancel or delete one, push an SAE's features to the local Neuronpedia
        instance, or compute its dashboard data (logit lens, histograms, top tokens). The GPU and publish actions wait
        for the operator. `delete_export` removes the archive (a new export re-makes it): `acknowledge_permanent=true`.
        `options`: export (config, gpu); push_local (include_activations, include_explanations,
        max_activations_per_feature, visibility, compute_dashboard_data, logit_lens_k, gpu); compute_dashboard_data
        (include_logit_lens, include_histograms, include_top_tokens, force_recompute, gpu)."""
        given = {"sae_id": sae_id, "job_id": job_id, "feature_indices": feature_indices, "options": options,
                 "acknowledge_permanent": acknowledge_permanent, "approval_request_id": approval_request_id}
        refused = families.check("manage_neuronpedia", action, given)
        if refused:
            return refused
        h = families.headers(approval_request_id)
        try:
            if action == "export":
                answer = await client.post("/neuronpedia/export", json_body={"sae_id": sae_id, **(options or {})},
                                           headers=h)
            elif action == "cancel_export":
                answer = await client.post(f"/neuronpedia/export/{job_id}/cancel")
            elif action == "delete_export":
                answer = await client.delete(f"/neuronpedia/export/{job_id}")
            elif action == "push_local":
                answer = await client.post("/neuronpedia/push-local", json_body=feature_indices, headers=h,
                                           sae_id=sae_id, **(options or {}))
            else:
                body = {"sae_id": sae_id, **(options or {})}
                if feature_indices is not None:
                    body["feature_indices"] = feature_indices
                answer = await client.post("/neuronpedia/compute-dashboard-data", json_body=body, headers=h)
        except BackendError as exc:
            return families.refused_recall("manage_neuronpedia", approval_request_id, exc)
        return families.relayed("manage_neuronpedia", answer)
