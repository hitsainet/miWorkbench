"""
miWorkbench presets (category: presets; ENH-014 PW3b, FR-3b.1 to FR-3b.5) — the saved settings the UI's panels
start a job from: extraction templates (which layers and hooks to capture), prompt templates (steering prompt sets),
training templates (SAE hyperparameters) and labeling prompt templates (what the judge is asked).

One family tool per preset kind (D17 item 1; PW3 Q-B1 (a), Q-B2 (a)), with a required `action`. Each action takes
only its own arguments: one it does not use, or one it needs and was not given, is refused before anything is sent.
`delete` removes a preset for good and needs `acknowledge_permanent=true` (D14 class 3: a preset is recreatable
from its export). `list_presets` is the read the families need to find a template's id (Q-B4 (a)); labeling prompt
templates are listed by `list_labeling_templates` (category `labeling`).

An `export` answers the portable document; `import` takes that document back. The two round-trip.
"""

from typing import Annotated, Any, Literal, Optional

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from .. import family
from ..tool_classes import action_specs
from ..client import MiWorkbenchClient
from ..config import MCPSettings

_ID = Annotated[Optional[str], Field(description="The template's id, from list_presets (or list_labeling_templates)")]
_TEMPLATE = Annotated[Optional[dict], Field(description=(
    "The preset's fields, as list_presets shows them (create: every required field; update: the whole preset, "
    "whose fields replace the stored ones). The route validates them and answers its own 422 for a bad field"))]
_IDS = Annotated[Optional[list[str]], Field(description="export: the template ids to export; omit for every template")]
_DOCUMENT = Annotated[Optional[dict], Field(description=(
    "import: the document an export answered (its `version` and `templates`), unchanged"))]
_OVERWRITE = Annotated[Optional[bool], Field(description="import: replace a template with the same name (default false: skip it)")]
_ACK = Annotated[bool, Field(description=(
    "delete: true to delete the preset for good. Export it first if it may be wanted again: there is no undo"))]

#: The template families' argument sets (FR-3.0.1). Paths stay literal at each call site below (route walker).
#: Derived from the rows in `tool_classes.ACTION_CLASSES` (ENH-015 item A: one table).
EXTRACTION_SPECS = action_specs("manage_extraction_template")
PROMPT_SPECS = action_specs("manage_prompt_template")
TRAINING_SPECS = action_specs("manage_training_template")
LABELING_SPECS = action_specs("manage_labeling_prompt_template")


def _import_body(document: dict, overwrite: Optional[bool]) -> dict:
    """The one flat body every import route takes (047b TD-8): the export document with the flag beside its keys."""
    return {**document, "overwrite_duplicates": bool(overwrite)}


def _delete_refusal(tool: str, acknowledged: bool) -> Optional[dict]:
    if acknowledged:
        return None
    return family.not_acknowledged(tool, "delete", "acknowledge_permanent",
                                   "deletes the preset for good (export it first to keep a copy)")


def register(mcp: MCPServer, client: MiWorkbenchClient, settings: MCPSettings) -> None:
    @mcp.tool()
    async def list_presets(
        kind: Annotated[Literal["extraction", "prompt", "training"], Field(description=(
            "extraction (activation-extraction templates), prompt (steering prompt sets) or training (SAE training "
            "hyperparameters). Labeling prompt templates: list_labeling_templates"))],
        search: Annotated[Optional[str], Field(description="Substring of the name or description")] = None,
        limit: Annotated[int, Field(description="Rows to return (max 100)", ge=1, le=100)] = 50,
    ) -> Any:
        """List one kind of preset, newest first, with each template's id and fields — the id that
        manage_extraction_template, manage_prompt_template and manage_training_template take."""
        if kind == "extraction":
            return await client.get("/extraction-templates", search=search, limit=limit)
        if kind == "prompt":
            return await client.get("/prompt-templates", search=search, limit=limit)
        return await client.get("/training-templates", search=search, limit=limit)

    @mcp.tool()
    async def manage_extraction_template(
        action: Annotated[Literal["create", "update", "delete", "favorite", "import", "export"], Field(description=(
            "create, update (the whole preset), delete (needs acknowledge_permanent), favorite (toggles the star), "
            "import (an export document), export (the portable document)"))],
        template_id: _ID = None,
        template: _TEMPLATE = None,
        template_ids: _IDS = None,
        import_document: _DOCUMENT = None,
        overwrite_duplicates: _OVERWRITE = None,
        acknowledge_permanent: _ACK = False,
    ) -> Any:
        """Create, edit, delete, star, import or export an activation-extraction template (which layers and hook types
        an extraction captures, its sample count, batch size and top-k examples). The Extraction Templates panel's
        actions, one route each."""
        refusal = family.check("manage_extraction_template", action, {
            "template_id": template_id, "template": template, "template_ids": template_ids,
            "import_document": import_document, "overwrite_duplicates": overwrite_duplicates,
            "acknowledge_permanent": acknowledge_permanent}, EXTRACTION_SPECS)
        if refusal is not None:
            return refusal
        if action == "create":
            return await client.post("/extraction-templates", json_body=template)
        if action == "update":
            return await client.patch(f"/extraction-templates/{template_id}", json_body=template)
        if action == "delete":
            refusal = _delete_refusal("manage_extraction_template", acknowledge_permanent)
            if refusal is not None:
                return refusal
            return await client.delete(f"/extraction-templates/{template_id}")
        if action == "favorite":
            return await client.post(f"/extraction-templates/{template_id}/favorite")
        if action == "import":
            return await client.post("/extraction-templates/import",
                                     json_body=_import_body(import_document, overwrite_duplicates))
        return await client.post("/extraction-templates/export", json_body=template_ids)

    @mcp.tool()
    async def manage_prompt_template(
        action: Annotated[Literal["create", "update", "delete", "duplicate", "favorite", "import", "export"], Field(
            description="create, update (the whole template), delete (needs acknowledge_permanent), duplicate, "
                        "favorite (toggles the star), import (an export document), export")],
        template_id: _ID = None,
        template: _TEMPLATE = None,
        template_ids: _IDS = None,
        import_document: _DOCUMENT = None,
        overwrite_duplicates: _OVERWRITE = None,
        acknowledge_permanent: _ACK = False,
    ) -> Any:
        """Create, edit, delete, duplicate, star, import or export a prompt template (a named set of prompts the
        steering panel and the extraction forms start from). The Prompt Templates panel's actions."""
        refusal = family.check("manage_prompt_template", action, {
            "template_id": template_id, "template": template, "template_ids": template_ids,
            "import_document": import_document, "overwrite_duplicates": overwrite_duplicates,
            "acknowledge_permanent": acknowledge_permanent}, PROMPT_SPECS)
        if refusal is not None:
            return refusal
        if action == "create":
            return await client.post("/prompt-templates", json_body=template)
        if action == "update":
            return await client.patch(f"/prompt-templates/{template_id}", json_body=template)
        if action == "delete":
            refusal = _delete_refusal("manage_prompt_template", acknowledge_permanent)
            if refusal is not None:
                return refusal
            return await client.delete(f"/prompt-templates/{template_id}")
        if action == "duplicate":
            return await client.post(f"/prompt-templates/{template_id}/duplicate")
        if action == "favorite":
            return await client.post(f"/prompt-templates/{template_id}/favorite")
        if action == "import":
            return await client.post("/prompt-templates/import",
                                     json_body=_import_body(import_document, overwrite_duplicates))
        return await client.post("/prompt-templates/export", json_body=template_ids)

    @mcp.tool()
    async def manage_training_template(
        action: Annotated[Literal["create", "update", "delete", "favorite", "import", "export"], Field(description=(
            "create, update (the whole template), delete (needs acknowledge_permanent), favorite (toggles the "
            "star), import (an export document), export"))],
        template_id: _ID = None,
        template: _TEMPLATE = None,
        template_ids: _IDS = None,
        import_document: _DOCUMENT = None,
        overwrite_duplicates: _OVERWRITE = None,
        acknowledge_permanent: _ACK = False,
    ) -> Any:
        """Create, edit, delete, star, import or export an SAE training template (model, datasets, encoder type and
        hyperparameters a training run starts from). The Training Templates panel's actions. A template starts
        nothing: training itself is its own, approval-gated start."""
        refusal = family.check("manage_training_template", action, {
            "template_id": template_id, "template": template, "template_ids": template_ids,
            "import_document": import_document, "overwrite_duplicates": overwrite_duplicates,
            "acknowledge_permanent": acknowledge_permanent}, TRAINING_SPECS)
        if refusal is not None:
            return refusal
        if action == "create":
            return await client.post("/training-templates", json_body=template)
        if action == "update":
            return await client.patch(f"/training-templates/{template_id}", json_body=template)
        if action == "delete":
            refusal = _delete_refusal("manage_training_template", acknowledge_permanent)
            if refusal is not None:
                return refusal
            return await client.delete(f"/training-templates/{template_id}")
        if action == "favorite":
            return await client.post(f"/training-templates/{template_id}/favorite")
        if action == "import":
            return await client.post("/training-templates/import",
                                     json_body=_import_body(import_document, overwrite_duplicates))
        return await client.post("/training-templates/export", json_body=template_ids)

    @mcp.tool()
    async def manage_labeling_prompt_template(
        action: Annotated[Literal["create", "update", "delete", "clone", "set_default", "import", "export"], Field(
            description="create, update (the whole template), delete (needs acknowledge_permanent), clone "
                        "(optionally new_name), set_default, import (an export document), export")],
        template_id: _ID = None,
        template: _TEMPLATE = None,
        new_name: Annotated[Optional[str], Field(description="clone: the copy's name (default: the original's, marked as a copy)")] = None,
        template_ids: _IDS = None,
        import_document: _DOCUMENT = None,
        overwrite_duplicates: _OVERWRITE = None,
        acknowledge_permanent: _ACK = False,
    ) -> Any:
        """Create, edit, delete, clone, make default, import or export a labeling prompt template — what the judge is
        asked about each feature. **`set_default` decides what every bulk and resume labeling run sends to the judge
        from then on**; read the template (list_labeling_templates) before making it the default. System templates
        are protected: the route refuses their edit and delete, and an import never overwrites one."""
        refusal = family.check("manage_labeling_prompt_template", action, {
            "template_id": template_id, "template": template, "new_name": new_name, "template_ids": template_ids,
            "import_document": import_document, "overwrite_duplicates": overwrite_duplicates,
            "acknowledge_permanent": acknowledge_permanent}, LABELING_SPECS)
        if refusal is not None:
            return refusal
        if action == "create":
            return await client.post("/labeling-prompt-templates", json_body=template)
        if action == "update":
            return await client.patch(f"/labeling-prompt-templates/{template_id}", json_body=template)
        if action == "delete":
            refusal = _delete_refusal("manage_labeling_prompt_template", acknowledge_permanent)
            if refusal is not None:
                return refusal
            return await client.delete(f"/labeling-prompt-templates/{template_id}")
        if action == "clone":
            return await client.post(f"/labeling-prompt-templates/{template_id}/clone", new_name=new_name)
        if action == "set_default":
            return await client.post(f"/labeling-prompt-templates/{template_id}/set-default")
        if action == "import":
            return await client.post("/labeling-prompt-templates/import",
                                     json_body=_import_body(import_document, overwrite_duplicates))
        return await client.post("/labeling-prompt-templates/export", json_body=template_ids)
