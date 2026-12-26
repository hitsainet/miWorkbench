"""
Datasets and their tokenizations (category: probe_monitors, beside `download_dataset`; ENH-014 PW3b, FR-3b.7 and
FR-3b.8; sweep rows A 47 to A 55).

`manage_dataset` renames a downloaded dataset, sets its tokenization junk-filter defaults, or deletes it.
`manage_tokenization` tokenizes a dataset with a model's tokenizer (CPU work, queued), previews a tokenizer on a
short text, cancels a running tokenization, or deletes one. Both deletes need `acknowledge_permanent=true` (D14
class 3: a dataset is a pinned Hub download that `download_dataset` brings back, and a tokenization is
CPU-recomputable); they remove the files too. A dataset in use by a running job is refused by the route.
"""

from typing import Annotated, Any, Literal, Optional

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from .. import family
from ..tool_classes import action_specs
from ..client import MiWorkbenchClient
from ..config import MCPSettings

FilterMode = Literal["minimal", "conservative", "standard", "aggressive", "strict"]

#: Each action's arguments, derived from its rows in `tool_classes.ACTION_CLASSES` (ENH-015 item A: one table).
DATASET_SPECS = action_specs("manage_dataset")
TOKENIZATION_SPECS = action_specs("manage_tokenization")

_ACK = Annotated[bool, Field(description="delete: true to delete it and its files")]


def register(mcp: MCPServer, client: MiWorkbenchClient, settings: MCPSettings) -> None:
    @mcp.tool()
    async def manage_dataset(
        action: Annotated[Literal["update", "delete"], Field(description=(
            "update (rename, or set the tokenization junk-filter defaults) or delete (needs acknowledge_permanent)"))],
        dataset_id: Annotated[Optional[str], Field(description="The dataset id from list_datasets")] = None,
        name: Annotated[Optional[str], Field(description="update: the new name", min_length=1, max_length=255)] = None,
        tokenization_filter_enabled: Annotated[Optional[bool], Field(description="update: filter junk samples when this dataset is tokenized")] = None,
        tokenization_filter_mode: Annotated[Optional[FilterMode], Field(description="update: how strict the filter is")] = None,
        tokenization_junk_ratio_threshold: Annotated[Optional[float], Field(
            description="update: drop a sample whose junk ratio is above this (0.0 to 1.0)", ge=0.0, le=1.0)] = None,
        acknowledge_permanent: _ACK = False,
    ) -> Any:
        """Rename a dataset, set the junk-filter defaults its tokenizations start from, or delete it (its row, its
        files and its tokenizations). `update` sends only the fields given, at least one. Re-download a deleted
        dataset with download_dataset (pin `revision` to get the same rows)."""
        refusal = family.check("manage_dataset", action, {
            "dataset_id": dataset_id, "name": name, "tokenization_filter_enabled": tokenization_filter_enabled,
            "tokenization_filter_mode": tokenization_filter_mode,
            "tokenization_junk_ratio_threshold": tokenization_junk_ratio_threshold,
            "acknowledge_permanent": acknowledge_permanent}, DATASET_SPECS)
        if refusal is not None:
            return refusal
        if action == "update":
            body = {k: v for k, v in (
                ("name", name), ("tokenization_filter_enabled", tokenization_filter_enabled),
                ("tokenization_filter_mode", tokenization_filter_mode),
                ("tokenization_junk_ratio_threshold", tokenization_junk_ratio_threshold)) if v is not None}
            if not body:
                return {"refused": "nothing_to_change", "action": action, "argument": "name",
                        "message": "update needs at least one of name, tokenization_filter_enabled, "
                                   "tokenization_filter_mode or tokenization_junk_ratio_threshold. Nothing was sent."}
            return await client.patch(f"/datasets/{dataset_id}", json_body=body)
        if not acknowledge_permanent:
            return family.not_acknowledged("manage_dataset", "delete", "acknowledge_permanent",
                                           "deletes the dataset, its files and its tokenizations")
        return await client.delete(f"/datasets/{dataset_id}")

    @mcp.tool()
    async def manage_tokenization(
        action: Annotated[Literal["create", "preview", "cancel", "delete"], Field(description=(
            "create (tokenize a dataset; queued CPU work), preview (a tokenizer on a short text; writes nothing), "
            "cancel (a running tokenization) or delete (needs acknowledge_permanent)"))],
        dataset_id: Annotated[Optional[str], Field(description="create, cancel, delete: the dataset id")] = None,
        model_id: Annotated[Optional[str], Field(description="create: the model whose tokenizer is used (m_xxxxxxxx, from list_models)")] = None,
        tokenization_id: Annotated[Optional[str], Field(description="cancel, delete: the tokenization id (get_dataset lists them)")] = None,
        tokenizer_name: Annotated[Optional[str], Field(description="preview: a Hugging Face tokenizer repo id (read anonymously)")] = None,
        text: Annotated[Optional[str], Field(description="preview: the text to tokenize (1 to 1000 characters)", min_length=1, max_length=1000)] = None,
        max_length: Annotated[Optional[int], Field(description="create, preview: the sequence length in tokens", ge=1, le=8192)] = None,
        stride: Annotated[Optional[int], Field(description="create: sliding-window overlap for long texts (0 = none)", ge=0)] = None,
        padding: Annotated[Optional[Literal["max_length", "longest", "do_not_pad"]], Field(description="create, preview: padding strategy")] = None,
        truncation: Annotated[Optional[Literal["longest_first", "only_first", "only_second", "do_not_truncate"]], Field(description="create, preview: truncation strategy")] = None,
        add_special_tokens: Annotated[Optional[bool], Field(description="create, preview: add BOS/EOS and the other special tokens")] = None,
        return_attention_mask: Annotated[Optional[bool], Field(description="create, preview: keep the attention mask")] = None,
        enable_cleaning: Annotated[Optional[bool], Field(description=(
            "create: rewrite the text first (strip HTML and URLs, collapse spaces). Off by default: it removes "
            "newlines, chat markers and code layout, and SAE training data should be what the model reads"))] = None,
        tokenization_filter_enabled: Annotated[Optional[bool], Field(description="create: filter junk samples (default: the dataset's setting)")] = None,
        tokenization_filter_mode: Annotated[Optional[FilterMode], Field(description="create: the filter's strictness")] = None,
        tokenization_junk_ratio_threshold: Annotated[Optional[float], Field(description="create: the junk-ratio cut (0.0 to 1.0)", ge=0.0, le=1.0)] = None,
        remove_all_punctuation: Annotated[Optional[bool], Field(description="create: drop every punctuation token (overrides the filter mode)")] = None,
        custom_filter_chars: Annotated[Optional[str], Field(description="create: extra characters to filter from tokens", max_length=255)] = None,
        text_column: Annotated[Optional[str], Field(description=(
            "create: the column to read text from; omit to auto-detect (which falls back to the FIRST text-like "
            "column: name the column when there are several)"), max_length=255)] = None,
        chat_format: Annotated[Optional[Literal["auto", "chat_template", "plain", "none"]], Field(description=(
            "create: how conversation columns are rendered; never wrap raw web text in a chat template"))] = None,
        pack_sequences: Annotated[Optional[bool], Field(description="create: concatenate documents into full max_length blocks (short documents)")] = None,
        shuffle: Annotated[Optional[bool], Field(description=(
            "create: permute the packed blocks (on by default: extraction reads a PREFIX of the tokenized data)"))] = None,
        shuffle_seed: Annotated[Optional[int], Field(description="create: the permutation's seed (derived and recorded when omitted)", ge=0)] = None,
        acknowledge_permanent: _ACK = False,
    ) -> Any:
        """Tokenize a dataset, preview a tokenizer, cancel a tokenization, or delete one (the Tokenizations list's
        actions and its create form's preview). `create` answers at once with the dataset queued; poll get_dataset
        for the tokenization's progress. A dataset tokenizes once per (model, max_length)."""
        refusal = family.check("manage_tokenization", action, {
            "dataset_id": dataset_id, "model_id": model_id, "tokenization_id": tokenization_id,
            "tokenizer_name": tokenizer_name, "text": text, "max_length": max_length, "stride": stride,
            "padding": padding, "truncation": truncation, "add_special_tokens": add_special_tokens,
            "return_attention_mask": return_attention_mask, "enable_cleaning": enable_cleaning,
            "tokenization_filter_enabled": tokenization_filter_enabled,
            "tokenization_filter_mode": tokenization_filter_mode,
            "tokenization_junk_ratio_threshold": tokenization_junk_ratio_threshold,
            "remove_all_punctuation": remove_all_punctuation, "custom_filter_chars": custom_filter_chars,
            "text_column": text_column, "chat_format": chat_format, "pack_sequences": pack_sequences,
            "shuffle": shuffle, "shuffle_seed": shuffle_seed,
            "acknowledge_permanent": acknowledge_permanent}, TOKENIZATION_SPECS)
        if refusal is not None:
            return refusal
        options = {k: v for k, v in (
            ("max_length", max_length), ("stride", stride), ("padding", padding), ("truncation", truncation),
            ("add_special_tokens", add_special_tokens), ("return_attention_mask", return_attention_mask),
            ("enable_cleaning", enable_cleaning), ("tokenization_filter_enabled", tokenization_filter_enabled),
            ("tokenization_filter_mode", tokenization_filter_mode),
            ("tokenization_junk_ratio_threshold", tokenization_junk_ratio_threshold),
            ("remove_all_punctuation", remove_all_punctuation), ("custom_filter_chars", custom_filter_chars),
            ("text_column", text_column), ("chat_format", chat_format), ("pack_sequences", pack_sequences),
            ("shuffle", shuffle), ("shuffle_seed", shuffle_seed)) if v is not None}
        if action == "create":
            return await client.post(f"/datasets/{dataset_id}/tokenize", json_body={"model_id": model_id, **options})
        if action == "preview":
            return await client.post("/datasets/tokenize-preview",
                                     json_body={"tokenizer_name": tokenizer_name, "text": text, **options})
        if action == "cancel":
            return await client.post(f"/datasets/{dataset_id}/tokenizations/{tokenization_id}/cancel")
        if not acknowledge_permanent:
            return family.not_acknowledged("manage_tokenization", "delete", "acknowledge_permanent",
                                           "deletes the tokenization and its files")
        return await client.delete(f"/datasets/{dataset_id}/tokenizations/{tokenization_id}")
