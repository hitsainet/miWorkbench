"""`docs/schemas/probe-head-ceiling-cases.json`: the ceiling rule shared with miServer 055 (069 FR-069.23, review M3).

The rule's order is asserted by the ROWS (each a case the order decides), not by reading source. `expected` is checked
against an independent implementation of miServer 055 FTDD §6.5a's order written here.
"""
from __future__ import annotations

import json

import pytest

from scripts.generate_mlp_cases import CEILING_CASES, ceiling_cases, render
from src.services.probe_size import resolve_ceiling

PUBLISHED = json.loads(CEILING_CASES.read_text())
ROWS = {row["name"]: row for row in PUBLISHED["rows"]}


def miserver_reference(row):
    """miServer 055 §6.5a: override → checkpoint bytes (headers, else weight files) → served model only when no
    checkpoint bytes are known → unknown. Never params_count × a width."""
    ck = row["checkpoint"]
    if row["override_bytes"] is not None:
        return {"bytes": row["override_bytes"], "basis": "override"}
    if ck["header_tensor_bytes"] is not None:
        return {"bytes": ck["header_tensor_bytes"], "basis": "checkpoint_headers"}
    if ck["weight_file_bytes"] is not None:
        return {"bytes": ck["weight_file_bytes"], "basis": "weight_files"}
    if row["served_parameter_bytes"]:
        return {"bytes": row["served_parameter_bytes"], "basis": "served_model"}
    return {"bytes": None, "basis": "unknown"}


def test_published_file_equals_the_generator():
    assert CEILING_CASES.read_text() == render(ceiling_cases())


def test_no_machine_paths_published():
    text = CEILING_CASES.read_text()
    assert "/tmp" not in text and "scratch" not in text and "/home" not in text


def test_required_rows_present():
    assert PUBLISHED["kind"] == "mi.probe-head-ceiling-cases/1"
    assert {
        "override_set_wins", "float32_checkpoint_served_bfloat16", "prequantized_4bit_checkpoint",
        "bin_checkpoint_counts_weight_files", "damaged_header_counts_weight_files", "mixed_checkpoint",
        "several_quantization_rows_largest", "null_dtype_no_bytes_no_served_model",
        "no_checkpoint_bytes_loaded_model",
    } <= set(ROWS)


@pytest.mark.parametrize("name", list(ROWS))
def test_row_matches_our_rule(name):
    row = ROWS[name]
    ck = row["checkpoint"]
    got = resolve_ceiling(row["override_bytes"], ck["header_tensor_bytes"], ck["weight_file_bytes"]).as_dict()
    assert got == row["expected_without_served_model"]
    assert row["expected_without_served_model"]["basis"] != "served_model"


@pytest.mark.parametrize("name", list(ROWS))
def test_row_matches_miservers_order(name):
    assert ROWS[name]["expected"] == miserver_reference(ROWS[name])


def test_rows_decide_the_order():
    """Each row pins one step; a figure computed any other way would disagree with it."""
    f32 = ROWS["float32_checkpoint_served_bfloat16"]
    assert f32["expected_without_served_model"]["bytes"] == f32["checkpoint"]["header_tensor_bytes"]
    assert f32["checkpoint"]["header_tensor_bytes"] != f32["checkpoint"]["weight_file_bytes"]
    assert f32["checkpoint"]["header_tensor_bytes"] != f32["served_parameter_bytes"]
    q4 = ROWS["prequantized_4bit_checkpoint"]
    assert q4["checkpoint"]["header_tensor_bytes"] < 2 * q4["checkpoint"]["params_count"]
    several = ROWS["several_quantization_rows_largest"]
    assert several["checkpoint"]["header_tensor_bytes"] == max(
        r["header_tensor_bytes"] for r in several["quantization_rows"])
    assert ROWS["null_dtype_no_bytes_no_served_model"]["expected"]["basis"] == "unknown"
    assert ROWS["no_checkpoint_bytes_loaded_model"]["expected"]["basis"] == "served_model"
    assert ROWS["no_checkpoint_bytes_loaded_model"]["expected_without_served_model"]["basis"] == "unknown"
    # Safetensors AND a .bin in one checkpoint: the header bytes (the float32 fixture's), never the files' sum.
    mixed = ROWS["mixed_checkpoint"]
    assert mixed["expected_without_served_model"] == {
        "bytes": f32["checkpoint"]["header_tensor_bytes"], "basis": "checkpoint_headers"}
    assert mixed["checkpoint"]["weight_file_bytes"] > f32["checkpoint"]["weight_file_bytes"]
