"""Views of a finished readout (Part C gap 8, 2026-12-13).

A readout answer runs to 300-750 KB (positions x layers x top_n strings and probabilities per lens type), too large for
an MCP answer. `summary` keeps per layer the top-k tokens and the ranks of the tokens the caller asked about, for the
positions asked (the last one by default); `full` is the stored readout, optionally one page of positions. The UI reads
`full` whole, as before.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence


def _positions(tokens: List[Dict[str, Any]], positions: Optional[Sequence[int]], default_last: bool) -> List[Dict[str, Any]]:
    if positions is None:
        return tokens[-1:] if default_last else tokens
    n = len(tokens)
    wanted = {p + n if p < 0 else p for p in positions}
    return [t for t in tokens if t.get("position") in wanted]


def _rank(row: List[str], token: str) -> Optional[int]:
    """0-based rank of `token` in one cell's top list, matched on the decoded text with surrounding space ignored (a
    BPE token for " Kansas" is the word Kansas); None when it is not within the readout's depth."""
    want = token.strip()
    for k, tok in enumerate(row):
        if tok.strip() == want:
            return k
    return None


def summary(readout: Dict[str, Any], *, top_k: int = 5, tokens: Optional[Sequence[str]] = None,
            positions: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """Per position asked, per lens type, per layer: the top-k tokens and each requested token's rank."""
    meta = readout.get("meta") or {}
    layers_by_type = meta.get("layers_by_type") or {}
    out_positions = []
    for cell in _positions(list(readout.get("tokens") or []), positions, default_last=True):
        by_type: Dict[str, Any] = {}
        for piece in cell.get("results") or []:
            kind = piece.get("type")
            layers = list(layers_by_type.get(kind) or [])
            rows = piece.get("top_tokens") or []
            probs = piece.get("top_probs") or []
            by_type[kind] = {
                "layers": [
                    {"layer": layers[i] if i < len(layers) else i, "top": rows[i][:top_k],
                     "top_probs": [round(float(p), 6) for p in (probs[i] if i < len(probs) else [])[:top_k]]}
                    for i in range(len(rows))
                ],
                "ranks": {
                    t: [_rank(rows[i], t) for i in range(len(rows))] for t in (tokens or [])
                },
            }
        out_positions.append({"position": cell.get("position"), "token": cell.get("token"), "by_type": by_type})
    return {
        "meta": meta,
        "top_k": top_k,
        "requested_tokens": list(tokens or []),
        "rank_depth": meta.get("top_n"),
        "total_positions": len(readout.get("tokens") or []),
        "positions": out_positions,
        "note": ("ranks are 0-based within the readout's depth (rank_depth = its top_n); null means not in the top "
                 "rank_depth at that layer, not absent from the model. Layers are absolute indices."),
    }


def page(readout: Dict[str, Any], *, positions: Optional[Sequence[int]] = None, offset: int = 0,
         limit: Optional[int] = None) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """The full readout restricted to the positions asked, then one page of them; and the page's bounds."""
    chosen = _positions(list(readout.get("tokens") or []), positions, default_last=False)
    total = len(chosen)
    window = chosen[offset: offset + limit if limit is not None else None]
    return ({**readout, "tokens": window},
            {"offset": offset, "limit": limit, "returned": len(window), "total_positions": total})
