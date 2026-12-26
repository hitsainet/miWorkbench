"""The default J-lens fitting corpus, drawn as the reference implementation draws it (ENH-016 B4).

The reference (github.com/anthropics/jacobian-lens, `jlens/examples.py::load_wikitext_prompts`, Apache-2.0) fits on
the FIRST `n_prompts` records of WikiText-103 (`Salesforce/wikitext`, `wikitext-103-raw-v1`, train) whose stripped
text has at least `min_chars` (600) characters, streamed from the Hub, each record unstripped. The paper's default is
1000 prompts; the fitter truncates each to `max_seq_len` (128) tokens.

`offset` skips that many QUALIFYING records first, so a continuation (Part B) draws the next records of the same
stream rather than the same ones again: `offset=1000, n_prompts=200` is records 1000-1199.

The returned name records every field, so the corpus is re-derivable from the artifact.

CORPUS CONSTRUCTION (`construction`), part of the standard recipe. `chunks` (THE DEFAULT): the stream's stripped
texts, skipping blank rows and `=` headers, are joined with a space into one buffer that is cut into consecutive
`max_chars`-character chunks, so a chunk crosses paragraph and record boundaries; when the stream ends, the leftover
buffer is one more prompt if it has >= 200 characters. `offset` then counts CHUNKS: a continuation draws the chunks
after the ones already consumed. `records` (an alternative): the selection above, one prompt per qualifying record,
`offset` counting records.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

DEFAULT_CORPUS_SOURCE: Dict[str, Any] = {
    "kind": "hf",
    "repo": "Salesforce/wikitext",
    "config": "wikitext-103-raw-v1",
    "split": "train",
    "n_prompts": 1000,
    "min_chars": 600,
    "offset": 0,
}


#: `chunks` = the packed stream (the standard recipe's default); `records` = one prompt per qualifying record.
CORPUS_CONSTRUCTIONS = ("chunks", "records")
DEFAULT_CORPUS_CONSTRUCTION = "chunks"
#: The floor for the leftover buffer when the stream ends.
PACKED_TAIL_MIN_CHARS = 200
#: The chunk length when a packed source names none (the fit body's own `max_chars` default).
DEFAULT_PACKED_MAX_CHARS = 2000


def corpus_source_name(source: Dict[str, Any]) -> str:
    """The recipe's corpus name for a source: every field that decides which records were drawn."""
    s = {**DEFAULT_CORPUS_SOURCE, **source}
    if s.get("construction", DEFAULT_CORPUS_CONSTRUCTION) == "chunks":
        return (
            f"hf:{s['repo']}:{s['config']}:{s['split']}"
            f":packed{int(s.get('max_chars') or DEFAULT_PACKED_MAX_CHARS)}chars:offset{int(s['offset'])}"
            f":n{int(s['n_prompts'])}"
        )
    return (
        f"hf:{s['repo']}:{s['config']}:{s['split']}"
        f":records>={int(s['min_chars'])}chars:offset{int(s['offset'])}:n{int(s['n_prompts'])}"
    )


def select_records(records: Iterable[Dict[str, Any]], *, n_prompts: int, min_chars: int, offset: int = 0) -> List[str]:
    """The reference's selection: records whose stripped text has >= min_chars, unstripped, after `offset` of them."""
    prompts: List[str] = []
    if n_prompts <= 0:
        return prompts
    skipped = 0
    for record in records:
        text = record.get("text") or ""
        if len(text.strip()) < min_chars:
            continue
        if skipped < offset:
            skipped += 1
            continue
        prompts.append(text)
        if len(prompts) == n_prompts:
            break
    return prompts


def pack_chunks(records: Iterable[Dict[str, Any]], *, n_prompts: int, max_chars: int, offset: int = 0,
                text_field: str = "text", min_chars: int = PACKED_TAIL_MIN_CHARS) -> List[str]:
    """The standard recipe's packed construction (module docstring), then the first `offset` chunks dropped.

    The stream is read from its start every time, so chunk k is the same text whatever the offset; building
    `offset + n_prompts` chunks and dropping the first `offset` is exactly the continuation of the earlier draw."""
    if n_prompts <= 0:
        return []
    want = int(offset) + int(n_prompts)
    prompts: List[str] = []
    buffer = ""
    for record in records:
        text = str(record.get(text_field, "")).strip()
        if not text or text.startswith("="):
            continue
        buffer += " " + text
        while len(buffer) > max_chars:
            prompts.append(buffer[:max_chars].strip())
            buffer = buffer[max_chars:]
            if len(prompts) >= want:
                return prompts[offset:]
    if buffer.strip() and len(buffer.strip()) >= min_chars and len(prompts) < want:
        prompts.append(buffer.strip())
    return prompts[offset:]


def draw_hf_corpus(
    source: Optional[Dict[str, Any]],
    *,
    load: Optional[Callable[..., Iterable[Dict[str, Any]]]] = None,
) -> Tuple[List[str], str]:
    """Draw `(prompts, corpus_name)` from a Hugging Face dataset; refuse a short draw rather than fit on it."""
    s = {**DEFAULT_CORPUS_SOURCE, **(source or {})}
    if s.get("kind") != "hf":
        raise ValueError(f"corpus_source kind must be 'hf', got {s.get('kind')!r}")
    if load is None:
        from datasets import load_dataset

        def load(repo, config, split):  # noqa: E306 - the Hub stream, as the reference reads it
            return load_dataset(repo, config, split=split, streaming=True, token=False)  # public corpus: anonymous

    construction = s.get("construction") or DEFAULT_CORPUS_CONSTRUCTION
    if construction not in CORPUS_CONSTRUCTIONS:
        raise ValueError(f"corpus_source construction must be one of {CORPUS_CONSTRUCTIONS}, got {construction!r}")
    records = load(s["repo"], s["config"], s["split"])
    if construction == "chunks":
        prompts = pack_chunks(records, n_prompts=int(s["n_prompts"]),
                              max_chars=int(s.get("max_chars") or DEFAULT_PACKED_MAX_CHARS), offset=int(s["offset"]))
    else:
        prompts = select_records(records, n_prompts=int(s["n_prompts"]), min_chars=int(s["min_chars"]),
                                 offset=int(s["offset"]))
    if len(prompts) < int(s["n_prompts"]):
        raise ValueError(
            f"{corpus_source_name(s)} yielded only {len(prompts)} of {int(s['n_prompts'])} records; "
            "lower n_prompts or min_chars rather than fit on a smaller corpus than the recipe claims"
        )
    return prompts, corpus_source_name(s)
