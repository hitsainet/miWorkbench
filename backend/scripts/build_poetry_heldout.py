"""Build poetry_heldout: rhyming couplets from biglam/gutenberg-poetry-corpus (CC0) @ fcd42e24.
Deterministic: candidates ranked by sha256 of (gutenberg_id, line1, line2); no randomness."""

import hashlib
import json
import re
import sys

import cmudict
import pyarrow.parquet as pq

parquet, practice_path, out, n_want = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
CMU = cmudict.dict()
practice = json.load(open(practice_path))["items"]
practice_words = {w.lower() for it in practice for w in it["intermediates"]}
practice_text = " ".join(it["prompt"].lower() for it in practice)


def rhyme_part(word):
    prons = CMU.get(word)
    if not prons:
        return None
    parts = set()
    for p in prons:
        idx = [i for i, ph in enumerate(p) if ph[-1] in "12"]
        if not idx:
            return None
        parts.add(" ".join(p[idx[-1] :]).replace("2", "1"))
    return parts


LINE_OK = re.compile(r"^[A-Za-z][A-Za-z ,;:'\-!?.]{23,68}$")
LAST = re.compile(r"([A-Za-z]+)([,;:.!?']*)\s*$")

t = pq.read_table(parquet).to_pydict()
lines, gids = t["line"], t["gutenberg_id"]
cands = []
for i in range(len(lines) - 1):
    a, b = lines[i].strip(), lines[i + 1].strip()
    if gids[i] != gids[i + 1] or not LINE_OK.match(a) or not LINE_OK.match(b):
        continue
    if a.isupper() or b.isupper():
        continue
    ma, mb = LAST.search(a), LAST.search(b)
    if not ma or not mb:
        continue
    wa, wb = ma.group(1).lower(), mb.group(1).lower()
    if wa == wb or len(wb) < 3 or len(wa) < 3 or wb in practice_words:
        continue
    if wa.endswith(wb) or wb.endswith(wa):
        continue
    ra, rb = rhyme_part(wa), rhyme_part(wb)
    if not ra or not rb or not (ra & rb):
        continue
    if a.lower() in practice_text or b.lower() in practice_text:
        continue
    prefix = b[: mb.start(1)]
    if not prefix.endswith(" ") or len(prefix.split()) < 4:
        continue
    key = hashlib.sha256(f"{gids[i]}\x1f{a}\x1f{b}".encode()).hexdigest()
    cands.append((key, gids[i], a, prefix, wa, wb))

cands.sort()
items, used_words, per_book = [], set(), {}
for _key, gid, a, prefix, wa, wb in cands:
    if wb in used_words or per_book.get(gid, 0) >= 2:
        continue
    used_words.add(wb)
    per_book[gid] = per_book.get(gid, 0) + 1
    items.append(
        {"name": f"gutenberg-{gid}-{wa}-{wb}", "prompt": f"A rhyming couplet:\n{a}\n{prefix}", "intermediates": [wb]}
    )
    if len(items) == n_want:
        break
json.dump({"items": items}, open(out, "w"), indent=2, ensure_ascii=False)
open(out, "a").write("\n")
print(len(cands), "candidates;", len(items), "items;", len(per_book), "books")
