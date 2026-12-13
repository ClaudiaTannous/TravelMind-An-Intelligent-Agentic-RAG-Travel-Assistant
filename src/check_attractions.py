"""Run from the project root with python src/check_attractions.py"""
from collections import Counter
from pathlib import Path
import json
import sys

path = Path(__file__).resolve().parents[1] / "data/processed/attractions.json"
rows = json.loads(path.read_text(encoding="utf-8"))
counts = Counter(r["city"] for r in rows)
assert counts == dict.fromkeys(["Paris","Barcelona","Rome","London","Amsterdam"],50)
assert len({r["id"] for r in rows}) == len({(r["city"], r["name"].casefold()) for r in rows}) == 250
for r in rows:
    assert all(r[k].strip() for k in ("name","area","description","category","search_text","source"))
    assert r["source"].startswith("https://en.wikivoyage.org/wiki/"+r["city"]+"/")
    assert r["indoor_outdoor"] in {"Indoor","Mixed","Outdoor"}
print("Validated",len(rows),"records.",dict(counts))
term = " ".join(sys.argv[1:]) or "water lilies"
print("Literal search for", term)
for row in rows:
    if term.casefold() in row["search_text"].casefold():
        print(row["id"],row["search_text"],row["source"])
