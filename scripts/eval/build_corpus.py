"""Extract the Tata Motors sales/production press-release PDFs into data/eval/corpus.jsonl.

    uv run --no-project --with pypdf python scripts/eval/build_corpus.py
"""

import hashlib
import json
import re
from pathlib import Path

from pypdf import PdfReader

SRC = Path("data/tata_working")
OUT = Path("data/eval/corpus.jsonl")
KEEP = re.compile(r"sales|wholesale|production|dispatch", re.IGNORECASE)
MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
MONTH_YEAR = re.compile(rf"\b({MONTHS})[\s,']+(20\d\d)\b", re.IGNORECASE)
QUARTER = re.compile(r"\b(Q[1-4])\s*FY\s*'?(\d{2,4})\b", re.IGNORECASE)


def period(title: str, text: str) -> dict:
    """Reporting period from the title first, else the body's first mention."""
    for source in (title, text[:1500]):
        if m := QUARTER.search(source):
            year = m.group(2)
            return {"period": f"{m.group(1).upper()} FY{year[-2:]}", "month": None, "fy": f"FY{year[-2:]}"}
        if m := MONTH_YEAR.search(source):
            return {"period": f"{m.group(1).title()} {m.group(2)}", "month": m.group(1).title(), "year": int(m.group(2))}
    return {"period": None, "month": None}


def main() -> None:
    seen, docs = set(), []
    for pdf in sorted(SRC.glob("*.pdf")):
        title = re.sub(r"^\d{4}_\d{3}_", "", pdf.stem)
        if not KEEP.search(title):
            continue
        text = "\n".join(page.extract_text() or "" for page in PdfReader(pdf).pages)
        text = re.sub(r"[ \t]+", " ", text).strip()
        digest = hashlib.sha1(re.sub(r"\W+", "", text.lower()).encode()).hexdigest()
        if len(text) < 200 or digest in seen:  # ponytail: exact-text dedupe; scraper saved many releases twice
            continue
        seen.add(digest)
        docs.append({"doc_id": f"tata_{len(docs):03d}", "company": "Tata Motors", "title": title, "file": pdf.name, **period(title, text), "text": text})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(d) + "\n" for d in docs))
    print(f"{len(docs)} unique reports -> {OUT}; without period: {sum(not d['period'] for d in docs)}")


if __name__ == "__main__":
    main()
