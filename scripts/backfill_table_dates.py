"""Give table and table-row chunks the month/year of the report they sit in.

At ingestion Docling's provenance `page_no` was read as `.page`, so every table landed on
page 1 with no date, and month/year filters could never match it. This locates each table
in the document text rebuilt from the page-level chunks, takes the nearest preceding
"data for <Month Year>" header, and writes it into chunk_metadata. Dry run by default.

    DATABASE_URL=... uv run ... python scripts/backfill_table_dates.py [--apply]
"""

import argparse
import asyncio
import re
import sys

sys.path.insert(0, "src")

from sqlalchemy import select  # noqa: E402

from financial_rag.database.models import Chunk  # noqa: E402
from financial_rag.database.session import AsyncSessionLocal  # noqa: E402

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]
HEADER = re.compile(rf"data\s+for\s+(?:the\s+month\s+of\s+)?({'|'.join(MONTHS)})[\s,]+(20\d\d)", re.IGNORECASE)
STRIDE = 1800  # page-level chunks are 2000-char windows with 200 overlap (docling_extractor)
TABLE_ID = re.compile(r"_table_(\d+)$")
ROW_ID = re.compile(r"_table(\d+)_row\d+$")


def squash(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def window_index(chunk: Chunk) -> int:
    return int(chunk.chunk_id.rsplit("_page_", 1)[1])


def rebuild_document(text_chunks: list[Chunk]) -> str:
    """Full markdown from the overlapping 2000-char windows, in order."""
    doc = ""
    for chunk in sorted(text_chunks, key=window_index):
        doc = doc[: window_index(chunk) * STRIDE] + chunk.text
    return doc


def locate(doc_squashed: str, table_text: str) -> int | None:
    """Position of the table: its first numeric row that occurs exactly once in the document."""
    for line in table_text.splitlines():
        line = squash(line)
        if len(line) > 15 and re.search(r"\d", line) and doc_squashed.count(line) == 1:
            return doc_squashed.index(line)
    return None


def date_before(doc_squashed: str, pos: int) -> tuple[str, str] | None:
    headers = [m for m in HEADER.finditer(doc_squashed) if m.start() <= pos]
    if not headers:
        return None
    last = headers[-1]
    return last.group(2), f"{MONTHS.index(last.group(1).lower()) + 1:02d}"


async def main(apply: bool) -> None:
    async with AsyncSessionLocal() as session:
        chunks = (await session.execute(select(Chunk))).scalars().all()
        text_chunks = [c for c in chunks if c.type.name == "TEXT" and "_page_" in c.chunk_id]
        doc = rebuild_document(text_chunks)
        doc_squashed = squash(doc)
        # ponytail: positions are measured in the whitespace-squashed text; good enough to order headers vs tables
        tables = {}
        for chunk in (c for c in chunks if c.type.name == "TABLE"):
            match = TABLE_ID.search(chunk.chunk_id)
            pos = locate(doc_squashed, chunk.text)
            dated = date_before(doc_squashed, pos) if pos is not None else None
            if match and dated:
                tables[int(match.group(1))] = dated
        updated = {"TABLE": 0, "TABLE_ROW": 0}
        missed = {"TABLE": 0, "TABLE_ROW": 0}
        for chunk in (c for c in chunks if c.type.name in ("TABLE", "TABLE_ROW")):
            match = (TABLE_ID if chunk.type.name == "TABLE" else ROW_ID).search(chunk.chunk_id)
            dated = tables.get(int(match.group(1))) if match else None
            if not dated:
                missed[chunk.type.name] += 1
                continue
            year, month = dated
            chunk.chunk_metadata = {
                **(chunk.chunk_metadata or {}),
                "years": [year],
                "months": [month],
                "primary_year": year,
                "primary_month": month,
                "date_source": "backfill_table_position",
            }
            updated[chunk.type.name] += 1
        print(f"tables dated: {len(tables)} | updated: {updated} | no date found: {missed}")
        if apply:
            await session.commit()
            print("committed")
        else:
            await session.rollback()
            print("dry run, nothing written (use --apply)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--apply", action="store_true", help="write the dates (default: dry run)")
    asyncio.run(main(parser.parse_args().apply))
