"""RAGAS eval of the FinaRAG pipeline.

Retrieval is the project's own HybridSearchEngine (top 5, 70% semantic / 30% BM25);
generation is Qwen 2.5 14B via Ollama with the pipeline's system prompt; the judge is
the same local model. Writes data/eval/{testset,results}.json.

    DATABASE_URL=postgresql+asyncpg://financial_rag:dev_password@localhost:55432/financial_rag \
    REDIS_URL=redis://localhost:1/0 \
    uv run --python 3.12 --no-project --with-requirements scripts/eval_requirements.txt \
        python scripts/eval_ragas.py
"""

import asyncio
import json
import os
import random
import re
import sys
from pathlib import Path

import httpx

sys.path.insert(0, "src")

from financial_rag.cache.redis_cache import cache  # noqa: E402


async def _no_cache(*_args, **_kwargs):
    return None


# ponytail: embedding cache disabled so the eval never touches a shared Redis
cache.get_embedding = _no_cache
cache.set_embedding = _no_cache

from sqlalchemy import select  # noqa: E402

from financial_rag.database.models import Chunk  # noqa: E402
from financial_rag.database.session import AsyncSessionLocal  # noqa: E402
from financial_rag.retrieval.hybrid_search import HybridSearchEngine  # noqa: E402
from financial_rag.retrieval.query_processor import FinancialQueryProcessor  # noqa: E402

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA = f"{OLLAMA_URL}/api/chat"
MODEL = os.environ.get("GEN_MODEL", "qwen3:4b")
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "gemma3:4b")  # a different model family from the generator, so it is not grading itself
RUN = os.environ.get("RUN_NAME", "baseline")
RERANK = os.environ.get("RERANK") == "1"
NUM_CTX = 8192
OUT = Path("data/eval")
SEED = 42
PER_TYPE = {"TEXT": 30}  # table chunks lost their page and date at ingestion, so questions on them are ambiguous
TOP_K = 5

SYSTEM_PROMPT = """You are a financial analyst assistant specializing in automotive industry data.
Your role is to provide accurate, data-driven answers based on the provided context.

Guidelines:
- Answer based ONLY on the provided context
- If the context doesn't contain the answer, say "I don't have enough information"
- Cite specific numbers, dates, and sources when available
- Be precise with financial figures and units
- If data is from a table, mention that explicitly"""

QUESTION_PROMPT = """Below is one passage from Force Motors' monthly production and sales report for {date}.
Write ONE factual question that this passage alone answers, plus its short exact answer.
The question MUST name "{date}" and the vehicle segment or metric, so it cannot be confused with other months.
Reply as JSON: {{"question": "...", "answer": "..."}}. If the passage has no usable fact, reply {{"question": ""}}.

Page {page}.
Passage:
{text}"""


def chunk_text(chunk: Chunk) -> str:
    """Same table-row formatting as the pipeline's prompt builder."""
    if chunk.type.value == "table_row" and isinstance(chunk.table_json, dict) and "row_dict" in chunk.table_json:
        return f"[Table Row] {chunk.table_json['row_dict']}"
    return chunk.text


async def ollama(client: httpx.AsyncClient, messages: list[dict], as_json: bool = False) -> str:
    body = {"model": MODEL, "messages": messages, "stream": False, "think": False, "options": {"temperature": 0, "num_ctx": NUM_CTX}}
    if as_json:
        body["format"] = "json"
    resp = await client.post(OLLAMA, json=body, timeout=600)
    resp.raise_for_status()
    return resp.json()["message"]["content"]


MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
PAGE_DATE = re.compile(rf"\b({MONTHS})[\s,]+(20\d\d)\b")
HEADER_DATE = re.compile(rf"data\s+for\s+(?:the\s+month\s+of\s+)?({MONTHS})[\s,]+(20\d\d)", re.IGNORECASE)


async def load_chunks() -> list[Chunk]:
    async with AsyncSessionLocal() as session:
        return (await session.execute(select(Chunk).where(Chunk.token_count >= 12).order_by(Chunk.chunk_id))).scalars().all()


def page_dates(chunks: list[Chunk]) -> dict[int, str]:
    """Month and year each page reports on, read from that page's report header text."""
    dates, fallback = {}, {}
    for chunk in chunks:
        text = chunk.text or ""
        header = HEADER_DATE.search(text)
        if header and chunk.page not in dates:
            dates[chunk.page] = f"{header.group(1)} {header.group(2)}"
        loose = PAGE_DATE.search(text)
        if loose and chunk.page not in fallback:
            fallback[chunk.page] = f"{loose.group(1)} {loose.group(2)}"
    return {**fallback, **dates}


async def build_testset(client: httpx.AsyncClient) -> list[dict]:
    path = OUT / "testset.json"
    if path.exists():
        return json.loads(path.read_text())
    chunks = await load_chunks()
    dates = page_dates(chunks)
    random.seed(SEED)
    testset = []
    for chunk_type, wanted in PER_TYPE.items():
        pool = [c for c in chunks if c.type.name == chunk_type and c.page in dates]
        random.shuffle(pool)
        found = 0
        for chunk in pool[: wanted * 3]:
            if found == wanted:
                break
            prompt = QUESTION_PROMPT.format(page=chunk.page, date=dates[chunk.page], text=chunk_text(chunk)[:3000])
            try:
                qa = json.loads(await ollama(client, [{"role": "user", "content": prompt}], as_json=True))
            except json.JSONDecodeError:
                continue
            question = qa.get("question") or ""
            # ponytail: drop questions without a year; they are ambiguous across the monthly reports
            if not (qa.get("answer") and re.search(r"\b20\d\d\b", question)):
                continue
            testset.append({"question": question, "reference": str(qa["answer"]), "source_chunk": chunk.chunk_id, "type": chunk.type.value, "page": chunk.page})
            found += 1
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(testset, indent=2))
    return testset


async def answer_one(client: httpx.AsyncClient, engine: HybridSearchEngine, reranker, item: dict) -> dict:
    entities = FinancialQueryProcessor().extract_entities(item["question"])
    # the project's own query parser supplies month/year filters, as its retrieval design intends
    year = next(iter(entities.years)) if len(entities.years) == 1 else None
    month = next(iter(entities.months)) if len(entities.months) == 1 else None
    results = await engine.search(query=item["question"], top_k=TOP_K * 2 if reranker else TOP_K, semantic_weight=0.7, bm25_weight=0.3, year_filter=year, month_filter=month)
    if reranker:  # same call and weighting as RAGPipeline.query
        reranked = reranker.rerank_with_metadata(query=item["question"], chunks=[r.chunk for r in results], original_scores=[r.hybrid_score for r in results], top_k=TOP_K, alpha=0.7)
        chunks = [chunk for chunk, *_ in reranked]
    else:
        chunks = [r.chunk for r in results[:TOP_K]]
    contexts = [chunk_text(c) for c in chunks]
    context_block = "\n\n".join(f"[Source {i} - Page {c.page}]\n{text}" for i, (c, text) in enumerate(zip(chunks, contexts), 1))
    response = await ollama(
        client,
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": f"Context:\n{context_block}\n\nQuestion: {item['question']}\n\nAnswer in 1-3 sentences, citing the figure and its source."}],
    )
    return {**item, "contexts": contexts, "response": response, "source_retrieved": item["source_chunk"] in [c.chunk_id for c in chunks]}


def judge_metrics() -> dict:
    from langchain_ollama import ChatOllama
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import AnswerAccuracy, Faithfulness

    judge = LangchainLLMWrapper(ChatOllama(model=JUDGE_MODEL, base_url=OLLAMA_URL, temperature=0, num_ctx=NUM_CTX))
    return {"faithfulness": Faithfulness(llm=judge), "answer_accuracy": AnswerAccuracy(llm=judge)}


async def score_one(row: dict, metrics: dict) -> dict:
    from ragas import SingleTurnSample

    sample = SingleTurnSample(user_input=row["question"], retrieved_contexts=row["contexts"], response=row["response"], reference=row["reference"])
    scores = {}
    for name, metric in metrics.items():
        try:
            scores[name] = float(await metric.single_turn_ascore(sample))
        except Exception as exc:  # a small judge sometimes returns unparseable output; counted, not hidden
            print(f"  judge failed on {name}: {type(exc).__name__}", flush=True)
            scores[name] = float("nan")
    return scores


def mean(values: list[float]) -> float:
    clean = [v for v in values if v == v]  # drop NaN from failed judge calls
    return sum(clean) / len(clean) if clean else float("nan")


async def main() -> None:
    results_path = OUT / f"results_{RUN}.jsonl"
    async with httpx.AsyncClient() as client:
        testset = await build_testset(client)
        print(f"test questions: {len(testset)}", flush=True)
        done = {json.loads(line)["question"] for line in results_path.read_text().splitlines()} if results_path.exists() else set()
        engine = HybridSearchEngine()
        await engine.build_bm25_index()
        metrics = judge_metrics()
        reranker = None
        if RERANK:
            from financial_rag.retrieval.reranker import Reranker

            reranker = Reranker()
        for n, item in enumerate(testset, 1):
            if item["question"] in done:
                continue
            row = await answer_one(client, engine, reranker, item)
            row.update(await score_one(row, metrics))
            with results_path.open("a") as out:
                out.write(json.dumps(row, default=float) + "\n")
            print(f"[{n}/{len(testset)}] faithfulness={row['faithfulness']:.2f} answer_accuracy={row['answer_accuracy']:.2f}", flush=True)
    scored = [json.loads(line) for line in results_path.read_text().splitlines()]
    summary = {
        "run": RUN,
        "reranker": RERANK,
        "questions": len(scored),
        "generator": MODEL,
        "judge": JUDGE_MODEL,
        "faithfulness": mean([r["faithfulness"] for r in scored]),
        "answer_accuracy": mean([r["answer_accuracy"] for r in scored]),
        "judge_failures": sum(r["faithfulness"] != r["faithfulness"] or r["answer_accuracy"] != r["answer_accuracy"] for r in scored),
        "source_chunk_retrieved_top5": sum(r["source_retrieved"] for r in scored) / len(scored),
    }
    (OUT / f"summary_{RUN}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
