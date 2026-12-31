"""RAGAS eval of FinaRAG over the Tata Motors sales/production reports.

Generator and judge are served by vLLM (OpenAI API). The judge (phi-4) is a different
model family from the generators (Qwen3), so no model grades itself.

    python rag_eval.py testset                 # build data/eval/testset_tata.json
    python rag_eval.py run --variant baseline  # or: headers, filter, rerank, full
"""

import argparse
import asyncio
import json
import os
import random
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from openai import AsyncOpenAI

DATA = Path(os.environ.get("EVAL_DIR", "data/eval"))
GEN_URL = os.environ.get("GEN_URL", "http://localhost:8001/v1")
JUDGE_URL = os.environ.get("JUDGE_URL", "http://localhost:8002/v1")
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "microsoft/phi-4")
API_KEY = os.environ.get("VLLM_API_KEY", "x")
DEVICE = os.environ.get("DEVICE", "cuda")
SEED = 42
TESTSET_SIZE = 150
CONCURRENCY = 16
JUDGE_REPEATS = 3
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]


@dataclass(frozen=True)
class Variant:
    chunking: str  # "fixed" = project's 500-token windows; "doc" = section chunks with a document header
    period_filter: bool
    rerank: bool
    generator: str
    prompt: str  # "project" = pipeline's system prompt; "grounded" = extract-then-answer prompt
    top_k: int = 5


VARIANTS = {
    "baseline": Variant("fixed", False, False, "Qwen/Qwen3-4B", "project"),
    "headers": Variant("doc", False, False, "Qwen/Qwen3-4B", "project"),
    "filter": Variant("doc", True, False, "Qwen/Qwen3-4B", "project"),
    "rerank": Variant("doc", True, True, "Qwen/Qwen3-4B", "project"),
    "prompt": Variant("doc", True, True, "Qwen/Qwen3-4B", "grounded"),
    "full": Variant("doc", True, True, "Qwen/Qwen3-14B", "grounded"),
    "full_project_prompt": Variant("doc", True, True, "Qwen/Qwen3-14B", "project"),
}

PROJECT_SYSTEM = """You are a financial analyst assistant specializing in automotive industry data.
Your role is to provide accurate, data-driven answers based on the provided context.

Guidelines:
- Answer based ONLY on the provided context
- If the context doesn't contain the answer, say "I don't have enough information"
- Cite specific numbers, dates, and sources when available
- Be precise with financial figures and units
- If data is from a table, mention that explicitly"""

GROUNDED_SYSTEM = """You answer questions about automaker sales and production reports using ONLY the numbered sources.
Rules:
- First find the source whose company, reporting period (month/quarter and year) and scope (domestic, exports, global, segment) all match the question. Ignore sources for other periods even if they look similar.
- Copy figures exactly as written in that source (keep its units and number format). Never compute or estimate a figure that is not stated.
- Answer in one or two sentences: the figure, what it measures, the period, and the source number, e.g. "... (Source 2)".
- If no source states the answer, reply exactly: I don't have enough information."""

QGEN_PROMPT = """You are writing an evaluation set for a question-answering system over automaker press releases.
Below is ONE Tata Motors report covering {period}.

Write 2 factual questions that this report alone answers, each with a short exact answer copied from the report.
Requirements:
- Each question MUST name Tata Motors, the period "{period}", and the exact scope (e.g. domestic sales, exports, commercial vehicles, passenger vehicles, M&HCV, EV, Jaguar Land Rover wholesales, global wholesales).
- Prefer different facts: one unit volume and one growth % or a segment figure.
- The answer is a number with its unit (e.g. "48,988 vehicles", "26%"), copied as written.
Reply as JSON: {{"items": [{{"question": "...", "answer": "..."}}, ...]}}

Report title: {title}
Report:
{text}"""

CHECK_PROMPT = """Report:
{text}

Question: {question}
Using only the report, give the exact answer as a short phrase copied from the report. If the report does not answer it unambiguously, reply NONE."""


# ---------- corpus & chunking ----------

def load_corpus() -> list[dict]:
    return [json.loads(line) for line in (DATA / "corpus.jsonl").read_text().splitlines()]


def fixed_chunks(docs: list[dict], size: int = 500, overlap: int = 50) -> list[dict]:
    """The project's config: 500-token windows with 50 overlap, no document context."""
    import tiktoken

    enc = tiktoken.get_encoding("cl100k_base")
    chunks = []
    for doc in docs:
        tokens = enc.encode(doc["text"])
        for start in range(0, max(len(tokens) - overlap, 1), size - overlap):
            chunks.append({"doc_id": doc["doc_id"], "text": enc.decode(tokens[start : start + size]), "embed_text": None})
    return chunks


def build_chunks(docs: list[dict], chunking: str) -> list[dict]:
    """"doc": paragraph-packed chunks, each prefixed with company, period and title so it is self-identifying."""
    if chunking == "fixed":
        return fixed_chunks(docs)
    out = []
    for doc in docs:
        header = f"[{doc['company']} | {doc['period'] or 'period unknown'} | {doc['title']}]"
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", doc["text"]) if p.strip()]
        buf = ""
        for para in paragraphs + [None]:
            if para is None or (buf and len(buf) + len(para) > 1800):
                if buf:
                    out.append({"doc_id": doc["doc_id"], "text": f"{header}\n{buf}", "embed_text": None})
                buf = ""
                if para is None:
                    break
            buf = f"{buf}\n\n{para}" if buf else para
    return out


# ---------- retrieval ----------

def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def query_period(question: str) -> dict:
    """Month+year or quarter+FY named in the question."""
    q = question.lower()
    if m := re.search(r"\b(q[1-4])\s*fy\s*'?(\d{2,4})\b", q):
        return {"period": f"{m.group(1).upper()} FY{m.group(2)[-2:]}"}
    if m := re.search(rf"\b({'|'.join(MONTHS)})[\s,']+(20\d\d)\b", q):
        return {"period": f"{m.group(1).title()} {m.group(2)}"}
    return {}


class Retriever:
    def __init__(self, docs: list[dict], variant: Variant):
        from rank_bm25 import BM25Okapi
        from sentence_transformers import CrossEncoder, SentenceTransformer

        self.variant = variant
        self.period_of = {d["doc_id"]: d["period"] for d in docs}
        self.chunks = build_chunks(docs, variant.chunking)
        self.embedder = SentenceTransformer("nomic-ai/nomic-embed-text-v1.5", trust_remote_code=True, device=DEVICE)
        self.vectors = self.embedder.encode([f"search_document: {c['text']}" for c in self.chunks], normalize_embeddings=True, batch_size=32)
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])
        self.reranker = CrossEncoder("BAAI/bge-reranker-v2-m3", max_length=1024, device=DEVICE) if variant.rerank else None

    def search(self, question: str) -> list[dict]:
        sem = self.vectors @ self.embedder.encode(f"search_query: {question}", normalize_embeddings=True)
        lex = np.asarray(self.bm25.get_scores(tokenize(question)))

        def minmax(x: np.ndarray) -> np.ndarray:
            return (x - x.min()) / (x.max() - x.min() + 1e-9)

        score = 0.7 * minmax(sem) + 0.3 * minmax(lex)  # the project's HybridSearchEngine weighting
        candidates = np.argsort(-score)
        if self.variant.period_filter and (period := query_period(question).get("period")):
            matching = [i for i in candidates if self.period_of[self.chunks[i]["doc_id"]] == period]
            # ponytail: falls back to unfiltered ranking when no report carries the asked period
            candidates = matching + [i for i in candidates if i not in set(matching)] if matching else candidates
        pool = [self.chunks[i] for i in candidates[: 30 if self.reranker else self.variant.top_k]]
        if self.reranker:
            scores = self.reranker.predict([(question, c["text"]) for c in pool])
            pool = [pool[i] for i in np.argsort(-scores)]
        return pool[: self.variant.top_k]


# ---------- LLM calls ----------

async def chat(client: AsyncOpenAI, model: str, messages: list[dict], json_mode: bool = False, max_tokens: int = 512) -> str:
    extra = {"chat_template_kwargs": {"enable_thinking": False}} if "Qwen3" in model else {}
    resp = await client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0,
        max_tokens=max_tokens,
        response_format={"type": "json_object"} if json_mode else None,
        extra_body=extra,
    )
    return resp.choices[0].message.content or ""


NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def numbers(text: str) -> set[str]:
    return {n.replace(",", "").rstrip(".") for n in NUM.findall(text)}


def figure_match(reference: str, response: str) -> bool:
    """Deterministic check: every number in the reference appears in the response (commas/lakh grouping ignored)."""
    ref = numbers(reference)
    return bool(ref) and ref <= numbers(response)


# ---------- test set ----------

async def build_testset() -> None:
    docs = [d for d in load_corpus() if d["period"]]
    judge = AsyncOpenAI(base_url=JUDGE_URL, api_key=API_KEY)
    sem = asyncio.Semaphore(CONCURRENCY)

    async def for_doc(doc: dict) -> list[dict]:
        async with sem:
            try:
                raw = await chat(judge, JUDGE_MODEL, [{"role": "user", "content": QGEN_PROMPT.format(period=doc["period"], title=doc["title"], text=doc["text"][:7000])}], json_mode=True)
                items = json.loads(raw).get("items", [])
            except (json.JSONDecodeError, AttributeError):
                return []
            kept = []
            for item in items:
                q, a = str(item.get("question", "")), str(item.get("answer", ""))
                if not (q and a and doc["period"].split()[-1][-2:] in q and numbers(a)):
                    continue
                # answerability check: an independent read of the report must reproduce the answer's figures
                check = await chat(judge, JUDGE_MODEL, [{"role": "user", "content": CHECK_PROMPT.format(text=doc["text"][:7000], question=q)}], max_tokens=60)
                if figure_match(a, check):
                    kept.append({"question": q, "reference": a, "doc_id": doc["doc_id"], "period": doc["period"]})
            return kept

    candidates = [item for items in await asyncio.gather(*map(for_doc, docs)) for item in items]
    random.seed(SEED)
    random.shuffle(candidates)
    testset = candidates[:TESTSET_SIZE]
    (DATA / "testset_tata.json").write_text(json.dumps(testset, indent=2))
    print(f"candidates={len(candidates)} kept={len(testset)} docs_covered={len({t['doc_id'] for t in testset})}")


# ---------- run ----------

def judge_metrics() -> dict:
    from langchain_openai import ChatOpenAI
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import AnswerAccuracy, Faithfulness

    llm = LangchainLLMWrapper(ChatOpenAI(model=JUDGE_MODEL, base_url=JUDGE_URL, api_key=API_KEY, temperature=0, max_tokens=2048))
    return {"faithfulness": Faithfulness(llm=llm), "answer_accuracy": AnswerAccuracy(llm=llm)}


async def score(row: dict, metrics: dict) -> dict:
    from ragas import SingleTurnSample

    sample = SingleTurnSample(user_input=row["question"], retrieved_contexts=row["contexts"], response=row["response"], reference=row["reference"])
    async def once(name: str, metric) -> float:
        try:
            return float(await metric.single_turn_ascore(sample))
        except Exception as exc:  # judge parse failures are counted in the summary, not hidden
            print(f"judge failed on {name}: {type(exc).__name__}: {exc}"[:200], flush=True)
            return float("nan")

    # the judge varies run to run on identical inputs, so each metric is the mean of JUDGE_REPEATS calls
    out = {}
    for name, metric in metrics.items():
        runs = await asyncio.gather(*(once(name, metric) for _ in range(JUDGE_REPEATS)))
        out[name] = mean(runs)
        out[f"{name}_runs"] = runs
    return out


def mean(values: list[float]) -> float:
    clean = [v for v in values if v == v]
    return round(sum(clean) / len(clean), 4) if clean else float("nan")


async def run(name: str) -> None:
    variant = VARIANTS[name]
    testset = json.loads((DATA / "testset_tata.json").read_text())
    retriever = Retriever(load_corpus(), variant)
    gen = AsyncOpenAI(base_url=GEN_URL, api_key=API_KEY)
    metrics = judge_metrics()
    system = PROJECT_SYSTEM if variant.prompt == "project" else GROUNDED_SYSTEM
    sem = asyncio.Semaphore(CONCURRENCY)

    async def one(item: dict) -> dict:
        chunks = retriever.search(item["question"])
        # judged contexts carry the same [Source N] labels the generator saw, so cited answers are verifiable
        contexts = [f"[Source {i}]\n{c['text']}" for i, c in enumerate(chunks, 1)]
        block = "\n\n".join(contexts)
        async with sem:
            response = await chat(gen, variant.generator, [{"role": "system", "content": system}, {"role": "user", "content": f"Context:\n{block}\n\nQuestion: {item['question']}\n\nAnswer in 1-3 sentences, citing the figure and its source."}])
            row = {**item, "contexts": contexts, "response": response, "source_retrieved": item["doc_id"] in {c["doc_id"] for c in chunks}, "figure_match": figure_match(item["reference"], response)}
            row.update(await score(row, metrics))
        return row

    rows = await asyncio.gather(*map(one, testset))
    (DATA / f"results_tata_{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    summary = {
        "variant": name,
        **variant.__dict__,
        "judge": JUDGE_MODEL,
        "questions": len(rows),
        "faithfulness": mean([r["faithfulness"] for r in rows]),
        "answer_accuracy": mean([r["answer_accuracy"] for r in rows]),
        "figure_exact_match": mean([float(r["figure_match"]) for r in rows]),
        "source_doc_hit_at_k": mean([float(r["source_retrieved"]) for r in rows]),
        "judge_repeats": JUDGE_REPEATS,
        "judge_failed_calls": sum(v != v for r in rows for k in ("faithfulness_runs", "answer_accuracy_runs") for v in r[k]),
    }
    (DATA / f"summary_tata_{name}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=["testset", "run"])
    parser.add_argument("--variant", choices=list(VARIANTS))
    args = parser.parse_args()
    asyncio.run(build_testset() if args.cmd == "testset" else run(args.variant))
