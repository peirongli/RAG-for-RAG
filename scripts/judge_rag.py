#!/usr/bin/env python3
"""LLM judge for RAG answers.

Flow:
- Load queries
- Retrieve contexts from Chroma
- Generate Answer A with RAG (DeepSeek)
- Generate Answer B with direct LLM (Kimi)
- Judge with Qwen (pairwise)

The judge returns a JSON object with scores and preference.
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.request
import re
import math
from pathlib import Path
from typing import Dict, Iterable, List

import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder


def read_jsonl(path: Path) -> Iterable[Dict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def load_config(path: Path) -> Dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def call_openai_compat(
    base_url: str, api_key: str, model: str, messages: List[Dict], timeout: int
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.2,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8", errors="ignore")
    obj = json.loads(body)
    return obj["choices"][0]["message"]["content"].strip()

def rerank(query: str, contexts: List[Dict], model_path: str, topk: int) -> List[Dict]:
    reranker = CrossEncoder(model_path, local_files_only=True)
    pairs = [(query, c["text"]) for c in contexts]
    scores = reranker.predict(pairs)
    scored = list(zip(contexts, scores))
    scored.sort(key=lambda x: x[1], reverse=True)
    return [c for c, _ in scored[:topk]]


def tokenize(text: str) -> List[str]:
    return [t for t in re.split(r"[^a-zA-Z0-9]+", text.lower()) if t]


class BM25Index:
    def __init__(self, docs: List[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.docs = docs
        self.doc_tokens = [tokenize(d) for d in docs]
        self.doc_lens = [len(toks) for toks in self.doc_tokens]
        self.avgdl = sum(self.doc_lens) / max(1, len(self.doc_lens))
        self.df = {}
        for toks in self.doc_tokens:
            seen = set(toks)
            for t in seen:
                self.df[t] = self.df.get(t, 0) + 1
        self.N = len(self.doc_tokens)

    def score(self, query: str) -> List[float]:
        q_toks = tokenize(query)
        scores = [0.0] * self.N
        for t in q_toks:
            df = self.df.get(t, 0)
            if df == 0:
                continue
            idf = math.log(1 + (self.N - df + 0.5) / (df + 0.5))
            for i, toks in enumerate(self.doc_tokens):
                tf = toks.count(t)
                if tf == 0:
                    continue
                denom = tf + self.k1 * (1 - self.b + self.b * (self.doc_lens[i] / self.avgdl))
                scores[i] += idf * (tf * (self.k1 + 1)) / denom
        return scores


def build_answer_prompt(question: str, contexts: List[Dict]) -> List[Dict]:
    ctx = []
    for c in contexts:
        ctx.append(f"source=[{c['doc_id']}:{c['page_number']}]\n{c['text']}")
    context_block = "\n\n".join(ctx)
    user = (
        "Use only the provided context to answer. Cite sources as [doc_id:page]. "
        "If the answer is not in the context, say you do not know.\n\n"
        f"Context:\n{context_block}\n\nQuestion: {question}\nAnswer:"
    )
    return [
        {"role": "system", "content": "You are a helpful research assistant."},
        {"role": "user", "content": user},
    ]


def build_judge_prompt_pairwise(
    question: str,
    answer_a: str,
    answer_b: str,
    contexts: List[Dict],
    references: List[str],
) -> List[Dict]:
    ctx = []
    for c in contexts:
        ctx.append(f"source=[{c['doc_id']}:{c['page_number']}]\n{c['text']}")
    context_block = "\n\n".join(ctx)
    ref_block = "\n".join(references) if references else "(none)"

    instructions = (
        "You are a strict evaluator for retrieval-augmented QA. You must prioritize grounding. "
        "Given the question, two answers, retrieved context, and optional reference answers, "
        "score each answer for correctness AND evidence support. "
        "Answers that are not supported by the provided context must be scored low even if fluent. "
        "If an answer lacks citations or contradicts context, mark it ungrounded. "
        "Use this rubric:\n"
        "5 = correct and fully supported by context; cites sources.\n"
        "4 = mostly correct, supported by context with minor gaps.\n"
        "3 = partially correct or weakly supported.\n"
        "2 = mostly unsupported or speculative.\n"
        "1 = incorrect or unsupported.\n"
        "Return a JSON object with keys: winner (\"A\" or \"B\"), score_a (1-5), score_b (1-5), "
        "grounded_a (true/false), grounded_b (true/false), rationale (short)."
    )

    user = (
        f"Question: {question}\n\n"
        f"Answer A: {answer_a}\n\n"
        f"Answer B: {answer_b}\n\n"
        f"Reference answers: {ref_block}\n\n"
        f"Context:\n{context_block}\n\n"
        "Rules:\n"
        "- Prefer answers that cite evidence from context.\n"
        "- Penalize any answer not supported by context.\n"
        "- If both are unsupported, score both low and pick the less incorrect.\n"
        "Return JSON only."
    )

    return [
        {"role": "system", "content": instructions},
        {"role": "user", "content": user},
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Judge RAG answers with an LLM")
    parser.add_argument("--queries", default="eval/queries.jsonl")
    parser.add_argument("--output", default="eval/judge_results.jsonl")
    parser.add_argument("--db-dir", default="output/chroma")
    parser.add_argument("--collection", default="agentic_rag")
    parser.add_argument("--model", default="BAAI/bge-small-zh-v1.5")
    parser.add_argument("--model-path", default=None, help="Local model path (offline)")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--config", default="config/llm.json")
    parser.add_argument("--rag-provider", default="deepseek")
    parser.add_argument("--direct-provider", default="kimi")
    parser.add_argument("--judge-provider", default="qwen")
    parser.add_argument("--rerank-model-path", default=None, help="Local cross-encoder path")
    parser.add_argument("--rerank-topk", type=int, default=5)
    parser.add_argument("--hybrid", action="store_true")
    parser.add_argument("--bm25-k", type=int, default=50)
    parser.add_argument("--bm25-weight", type=float, default=0.5)
    parser.add_argument("--vec-weight", type=float, default=0.5)
    args = parser.parse_args()

    cfg = load_config(Path(args.config))

    def resolve_provider(name: str) -> Dict:
        data = cfg.get(name, {})
        api_key = os.environ.get(f"{name.upper()}_API_KEY") or data.get("api_key")
        base_url = os.environ.get(f"{name.upper()}_BASE_URL") or data.get("base_url")
        model = os.environ.get(f"{name.upper()}_MODEL") or data.get("model")
        if not api_key or api_key == "YOUR_API_KEY":
            raise SystemExit(f"Missing API key for provider: {name}")
        if not base_url:
            raise SystemExit(f"Missing base_url for provider: {name}")
        if not model:
            raise SystemExit(f"Missing model for provider: {name}")
        return {"api_key": api_key, "base_url": base_url, "model": model}

    rag_cfg = resolve_provider(args.rag_provider)
    direct_cfg = resolve_provider(args.direct_provider)
    judge_cfg = resolve_provider(args.judge_provider)

    client = chromadb.PersistentClient(path=str(Path(args.db_dir)))
    collection = client.get_collection(args.collection)

    if args.model_path:
        embedder = SentenceTransformer(args.model_path, local_files_only=True)
    else:
        embedder = SentenceTransformer(args.model, local_files_only=True)

    bm25_index = None
    all_docs = None
    all_metas = None
    if args.hybrid:
        all_data = collection.get(include=["documents", "metadatas"])
        all_docs = all_data.get("documents", [])
        all_metas = all_data.get("metadatas", [])
        bm25_index = BM25Index(all_docs)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as out:
        for q in read_jsonl(Path(args.queries)):
            question = q.get("question", "")
            references = q.get("answers", [])

            q_emb = embedder.encode(question, show_progress_bar=False)
            results = collection.query(
                query_embeddings=[q_emb],
                n_results=args.k,
                include=["documents", "metadatas", "distances"],
            )
            docs = results.get("documents", [[]])[0]
            metas = results.get("metadatas", [[]])[0]
            dists = results.get("distances", [[]])[0]

            if args.hybrid and bm25_index is not None and all_docs is not None and all_metas is not None:
                bm25_scores = bm25_index.score(question)
                bm25_top_idx = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[
                    : args.bm25_k
                ]
                vec_scores = [1.0 / (1.0 + d) for d in dists]
                vec_max = max(vec_scores) if vec_scores else 1.0
                bm_max = max(bm25_scores[i] for i in bm25_top_idx) if bm25_top_idx else 1.0

                combined = {}
                for i, m in enumerate(metas):
                    key = (m.get("doc_id"), m.get("page_number"), i)
                    combined[key] = combined.get(key, 0.0) + args.vec_weight * (vec_scores[i] / vec_max)
                for i in bm25_top_idx:
                    m = all_metas[i]
                    key = (m.get("doc_id"), m.get("page_number"), i)
                    combined[key] = combined.get(key, 0.0) + args.bm25_weight * (bm25_scores[i] / bm_max)

                merged = sorted(combined.items(), key=lambda x: x[1], reverse=True)
                contexts = []
                for (doc_id, page_number, idx), _score in merged[: args.k]:
                    if idx < len(all_docs):
                        contexts.append(
                            {
                                "text": all_docs[idx],
                                "doc_id": doc_id,
                                "page_number": page_number,
                            }
                        )
            else:
                contexts = []
                for text, meta in zip(docs, metas):
                    contexts.append(
                        {
                            "text": text,
                            "doc_id": meta.get("doc_id"),
                            "page_number": meta.get("page_number"),
                        }
                    )

            if args.rerank_model_path:
                contexts = rerank(question, contexts, args.rerank_model_path, args.rerank_topk)

            # Answer A: RAG (uses context)
            answer_messages = build_answer_prompt(question, contexts)
            answer_a = call_openai_compat(
                rag_cfg["base_url"],
                rag_cfg["api_key"],
                rag_cfg["model"],
                answer_messages,
                args.timeout,
            )

            # Answer B: direct LLM (no context)
            direct_messages = [
                {"role": "system", "content": "You are a helpful research assistant."},
                {"role": "user", "content": question},
            ]
            answer_b = call_openai_compat(
                direct_cfg["base_url"],
                direct_cfg["api_key"],
                direct_cfg["model"],
                direct_messages,
                args.timeout,
            )

            judge_messages = build_judge_prompt_pairwise(
                question, answer_a, answer_b, contexts, references
            )
            judge_raw = call_openai_compat(
                judge_cfg["base_url"],
                judge_cfg["api_key"],
                judge_cfg["model"],
                judge_messages,
                args.timeout,
            )
            try:
                judge_obj = json.loads(judge_raw)
            except Exception:
                judge_obj = {"score": None, "grounded": None, "rationale": judge_raw[:500]}

            out.write(
                json.dumps(
                    {
                        "id": q.get("id"),
                        "question": question,
                        "answer_a": answer_a,
                        "answer_b": answer_b,
                        "judge": judge_obj,
                        "retrieved": [
                            {"doc_id": c["doc_id"], "page": c["page_number"]}
                            for c in contexts
                        ],
                    },
                    ensure_ascii=True,
                )
                + "\n"
            )


if __name__ == "__main__":
    main()
