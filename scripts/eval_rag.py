#!/usr/bin/env python3
"""Evaluate retrieval over Chroma.

Input JSONL format (one per line):
{
  "id": "q1",
  "question": "...",
  "answers": ["optional reference answer"],
  "expected_doc_ids": ["12", "34"],
  "expected_pages": [{"doc_id":"12","page":3}]
}

We compute:
- Recall@K over expected_doc_ids (if provided)
- Recall@K over expected_pages (if provided)
- MRR (doc_id level if provided)
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder
import math


def read_jsonl(path: Path) -> Iterable[Dict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def normalize_expected_pages(pages: List[Dict]) -> List[Tuple[str, int]]:
    out = []
    for p in pages:
        try:
            out.append((str(p["doc_id"]), int(p["page"])))
        except Exception:
            continue
    return out


def recall_at_k(hits: List[bool]) -> float:
    return 1.0 if any(hits) else 0.0


def mrr_at_k(rank: Optional[int]) -> float:
    if rank is None:
        return 0.0
    return 1.0 / rank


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Chroma retrieval with labeled queries")
    parser.add_argument("--queries", default="eval/queries.jsonl")
    parser.add_argument("--db-dir", default="output/chroma")
    parser.add_argument("--collection", default="agentic_rag")
    parser.add_argument("--model", default="BAAI/bge-small-zh-v1.5")
    parser.add_argument("--model-path", default=None, help="Local model path (offline)")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--rerank-model-path", default=None, help="Local cross-encoder path")
    parser.add_argument("--rerank-topk", type=int, default=5)
    parser.add_argument("--hybrid", action="store_true")
    parser.add_argument("--bm25-k", type=int, default=50)
    parser.add_argument("--bm25-weight", type=float, default=0.5)
    parser.add_argument("--vec-weight", type=float, default=0.5)
    args = parser.parse_args()

    queries_path = Path(args.queries)
    if not queries_path.exists():
        raise SystemExit(f"Missing queries file: {queries_path}")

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

    total = 0
    doc_recall = 0.0
    page_recall = 0.0
    mrr_sum = 0.0

    for q in read_jsonl(queries_path):
        total += 1
        question = q.get("question", "")
        expected_doc_ids = [str(x) for x in q.get("expected_doc_ids", [])]
        expected_pages = normalize_expected_pages(q.get("expected_pages", []))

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
            # vector candidates
            for i, m in enumerate(metas):
                key = (m.get("doc_id"), m.get("page_number"), i)
                combined[key] = combined.get(key, 0.0) + args.vec_weight * (vec_scores[i] / vec_max)
            # bm25 candidates
            for i in bm25_top_idx:
                m = all_metas[i]
                key = (m.get("doc_id"), m.get("page_number"), i)
                combined[key] = combined.get(key, 0.0) + args.bm25_weight * (bm25_scores[i] / bm_max)

            # Rebuild contexts from combined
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
            metas = [
                {"doc_id": c["doc_id"], "page_number": c["page_number"]}
                for c in contexts
            ]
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
            metas = [
                {"doc_id": c["doc_id"], "page_number": c["page_number"]}
                for c in contexts
            ]

        # Build retrieved lists
        retrieved_docs = [str(m.get("doc_id")) for m in metas]
        retrieved_pages = [(str(m.get("doc_id")), int(m.get("page_number"))) for m in metas]

        # Doc-level recall and MRR
        if expected_doc_ids:
            hits = [doc in expected_doc_ids for doc in retrieved_docs]
            doc_recall += recall_at_k(hits)
            rank = None
            for idx, doc in enumerate(retrieved_docs, start=1):
                if doc in expected_doc_ids:
                    rank = idx
                    break
            mrr_sum += mrr_at_k(rank)

        # Page-level recall
        if expected_pages:
            hits = [page in expected_pages for page in retrieved_pages]
            page_recall += recall_at_k(hits)

    if total == 0:
        raise SystemExit("No queries found in input")

    print(f"queries: {total}")
    if doc_recall > 0:
        print(f"doc Recall@{args.k}: {doc_recall/total:.3f}")
        print(f"doc MRR@{args.k}: {mrr_sum/total:.3f}")
    if page_recall > 0:
        print(f"page Recall@{args.k}: {page_recall/total:.3f}")


if __name__ == "__main__":
    main()
