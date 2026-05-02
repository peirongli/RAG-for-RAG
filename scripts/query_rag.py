#!/usr/bin/env python3
"""Simple retrieval + answer pipeline over Chroma.

Modes:
- llm=none: prints retrieved contexts and a ready-to-use prompt.
- llm=ollama: calls local Ollama (must have `ollama` installed and model pulled).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import re
import math
import urllib.request
from pathlib import Path
from typing import Dict, List

import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder


def build_prompt(question: str, contexts: List[Dict]) -> str:
    parts = [
        "You are a helpful research assistant. Use only the provided context to answer.",
        "Cite sources as [doc_id:page_number].",
        "If the answer is not in the context, say you don't know.",
        "\nContext:\n",
    ]

    for i, c in enumerate(contexts, start=1):
        parts.append(
            f"[{i}] source=[{c['doc_id']}:{c['page_number']}]\n{c['text']}\n"
        )

    parts.append(f"\nQuestion: {question}\nAnswer:")
    return "\n".join(parts)


def query_ollama(model: str, prompt: str) -> str:
    cmd = ["ollama", "run", model]
    proc = subprocess.run(cmd, input=prompt.encode("utf-8"), capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode("utf-8", errors="ignore").strip())
    return proc.stdout.decode("utf-8", errors="ignore").strip()

def query_deepseek(base_url: str, api_key: str, model: str, prompt: str) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a helpful research assistant."},
            {"role": "user", "content": prompt},
        ],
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
    with urllib.request.urlopen(req, timeout=120) as resp:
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

def load_config(path: Path) -> Dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Query Chroma and (optionally) answer with an LLM")
    parser.add_argument("--db-dir", default="output/chroma")
    parser.add_argument("--collection", default="agentic_rag")
    parser.add_argument("--model", default="BAAI/bge-small-zh-v1.5")
    parser.add_argument("--model-path", default=None, help="Local model path (offline)")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--llm", choices=["none", "ollama", "deepseek"], default="none")
    parser.add_argument("--ollama-model", default="qwen2.5:7b")
    parser.add_argument("--config", default="config/llm.json")
    parser.add_argument("--deepseek-model", default=None)
    parser.add_argument("--deepseek-base-url", default=None)
    parser.add_argument("--rerank-model-path", default=None, help="Local cross-encoder path")
    parser.add_argument("--rerank-topk", type=int, default=5)
    parser.add_argument("--hybrid", action="store_true")
    parser.add_argument("--bm25-k", type=int, default=50)
    parser.add_argument("--bm25-weight", type=float, default=0.5)
    parser.add_argument("--vec-weight", type=float, default=0.5)
    parser.add_argument("question", help="Your question")
    args = parser.parse_args()

    db_dir = Path(args.db_dir)
    client = chromadb.PersistentClient(path=str(db_dir))
    collection = client.get_collection(args.collection)

    if args.model_path:
        embedder = SentenceTransformer(args.model_path, local_files_only=True)
    else:
        embedder = SentenceTransformer(args.model, local_files_only=True)
    q_emb = embedder.encode(args.question, show_progress_bar=False)

    bm25_index = None
    all_docs = None
    all_metas = None
    if args.hybrid:
        all_data = collection.get(include=["documents", "metadatas"])
        all_docs = all_data.get("documents", [])
        all_metas = all_data.get("metadatas", [])
        bm25_index = BM25Index(all_docs)

    results = collection.query(
        query_embeddings=[q_emb],
        n_results=args.k,
        include=["documents", "metadatas", "distances"],
    )
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]

    if args.hybrid and bm25_index is not None and all_docs is not None and all_metas is not None:
        bm25_scores = bm25_index.score(args.question)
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
        contexts: List[Dict] = []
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
        contexts: List[Dict] = []
        for text, meta in zip(docs, metas):
            contexts.append(
                {
                    "text": text,
                    "doc_id": meta.get("doc_id"),
                    "page_number": meta.get("page_number"),
                }
            )

    if args.rerank_model_path:
        contexts = rerank(args.question, contexts, args.rerank_model_path, args.rerank_topk)

    prompt = build_prompt(args.question, contexts)

    if args.llm == "none":
        print(prompt)
        return

    if args.llm == "ollama":
        answer = query_ollama(args.ollama_model, prompt)
        print(answer)
        return
    if args.llm == "deepseek":
        cfg = load_config(Path(args.config)).get("deepseek", {})
        api_key = os.environ.get("DEEPSEEK_API_KEY") or cfg.get("api_key")
        if not api_key or api_key == "YOUR_API_KEY":
            raise SystemExit("Set DEEPSEEK_API_KEY or update config/llm.json with your key.")
        base_url = (
            os.environ.get("DEEPSEEK_BASE_URL")
            or args.deepseek_base_url
            or cfg.get("base_url")
            or "https://api.deepseek.com/v1"
        )
        model = args.deepseek_model or cfg.get("model") or "deepseek-chat"
        answer = query_deepseek(base_url, api_key, model, prompt)
        print(answer)
        return


if __name__ == "__main__":
    main()
