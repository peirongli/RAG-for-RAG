#!/usr/bin/env python3
"""Auto-generate candidate evaluation queries from preprocessed pages.

This generator is meant for retrieval evaluation. It can create:
- sentence mode: use a real sentence as the query and answer (grounded)
- heuristic mode: keyword-based generic questions (less reliable)
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Dict, Iterable, List


KEYWORD_PATTERNS = [
    (re.compile(r"\bwe (propose|introduce|present)\b", re.I), "What method does the paper propose?"),
    (re.compile(r"\bwe (show|demonstrate)\b", re.I), "What does the paper show?"),
    (re.compile(r"\bframework\b", re.I), "What framework or system does the paper describe?"),
    (re.compile(r"\bagent\b", re.I), "What kind of agent or agentic system is discussed?"),
    (re.compile(r"\bretrieval\b", re.I), "How does the paper use retrieval?"),
]


def read_jsonl(path: Path) -> Iterable[Dict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def split_sentences(text: str) -> List[str]:
    text = " ".join(text.split())
    if not text:
        return []
    # naive split; good enough for bootstrapping
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if len(p.strip()) > 30]


def pick_question(sentences: List[str]) -> Dict:
    for s in sentences:
        for pat, q in KEYWORD_PATTERNS:
            if pat.search(s):
                return {"question": q, "source_sentence": s}
    # fallback
    if sentences:
        return {
            "question": "What is the main idea discussed in this part of the paper?",
            "source_sentence": sentences[0],
        }
    return {"question": "What is the main idea of the paper?", "source_sentence": ""}

def pick_sentence(sentences: List[str], min_len: int, max_len: int) -> Dict:
    pool = [s for s in sentences if min_len <= len(s) <= max_len]
    if not pool:
        pool = sentences
    if not pool:
        return {"question": "", "answer": "", "source_sentence": ""}
    s = random.choice(pool)
    return {"question": s, "answer": s, "source_sentence": s}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate candidate eval queries")
    parser.add_argument("--input", default="output/preprocess/all_pages.jsonl")
    parser.add_argument("--output", default="eval/queries.jsonl")
    parser.add_argument("--num", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-chars", type=int, default=1200)
    parser.add_argument("--mode", choices=["sentence", "heuristic"], default="sentence")
    parser.add_argument("--min-sent-len", type=int, default=80)
    parser.add_argument("--max-sent-len", type=int, default=260)
    args = parser.parse_args()

    input_path = Path(args.input)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    records = [r for r in read_jsonl(input_path) if len(r.get("text", "")) >= args.min_chars]
    if not records:
        raise SystemExit("No records with sufficient text length")

    random.seed(args.seed)
    sample = random.sample(records, min(args.num, len(records)))

    with out_path.open("w", encoding="utf-8") as f:
        for idx, r in enumerate(sample, start=1):
            sentences = split_sentences(r.get("text", ""))
            if args.mode == "sentence":
                q = pick_sentence(sentences, args.min_sent_len, args.max_sent_len)
            else:
                q = pick_question(sentences)
            obj = {
                "id": f"auto_{idx}",
                "question": q["question"],
                "answers": [q.get("answer", "")] if q.get("answer") else [],
                "expected_doc_ids": [str(r.get("doc_id"))],
                "expected_pages": [{"doc_id": str(r.get("doc_id")), "page": int(r.get("page_number"))}],
                "source_sentence": q.get("source_sentence", ""),
            }
            f.write(json.dumps(obj, ensure_ascii=True) + "\n")


if __name__ == "__main__":
    main()
