#!/usr/bin/env python3
"""Build a Chroma vector DB from preprocessed PDF pages."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import chromadb
from sentence_transformers import SentenceTransformer


def read_jsonl(path: Path) -> Iterable[Dict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def load_table_text(csv_path: Path, max_rows: int = 50, max_cols: int = 20) -> str:
    try:
        rows = csv_path.read_text(encoding="utf-8").splitlines()
    except Exception:
        return ""

    clipped = rows[:max_rows]
    if not clipped:
        return ""
    # Clip columns in each row by naive CSV split; preserves readability.
    out_rows: List[str] = []
    for r in clipped:
        cols = r.split(",")[:max_cols]
        out_rows.append("\t".join(cols))
    return "\n".join(out_rows)


def split_sentences(text: str) -> List[str]:
    text = " ".join(text.split())
    if not text:
        return []
    # Simple sentence splitter; good enough for academic prose.
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_text(text: str, max_words: int, overlap_sentences: int) -> List[str]:
    sentences = split_sentences(text)
    if not sentences:
        return []
    chunks: List[str] = []
    cur: List[str] = []
    cur_words = 0

    for sent in sentences:
        sent_words = len(sent.split())
        if cur_words + sent_words > max_words and cur:
            chunks.append(" ".join(cur))
            if overlap_sentences > 0:
                cur = cur[-overlap_sentences:]
                cur_words = sum(len(s.split()) for s in cur)
            else:
                cur, cur_words = [], 0
        cur.append(sent)
        cur_words += sent_words

    if cur:
        chunks.append(" ".join(cur))
    return chunks


def build_documents(record: Dict, include_tables: bool, include_figures: bool, base_dir: Path) -> str:
    parts: List[str] = []
    if record.get("text"):
        parts.append(record["text"])

    if include_tables and record.get("tables"):
        for t in record["tables"]:
            rel = t.get("csv")
            if not rel:
                continue
            table_path = base_dir / record["doc_id"] / rel
            table_text = load_table_text(table_path)
            if table_text:
                parts.append(f"TABLE {t.get('index', '')}:\n{table_text}")

    if include_figures and record.get("images"):
        for img in record["images"]:
            parts.append(
                f"FIGURE {img.get('index', '')}: image={img.get('image','')} bbox={img.get('bbox','')}"
            )

    return "\n\n".join(p for p in parts if p)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Chroma DB from preprocessed pages")
    parser.add_argument("--input", default="output/preprocess/all_pages.jsonl")
    parser.add_argument("--base-dir", default="output/preprocess")
    parser.add_argument("--db-dir", default="output/chroma")
    parser.add_argument("--collection", default="agentic_rag")
    parser.add_argument("--model", default="BAAI/bge-small-zh-v1.5")
    parser.add_argument("--model-path", default=None, help="Local model path (offline)")
    parser.add_argument("--max-words", type=int, default=350)
    parser.add_argument("--overlap-sentences", type=int, default=2)
    parser.add_argument("--include-tables", action="store_true")
    parser.add_argument("--include-figures", action="store_true")
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--reset", action="store_true", help="Delete and recreate collection")
    args = parser.parse_args()

    input_path = Path(args.input)
    base_dir = Path(args.base_dir)
    db_dir = Path(args.db_dir)
    db_dir.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        raise SystemExit(f"Input JSONL not found: {input_path}")

    client = chromadb.PersistentClient(path=str(db_dir))
    if args.reset:
        try:
            client.delete_collection(args.collection)
        except Exception:
            pass

    collection = client.get_or_create_collection(args.collection)

    if args.model_path:
        model = SentenceTransformer(args.model_path, local_files_only=True)
    else:
        model = SentenceTransformer(args.model, local_files_only=True)

    ids: List[str] = []
    docs: List[str] = []
    metas: List[Dict] = []
    total = 0

    for record in read_jsonl(input_path):
        doc_text = build_documents(record, args.include_tables, args.include_figures, base_dir)
        chunks = chunk_text(doc_text, args.max_words, args.overlap_sentences)
        if not chunks:
            continue
        for c_idx, chunk in enumerate(chunks, start=1):
            chunk_id = f"{record['doc_id']}_p{record['page_number']:03d}_c{c_idx:03d}"
            ids.append(chunk_id)
            docs.append(chunk)
            metas.append(
                {
                    "doc_id": record.get("doc_id"),
                    "page_number": record.get("page_number"),
                    "pdf_path": record.get("pdf_path"),
                    "chunk_index": c_idx,
                    "tables": json.dumps(record.get("tables", [])),
                    "images": json.dumps(record.get("images", [])),
                    "page_image": record.get("page_image") or "",
                }
            )

            if len(ids) >= args.batch:
                embeddings = model.encode(docs, batch_size=args.batch, show_progress_bar=False)
                collection.add(ids=ids, documents=docs, metadatas=metas, embeddings=embeddings)
                total += len(ids)
                ids, docs, metas = [], [], []

    if ids:
        embeddings = model.encode(docs, batch_size=args.batch, show_progress_bar=False)
        collection.add(ids=ids, documents=docs, metadatas=metas, embeddings=embeddings)
        total += len(ids)

    print(f"Added {total} chunks to collection '{args.collection}' in {db_dir}")


if __name__ == "__main__":
    main()
