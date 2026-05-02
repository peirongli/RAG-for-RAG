#!/usr/bin/env python3
"""
Preprocess PDFs for RAG:
- Extract text per page
- Extract tables to CSV (with bboxes)
- Extract figures/images (cropped)
- Optionally render full-page images via pdftoppm
Outputs per-document JSON and a global JSONL index.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pdfplumber
from pypdf import PdfReader


def has_cmd(cmd: str) -> bool:
    return shutil.which(cmd) is not None


@dataclass
class PageRecord:
    doc_id: str
    pdf_path: str
    page_number: int
    text: str
    tables: List[Dict[str, Any]]
    images: List[Dict[str, Any]]
    page_image: Optional[str]


def write_csv(rows: List[List[str]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for row in rows:
            writer.writerow(["" if v is None else str(v) for v in row])


def render_pages(pdftoppm: str, pdf_path: Path, out_dir: Path, dpi: int) -> Dict[int, str]:
    out_prefix = out_dir / "page"
    cmd = [pdftoppm, "-png", "-r", str(dpi), str(pdf_path), str(out_prefix)]
    subprocess.run(cmd, check=True)

    page_map: Dict[int, str] = {}
    # pdftoppm names: page-1.png, page-2.png, ...
    for img in sorted(out_dir.glob("page-*.png")):
        try:
            page_num = int(img.stem.split("-")[-1])
        except ValueError:
            continue
        page_map[page_num] = str(img)
    return page_map


def extract_tables(
    page: pdfplumber.page.Page, tables_dir: Path, page_id: str, doc_dir: Path
) -> List[Dict[str, Any]]:
    table_records: List[Dict[str, Any]] = []
    for t_idx, table in enumerate(page.find_tables(), start=1):
        rows = table.extract()
        if not rows:
            continue
        csv_path = tables_dir / f"{page_id}_t{t_idx}.csv"
        write_csv(rows, csv_path)
        table_records.append(
            {
                "index": t_idx,
                "bbox": list(table.bbox),
                "csv": str(csv_path.relative_to(doc_dir)),
            }
        )
    return table_records


def extract_images(
    page: pdfplumber.page.Page, images_dir: Path, page_id: str, dpi: int, doc_dir: Path
) -> List[Dict[str, Any]]:
    image_records: List[Dict[str, Any]] = []
    for i_idx, im in enumerate(page.images, start=1):
        # pdfplumber uses (x0, top, x1, bottom)
        bbox = (im.get("x0"), im.get("top"), im.get("x1"), im.get("bottom"))
        if any(v is None for v in bbox):
            continue
        try:
            cropped = page.crop(bbox).to_image(resolution=dpi)
            img_path = images_dir / f"{page_id}_i{i_idx}.png"
            cropped.save(img_path)
            image_records.append(
                {
                    "index": i_idx,
                    "bbox": list(bbox),
                    "image": str(img_path.relative_to(doc_dir)),
                }
            )
        except Exception:
            # Some vector images or masks may fail to render; skip gracefully.
            continue
    return image_records


def extract_doc(
    pdf_path: Path,
    out_root: Path,
    render: bool,
    dpi: int,
    max_pages: Optional[int],
) -> List[PageRecord]:
    doc_id = pdf_path.stem
    doc_dir = out_root / doc_id
    pages_dir = doc_dir / "pages"
    images_dir = doc_dir / "images"
    tables_dir = doc_dir / "tables"

    pages_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    page_images: Dict[int, str] = {}
    if render:
        try:
            page_images = render_pages("pdftoppm", pdf_path, pages_dir, dpi)
        except Exception:
            page_images = {}

    records: List[PageRecord] = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            if max_pages is not None and i > max_pages:
                break
            page_id = f"p{i:03d}"
            text = page.extract_text() or ""
            tables = extract_tables(page, tables_dir, page_id, doc_dir)
            images = extract_images(page, images_dir, page_id, dpi, doc_dir)
            page_image = page_images.get(i)
            if page_image:
                page_image = str(Path(page_image).relative_to(doc_dir))
            records.append(
                PageRecord(
                    doc_id=doc_id,
                    pdf_path=str(pdf_path),
                    page_number=i,
                    text=text,
                    tables=tables,
                    images=images,
                    page_image=page_image,
                )
            )

    # doc-level metadata
    meta_path = doc_dir / "document.json"
    try:
        reader = PdfReader(str(pdf_path))
        meta = reader.metadata or {}
        meta_data = {"title": meta.title, "author": meta.author, "producer": meta.producer}
    except Exception:
        meta_data = {}
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "doc_id": doc_id,
                "pdf_path": str(pdf_path),
                "num_pages": len(records),
                "metadata": meta_data,
            },
            f,
            indent=2,
        )

    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess PDFs for RAG (text, tables, images).")
    parser.add_argument("--input", default="papers", help="Input folder containing PDFs")
    parser.add_argument("--output", default="output/preprocess", help="Output folder")
    parser.add_argument("--render-pages", action="store_true", help="Render full-page images via pdftoppm")
    parser.add_argument("--dpi", type=int, default=200, help="DPI for rendering images")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of PDFs to process")
    parser.add_argument("--max-pages", type=int, default=None, help="Max pages per PDF")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip PDFs with existing document.json and append to JSONL",
    )
    args = parser.parse_args()

    input_dir = Path(args.input)
    out_root = Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)

    if args.render_pages and not has_cmd("pdftoppm"):
        raise SystemExit("pdftoppm not found. Install poppler or run without --render-pages")

    pdfs = sorted(input_dir.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs found in {input_dir}")

    if args.limit is not None:
        pdfs = pdfs[: args.limit]

    jsonl_path = out_root / "all_pages.jsonl"
    jsonl_mode = "a" if args.resume else "w"

    with jsonl_path.open(jsonl_mode, encoding="utf-8") as f:
        for pdf_path in pdfs:
            doc_dir = out_root / pdf_path.stem
            if args.resume and (doc_dir / "document.json").exists():
                continue
            records = extract_doc(pdf_path, out_root, args.render_pages, args.dpi, args.max_pages)
            for rec in records:
                f.write(json.dumps(asdict(rec), ensure_ascii=True) + "\n")


if __name__ == "__main__":
    main()
