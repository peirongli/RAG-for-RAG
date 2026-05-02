# Agentic-RAG Scientific QA (AIE6002 Final Project)

This repo contains a Retrieval-Augmented Generation (RAG) system for scientific Q&A on arXiv papers related to agentic RAG.

What is included:
- PDF preprocessing (text + table/figure metadata)
- Chroma vector index
- Dense retrieval, reranking, and hybrid retrieval (dense + BM25)
- Answer generation and pairwise LLM judging
- Reproducible evaluation scripts and experiment logs

## 1. Project Goal

Main question:
- Which retrieval setup (dense, reranker, hybrid) improves retrieval and grounded QA the most on this corpus?

Current result trend:
- Hybrid retrieval clearly beats dense-only retrieval on our labeled query sets.
- Better retrieval does not always mean much better judge scores, so prompt and faithfulness design still matter.

## 2. Repository Structure

```text
.
├── config/
│   ├── llm.example.json
│   └── llm.json                 # local only, contains API keys (DO NOT COMMIT)
├── eval/
│   ├── queries.jsonl
│   ├── queries_short.jsonl
│   ├── experiment_results.md
│   ├── experiment_results.csv
│   └── judge_results*.jsonl
├── output/
│   ├── preprocess/
│   └── chroma/
├── papers/                      # local PDF corpus
├── report/
│   ├── final_project_draft.md
│   └── final_project_draft.tex
├── scripts/
│   ├── preprocess_papers.py
│   ├── build_chroma.py
│   ├── query_rag.py
│   ├── eval_rag.py
│   ├── generate_eval_queries.py
│   ├── judge_rag.py
│   └── list_siliconflow_models.py
├── bge-base-en-v1.5/            # local embedding model (large, local only)
├── ms-marco-MiniLM-L6-v2/       # local reranker model (large, local only)
└── README.md
```

## 3. Environment and Dependencies

Recommended Python:
- Python 3.10+ (tested with Anaconda Python 3.12)

Install core packages:
```bash
python -m pip install pdfplumber pypdf chromadb sentence-transformers
```

Note:
- The project supports local model loading (`--model-path`, `--rerank-model-path`) so you can run without HuggingFace network access.

## 4. Required Local Assets for Reproducibility

A fresh clone needs these local assets before running:

1. PDF corpus
- Put all source PDFs under:
- `papers/`

2. Embedding model (local folder)
- `bge-base-en-v1.5/`

3. Reranker model (local folder)
- `ms-marco-MiniLM-L6-v2/`

4. LLM API config (for judge pipeline only)
- Copy `config/llm.example.json` to `config/llm.json`
- Fill your own API keys and model names

Without (1)-(3), retrieval experiments cannot be reproduced. Without (4), judge experiments cannot be reproduced.

## 5. Exact Reproduction Steps (Clean Machine)

Run these steps in order from project root.

### Step 1: Preprocess PDF corpus
```bash
python scripts/preprocess_papers.py \
  --input papers \
  --output output/preprocess
```

Expected artifact:
- `output/preprocess/all_pages.jsonl`

### Step 2: Build Chroma index
```bash
python scripts/build_chroma.py \
  --model-path bge-base-en-v1.5 \
  --include-tables --include-figures \
  --reset
```

Expected artifact:
- `output/chroma/`

### Step 3: Generate evaluation queries
Sentence-grounded mode (good for retrieval debugging):
```bash
python scripts/generate_eval_queries.py \
  --input output/preprocess/all_pages.jsonl \
  --output eval/queries.jsonl \
  --num 50 \
  --mode sentence \
  --min-chars 1200 \
  --seed 42
```

### Step 4: Reproduce dense baseline metrics
```bash
python scripts/eval_rag.py \
  --queries eval/queries.jsonl \
  --db-dir output/chroma \
  --collection agentic_rag \
  --model-path bge-base-en-v1.5 \
  --k 20
```

### Step 5: Reproduce hybrid metrics
```bash
python scripts/eval_rag.py \
  --queries eval/queries.jsonl \
  --db-dir output/chroma \
  --collection agentic_rag \
  --model-path bge-base-en-v1.5 \
  --hybrid \
  --bm25-k 200 \
  --bm25-weight 0.5 \
  --vec-weight 0.5 \
  --k 20
```

### Step 6: Reproduce hybrid + reranker metrics
```bash
python scripts/eval_rag.py \
  --queries eval/queries.jsonl \
  --db-dir output/chroma \
  --collection agentic_rag \
  --model-path bge-base-en-v1.5 \
  --hybrid \
  --bm25-k 200 \
  --bm25-weight 0.5 \
  --vec-weight 0.5 \
  --rerank-model-path ms-marco-MiniLM-L6-v2 \
  --rerank-topk 5 \
  --k 20
```

### Step 7 (Optional): Reproduce QA judge pipeline
```bash
python scripts/judge_rag.py \
  --queries eval/queries_short.jsonl \
  --db-dir output/chroma \
  --collection agentic_rag \
  --model-path bge-base-en-v1.5 \
  --hybrid \
  --bm25-k 200 \
  --bm25-weight 0.5 \
  --vec-weight 0.5 \
  --rerank-model-path ms-marco-MiniLM-L6-v2 \
  --rerank-topk 5 \
  --rag-provider deepseek \
  --direct-provider kimi_siliconflow \
  --judge-provider qwen_siliconflow \
  --timeout 600
```

Expected artifact:
- `eval/judge_results*.jsonl`

## 6. Expected Results Range

Due to environment/API differences, results may not match exactly. But if setup is correct, they should be close.

Typical results from this repo:
- Dense-only (`k=20`, `queries.jsonl`):
  - Doc Recall@20 around `0.75-0.80`
  - Doc MRR@20 around `0.50-0.55`
- Hybrid (`k=20`, `bm25=0.5`, `vec=0.5`, `queries.jsonl`):
  - Doc Recall@20 around `0.95-0.99`
  - Doc MRR@20 around `0.70-0.75`

If your numbers are far outside these ranges, check:
- model folders and paths
- whether index was rebuilt after preprocessing
- query generation seed
- whether you used the same query file

## 7. Current Results Snapshot

From `eval/experiment_results.md`:
- On `eval/queries.jsonl` (50 queries):
  - Dense-only (`k=20`): Doc Recall@20 = 0.760, Doc MRR@20 = 0.531
  - Hybrid (`bm25=0.5, vec=0.5`): Doc Recall@20 = 0.980, Doc MRR@20 = 0.712
- On `eval/queries_short.jsonl` (20 queries):
  - Dense-only (`k=20`): Doc Recall@20 = 0.850, Doc MRR@20 = 0.610
  - Hybrid (`bm25=0.5, vec=0.5`): Doc Recall@20 = 0.950, Doc MRR@20 = 0.750

Takeaway:
- Hybrid retrieval is the main reason performance improves on this corpus.

## 8. Reproducibility Notes

- Use local model paths to avoid network dependency.
- Keep query-generation seeds fixed (`--seed`) for fair comparisons.
- Save run settings with results before comparing methods.

## 9. GitHub Upload Checklist

Before pushing, exclude sensitive and large local files:
- `config/llm.json` (API keys)
- local model folders (`bge-base-en-v1.5/`, `ms-marco-MiniLM-L6-v2/`)
- generated outputs (`output/`, `tmp/`)
- macOS metadata (`.DS_Store`)

Suggested `.gitignore`:
```gitignore
.DS_Store
config/llm.json
bge-base-en-v1.5/
ms-marco-MiniLM-L6-v2/
output/
tmp/
```

If paper distribution is restricted or too large, also ignore:
```gitignore
papers/
```

## 10. Known Limitations

- Current query sets are sentence-grounded and may overestimate lexical retrieval performance.
- Figure/table handling is metadata-level, not full multimodal reasoning.
- Judge outcomes are still sensitive to prompt and rubric settings.

## 11. Next Steps

- Build a human-authored evaluation set (30-50 queries).
- Add citation-faithfulness verification.
- Add latency/cost-quality tradeoff analysis.

