# RAG Experiment Results

Date: 2026-04-18  
Project: Agentic RAG for arXiv Q&A

## Datasets
- `eval/queries.jsonl`: 50 auto-generated sentence-grounded queries.
- `eval/queries_short.jsonl`: 20 shorter/noisier sentence-grounded queries.

## Embedding and Retrieval Setup
- Embedder: `bge-base-en-v1.5` (local path)
- Vector DB: Chroma collection `agentic_rag`
- Reranker (optional): `ms-marco-MiniLM-L6-v2` (local path)

## Retrieval Metrics (50-query split)
| Method | Key Settings | Doc Recall | Doc MRR | Page Recall |
|---|---|---:|---:|---:|
| Dense-only | `k=20` | 0.760 | 0.531 | 0.540 |
| Dense-only | `k=50` | 0.900 | 0.536 | 0.660 |
| Dense + rerank | `k=20, rerank_topk=20` | 0.760 | 0.531 | 0.540 |
| Dense + rerank | `k=20, rerank_topk=5` | 0.620 | 0.516 | 0.380 |
| Hybrid | `k=20, bm25_k=200, bm25=0.5, vec=0.5` | 0.980 | 0.712 | 0.960 |
| Hybrid + rerank | `k=20, bm25_k=200, bm25=0.5, vec=0.5, rerank_topk=5` | 0.980 | 0.712 | 0.960 |
| Hybrid (BM25-heavy) | `k=20, bm25_k=200, bm25=0.7, vec=0.3` | 1.000 | 0.990 | 1.000 |
| Hybrid (Vec-heavy) | `k=20, bm25_k=200, bm25=0.3, vec=0.7` | 0.760 | 0.531 | 0.540 |
| BM25-dominant proxy | `k=20, bm25_k=200, bm25=1.0, vec=0.0` | 1.000 | 0.990 | 1.000 |

## Retrieval Metrics (20-query noisy split)
| Method | Key Settings | Doc Recall | Doc MRR | Page Recall |
|---|---|---:|---:|---:|
| Dense-only | `k=20` | 0.850 | 0.610 | 0.650 |
| Hybrid | `k=20, bm25_k=200, bm25=0.5, vec=0.5` | 0.950 | 0.750 | 0.950 |

## LLM Judge Summary (latest 20-query run)
Source file: `eval/judge_results1.jsonl`

- Records: 20
- Valid judge schema: 20/20
- Avg score A (RAG + DeepSeek): 3.20
- Avg score B (Direct Kimi): 3.25

## Notes and Interpretation
- Hybrid retrieval materially improves recall and ranking over dense-only on both splits.
- BM25 weight is highly influential on sentence-grounded query sets because lexical overlap is strong.
- Reranker provided little additional gain under the current query style and retrieval quality.
- Judge scores are nearly tied in the latest run, indicating prompt/rubric improvements reduced prior bias.

## Caveat
- Current query sets are sentence-grounded and may overestimate lexical retrieval performance.
- For final paper claims, add a human-written query set (30-50 items) and report metrics on both sets.
