# Hybrid Retrieval RAG over Robotics Papers

## Problem & Corpus

This project builds an information retrieval system over a robotics and SLAM paper corpus. The corpus is intended to contain 30-50 arXiv PDFs from `cs.RO` matching SLAM, visual odometry, and sensor fusion topics. The system answers research questions by retrieving evidence passages first and generating only from those passages.

## Architecture

```mermaid
flowchart LR
    PDFs[PDF papers] --> Extract[PDF text extraction]
    Extract --> Chunks[Page-aware 500-word chunks]
    Chunks --> BM25[BM25 sparse index]
    Chunks --> FAISS[FAISS dense index]
    BM25 --> RRF[Reciprocal Rank Fusion]
    FAISS --> RRF
    RRF --> Context[Top passages with IDs]
    Context --> LLM[Groq Llama generation]
    LLM --> Answer[Answer with inline citations]
```

## Methods

PDFs are parsed with `pypdf`. Each page is split into 500-word chunks with a 50-word overlap, retaining `id`, `source`, and `page` metadata. Sparse retrieval uses `rank-bm25` with lowercase alphabetic tokenization. Dense retrieval uses `sentence-transformers/all-MiniLM-L6-v2` embeddings normalized for cosine similarity and searched with FAISS `IndexFlatIP`.

Hybrid retrieval combines BM25 and dense top-20 rankings using Reciprocal Rank Fusion with `k=60`. Generation uses Groq with `llama-3.3-70b-versatile` by default. The prompt instructs the model to answer only from retrieved context and cite chunk IDs inline.

## Evaluation

The evaluation compares BM25-only, dense-only, and hybrid RRF retrieval on a manually curated JSONL goldset. For each answerable question, 1-3 chunk IDs are marked relevant after skimming retrieved candidates. Unanswerable questions are included separately to test the generation prompt's refusal behavior, but retrieval metrics are computed only on answerable questions with relevant chunk IDs.

| Retriever | Recall@5 | MRR | nDCG@10 |
|---|---:|---:|---:|
| BM25 |  |  |  |
| Dense (MiniLM) |  |  |  |
| Hybrid (RRF) |  |  |  |

## Limitations

The initial goldset is self-seeded from system retrieval results, which can bias the evaluation toward retrievers that already surface the candidate passages. The corpus is small and focused on a narrow robotics subset. The current metrics evaluate retrieval quality, not full answer faithfulness or citation correctness.

## Future Work

Future improvements include cross-encoder reranking over the hybrid top-20, query expansion before RRF fusion, a broader robotics corpus, and a separate LLM-based faithfulness grader for generated answers.
