from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Sequence

from .config import BM25_PATH, CHUNKS_PATH, DEFAULT_EMBEDDING_MODEL, FAISS_PATH, resolve_repo_path
from .index import load_chunks, tokenize


_CHUNKS_CACHE: list[dict[str, object]] | None = None
_BM25_CACHE: object | None = None
_FAISS_CACHE: object | None = None
_MODEL_CACHE: object | None = None
_MODEL_CACHE_NAME: str | None = None


def validate_chunk_ids(chunks: Sequence[dict[str, object]]) -> None:
    for expected_id, chunk in enumerate(chunks):
        if int(chunk.get("id", -1)) != expected_id:
            raise ValueError(
                "Chunk IDs must be sequential integers matching list position; "
                f"expected {expected_id}, found {chunk.get('id')!r}"
            )


def get_chunks(chunks_path: str | Path = CHUNKS_PATH) -> list[dict[str, object]]:
    global _CHUNKS_CACHE
    if _CHUNKS_CACHE is None:
        chunks = load_chunks(chunks_path)
        validate_chunk_ids(chunks)
        _CHUNKS_CACHE = chunks
    return _CHUNKS_CACHE


def get_bm25(bm25_path: str | Path = BM25_PATH) -> object:
    global _BM25_CACHE
    if _BM25_CACHE is None:
        path = resolve_repo_path(bm25_path)
        with path.open("rb") as handle:
            _BM25_CACHE = pickle.load(handle)
    return _BM25_CACHE


def get_faiss_index(faiss_path: str | Path = FAISS_PATH) -> object:
    global _FAISS_CACHE
    if _FAISS_CACHE is None:
        import faiss

        _FAISS_CACHE = faiss.read_index(str(resolve_repo_path(faiss_path)))
    return _FAISS_CACHE


def get_dense_model(model_name: str = DEFAULT_EMBEDDING_MODEL) -> object:
    global _MODEL_CACHE, _MODEL_CACHE_NAME
    if _MODEL_CACHE is None or _MODEL_CACHE_NAME != model_name:
        from sentence_transformers import SentenceTransformer

        _MODEL_CACHE = SentenceTransformer(model_name)
        _MODEL_CACHE_NAME = model_name
    return _MODEL_CACHE


def _top_score_indices(scores: Sequence[float], top_k: int) -> list[int]:
    return [
        idx
        for idx, _ in sorted(
            enumerate(scores),
            key=lambda item: (-float(item[1]), item[0]),
        )[:top_k]
    ]


def bm25_search(
    query: str,
    top_k: int = 20,
    bm25: object | None = None,
    chunks: Sequence[dict[str, object]] | None = None,
) -> list[int]:
    chunks = get_chunks() if chunks is None else chunks
    if not chunks:
        return []
    bm25 = get_bm25() if bm25 is None else bm25
    scores = bm25.get_scores(tokenize(query))
    return _top_score_indices(scores, min(top_k, len(chunks)))


def dense_search(
    query: str,
    top_k: int = 20,
    faiss_index: object | None = None,
    model: object | None = None,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> list[int]:
    import numpy as np

    index = get_faiss_index() if faiss_index is None else faiss_index
    model = get_dense_model(model_name) if model is None else model
    search_k = min(top_k, int(index.ntotal))
    if search_k <= 0:
        return []
    query_vector = model.encode([query], normalize_embeddings=True)
    query_vector = np.asarray(query_vector, dtype=np.float32)
    _, idxs = index.search(query_vector, search_k)
    return [int(idx) for idx in idxs[0].tolist() if int(idx) >= 0]


def rrf_fuse(
    rankings: Sequence[Sequence[int]],
    k: int = 60,
    top_n: int = 10,
) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        seen_in_ranking: set[int] = set()
        for rank, doc_id in enumerate(ranking, start=1):
            doc_id = int(doc_id)
            if doc_id in seen_in_ranking:
                continue
            seen_in_ranking.add(doc_id)
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_n]


def hybrid_ids(
    query: str,
    top_k: int = 10,
    bm25_top_k: int = 20,
    dense_top_k: int = 20,
    rrf_k: int = 60,
) -> list[int]:
    bm25_hits = bm25_search(query, top_k=bm25_top_k)
    dense_hits = dense_search(query, top_k=dense_top_k)
    return [doc_id for doc_id, _ in rrf_fuse([bm25_hits, dense_hits], k=rrf_k, top_n=top_k)]


def hybrid_search(
    query: str,
    top_n: int = 5,
    bm25_top_k: int = 20,
    dense_top_k: int = 20,
    rrf_k: int = 60,
) -> list[dict[str, object]]:
    chunks = get_chunks()
    bm25_hits = bm25_search(query, top_k=bm25_top_k, chunks=chunks)
    dense_hits = dense_search(query, top_k=dense_top_k)
    fused = rrf_fuse([bm25_hits, dense_hits], k=rrf_k, top_n=top_n)
    results: list[dict[str, object]] = []
    for doc_id, score in fused:
        chunk = dict(chunks[doc_id])
        chunk["rrf_score"] = score
        results.append(chunk)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Search the hybrid RAG indices.")
    parser.add_argument("query")
    parser.add_argument("--top-n", type=int, default=5)
    args = parser.parse_args(argv)

    for chunk in hybrid_search(args.query, top_n=args.top_n):
        text = str(chunk.get("text", "")).replace("\n", " ")
        print(
            f"[{int(chunk['id']):04d}] {chunk['source']} p.{chunk['page']} "
            f"score={float(chunk['rrf_score']):.4f}"
        )
        print(text[:500])
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
