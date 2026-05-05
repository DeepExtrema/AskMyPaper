from __future__ import annotations

import argparse
import json
import pickle
import re
from pathlib import Path
from typing import Sequence

from .config import (
    BM25_PATH,
    CHUNKS_PATH,
    DEFAULT_EMBEDDING_MODEL,
    EMBEDDINGS_META_PATH,
    FAISS_PATH,
    ensure_project_dirs,
    resolve_repo_path,
)


TOKEN_RE = re.compile(r"\b[a-z]+\b")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall((text or "").lower())


def load_chunks(chunks_path: str | Path = CHUNKS_PATH) -> list[dict[str, object]]:
    path = resolve_repo_path(chunks_path)
    with path.open("rb") as handle:
        chunks = pickle.load(handle)
    if not isinstance(chunks, list):
        raise TypeError(f"Expected list of chunks in {path}")
    return chunks


def build_bm25(
    chunks: Sequence[dict[str, object]],
    bm25_path: str | Path = BM25_PATH,
) -> object:
    from rank_bm25 import BM25Okapi

    tokenized = [tokenize(str(chunk.get("text") or "")) for chunk in chunks]
    bm25 = BM25Okapi(tokenized)
    output_path = resolve_repo_path(bm25_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as handle:
        pickle.dump(bm25, handle)
    return bm25


def build_faiss(
    chunks: Sequence[dict[str, object]],
    faiss_path: str | Path = FAISS_PATH,
    metadata_path: str | Path = EMBEDDINGS_META_PATH,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    batch_size: int = 64,
    show_progress_bar: bool = True,
) -> object:
    if not chunks:
        raise ValueError("Cannot build FAISS index with zero chunks")

    import faiss
    import numpy as np
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    texts = [str(chunk.get("text") or "") for chunk in chunks]
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress_bar,
        normalize_embeddings=True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    output_path = resolve_repo_path(faiss_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(output_path))

    meta = {
        "model_name": model_name,
        "dimension": int(embeddings.shape[1]),
        "count": int(embeddings.shape[0]),
        "normalized": True,
    }
    resolve_repo_path(metadata_path).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return index


def build_indices(
    chunks_path: str | Path = CHUNKS_PATH,
    bm25_path: str | Path = BM25_PATH,
    faiss_path: str | Path = FAISS_PATH,
    skip_dense: bool = False,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> dict[str, object]:
    ensure_project_dirs()
    chunks = load_chunks(chunks_path)
    artifacts: dict[str, object] = {"chunks": len(chunks)}
    artifacts["bm25"] = build_bm25(chunks, bm25_path)
    if not skip_dense:
        artifacts["faiss"] = build_faiss(chunks, faiss_path, model_name=model_name)
    return artifacts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build BM25 and FAISS indices.")
    parser.add_argument("--chunks-path", default=str(CHUNKS_PATH))
    parser.add_argument("--bm25-path", default=str(BM25_PATH))
    parser.add_argument("--faiss-path", default=str(FAISS_PATH))
    parser.add_argument("--skip-dense", action="store_true")
    parser.add_argument("--model-name", default=DEFAULT_EMBEDDING_MODEL)
    args = parser.parse_args(argv)

    artifacts = build_indices(
        chunks_path=args.chunks_path,
        bm25_path=args.bm25_path,
        faiss_path=args.faiss_path,
        skip_dense=args.skip_dense,
        model_name=args.model_name,
    )
    print(f"Built indices for {artifacts['chunks']} chunks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
