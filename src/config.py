from __future__ import annotations

import os
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
PAPERS_DIR = DATA_DIR / "papers"
INDICES_DIR = ROOT_DIR / "indices"
EVAL_DIR = ROOT_DIR / "eval"
REPORT_DIR = ROOT_DIR / "report"

CHUNKS_PATH = INDICES_DIR / "chunks.pkl"
BM25_PATH = INDICES_DIR / "bm25.pkl"
FAISS_PATH = INDICES_DIR / "faiss.index"
EMBEDDINGS_META_PATH = INDICES_DIR / "embeddings.json"
MANIFEST_PATH = PAPERS_DIR / "manifest.json"
GOLDSET_PATH = EVAL_DIR / "goldset.jsonl"
RESULTS_PATH = EVAL_DIR / "results.json"

DEFAULT_ARXIV_QUERY = 'cat:cs.RO AND (SLAM OR "visual odometry" OR "sensor fusion")'
DEFAULT_EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
DEFAULT_GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")


def ensure_project_dirs() -> None:
    for path in (PAPERS_DIR, INDICES_DIR, EVAL_DIR, REPORT_DIR):
        path.mkdir(parents=True, exist_ok=True)


def resolve_repo_path(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return ROOT_DIR / candidate
