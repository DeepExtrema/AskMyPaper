from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Iterable

from .config import (
    CHUNKS_PATH,
    DEFAULT_ARXIV_QUERY,
    MANIFEST_PATH,
    PAPERS_DIR,
    ensure_project_dirs,
    resolve_repo_path,
)


def extract_text(pdf_path: str | Path) -> list[dict[str, object]]:
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    return [
        {"page": page_index + 1, "text": page.extract_text() or ""}
        for page_index, page in enumerate(reader.pages)
    ]


def chunk_pages(
    pages: Iterable[dict[str, object]],
    source: str,
    chunk_size: int = 500,
    overlap: int = 50,
    min_chars: int = 100,
) -> list[dict[str, object]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0:
        raise ValueError("overlap must be non-negative")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks: list[dict[str, object]] = []
    step = chunk_size - overlap
    for page in pages:
        words = str(page.get("text") or "").split()
        page_number = int(page.get("page") or 0)
        for start in range(0, len(words), step):
            text = " ".join(words[start : start + chunk_size]).strip()
            if len(text) > min_chars:
                chunks.append({"text": text, "source": source, "page": page_number})
    return chunks


def assign_chunk_ids(
    chunks: Iterable[dict[str, object]], start_id: int = 0
) -> list[dict[str, object]]:
    with_ids: list[dict[str, object]] = []
    for offset, chunk in enumerate(chunks):
        item = dict(chunk)
        item["id"] = start_id + offset
        with_ids.append(item)
    return with_ids


def download_papers(
    query: str = DEFAULT_ARXIV_QUERY,
    max_results: int = 40,
    dirpath: str | Path = PAPERS_DIR,
    manifest_path: str | Path = MANIFEST_PATH,
) -> list[dict[str, object]]:
    import arxiv

    output_dir = resolve_repo_path(dirpath)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_file = resolve_repo_path(manifest_path)

    client = arxiv.Client()
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )

    manifest: list[dict[str, object]] = []
    for result in client.results(search):
        pdf_path = Path(result.download_pdf(dirpath=str(output_dir)))
        manifest.append(
            {
                "title": result.title,
                "entry_id": result.entry_id,
                "pdf_url": result.pdf_url,
                "published": result.published.isoformat()
                if result.published is not None
                else None,
                "file": pdf_path.name,
            }
        )

    manifest_file.parent.mkdir(parents=True, exist_ok=True)
    manifest_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def ingest_papers(
    papers_dir: str | Path = PAPERS_DIR,
    chunks_path: str | Path = CHUNKS_PATH,
    chunk_size: int = 500,
    overlap: int = 50,
    min_chars: int = 100,
) -> list[dict[str, object]]:
    ensure_project_dirs()
    paper_dir = resolve_repo_path(papers_dir)
    output_path = resolve_repo_path(chunks_path)
    pdf_paths = sorted(paper_dir.glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(f"No PDFs found in {paper_dir}")

    all_chunks: list[dict[str, object]] = []
    for pdf_path in pdf_paths:
        pages = extract_text(pdf_path)
        all_chunks.extend(
            chunk_pages(
                pages,
                source=pdf_path.name,
                chunk_size=chunk_size,
                overlap=overlap,
                min_chars=min_chars,
            )
        )

    chunks = assign_chunk_ids(all_chunks)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as handle:
        pickle.dump(chunks, handle)
    return chunks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download and chunk robotics PDFs.")
    parser.add_argument("--download", action="store_true", help="Download PDFs from arXiv first.")
    parser.add_argument("--query", default=DEFAULT_ARXIV_QUERY)
    parser.add_argument("--max-results", type=int, default=40)
    parser.add_argument("--papers-dir", default=str(PAPERS_DIR))
    parser.add_argument("--chunks-path", default=str(CHUNKS_PATH))
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--overlap", type=int, default=50)
    parser.add_argument("--min-chars", type=int, default=100)
    args = parser.parse_args(argv)

    if args.download:
        manifest = download_papers(args.query, args.max_results, args.papers_dir)
        print(f"Downloaded {len(manifest)} papers into {args.papers_dir}")

    chunks = ingest_papers(
        papers_dir=args.papers_dir,
        chunks_path=args.chunks_path,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        min_chars=args.min_chars,
    )
    print(f"Wrote {len(chunks)} chunks to {args.chunks_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
