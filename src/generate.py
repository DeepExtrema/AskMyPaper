from __future__ import annotations

import argparse
import os
from typing import Sequence

from .config import DEFAULT_GROQ_MODEL
from .retrieve import hybrid_search


def format_context(
    retrieved: Sequence[dict[str, object]],
    max_chars_per_chunk: int | None = None,
) -> str:
    passages: list[str] = []
    for chunk in retrieved:
        text = str(chunk.get("text") or "").strip()
        if max_chars_per_chunk is not None and len(text) > max_chars_per_chunk:
            text = text[:max_chars_per_chunk].rstrip() + "..."
        passages.append(
            f"[ID: {int(chunk['id']):04d} | {chunk['source']} p.{chunk['page']}]\n{text}"
        )
    return "\n\n".join(passages)


def build_prompt(query: str, retrieved: Sequence[dict[str, object]]) -> str:
    context = format_context(retrieved)
    return f"""You are a research assistant. Answer the user's question using ONLY the provided context passages. Cite sources by their [ID] inline. If the context does not contain enough information, say so explicitly - do not fabricate.

Context:
{context}

Question: {query}

Answer:"""


def generate(
    query: str,
    retrieved: Sequence[dict[str, object]],
    model: str = DEFAULT_GROQ_MODEL,
    temperature: float = 0.2,
    max_tokens: int = 1024,
) -> str:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Set it before running generation or the UI."
        )

    from groq import Groq

    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": build_prompt(query, retrieved)}],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content or ""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run retrieval and grounded generation.")
    parser.add_argument("query")
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--model", default=DEFAULT_GROQ_MODEL)
    args = parser.parse_args(argv)

    chunks = hybrid_search(args.query, top_n=args.top_n)
    print(generate(args.query, chunks, model=args.model))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
