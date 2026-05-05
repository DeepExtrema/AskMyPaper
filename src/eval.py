from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Callable, Iterable, Sequence

from .config import GOLDSET_PATH, RESULTS_PATH, resolve_repo_path
from .retrieve import bm25_search, dense_search, hybrid_ids


def recall_at_k(retrieved: Sequence[int], relevant: Iterable[int], k: int) -> float:
    relevant_set = {int(doc_id) for doc_id in relevant}
    return 1.0 if any(int(doc_id) in relevant_set for doc_id in retrieved[:k]) else 0.0


def mrr(retrieved: Sequence[int], relevant: Iterable[int]) -> float:
    relevant_set = {int(doc_id) for doc_id in relevant}
    for index, doc_id in enumerate(retrieved):
        if int(doc_id) in relevant_set:
            return 1.0 / (index + 1)
    return 0.0


def ndcg_at_k(retrieved: Sequence[int], relevant: Iterable[int], k: int) -> float:
    relevant_set = {int(doc_id) for doc_id in relevant}
    dcg = sum(
        1.0 / math.log2(index + 2)
        for index, doc_id in enumerate(retrieved[:k])
        if int(doc_id) in relevant_set
    )
    ideal_hits = min(len(relevant_set), k)
    ideal = sum(1.0 / math.log2(index + 2) for index in range(ideal_hits))
    return dcg / ideal if ideal > 0 else 0.0


def load_goldset(path: str | Path = GOLDSET_PATH) -> list[dict[str, object]]:
    goldset_path = resolve_repo_path(path)
    records: list[dict[str, object]] = []
    with goldset_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if "qid" not in record or "question" not in record:
                raise ValueError(f"Missing qid/question in {goldset_path}:{line_number}")
            records.append(record)
    return records


def evaluate_retriever(
    goldset: Sequence[dict[str, object]],
    retrieve_ids: Callable[[str, int], list[int]],
    top_k: int = 10,
) -> dict[str, object]:
    per_question: list[dict[str, object]] = []
    for record in goldset:
        if record.get("answerable", True) is False:
            continue
        relevant_ids = [int(doc_id) for doc_id in record.get("relevant_ids", [])]
        if not relevant_ids:
            continue
        retrieved = retrieve_ids(str(record["question"]), top_k)
        per_question.append(
            {
                "qid": record["qid"],
                "retrieved": retrieved,
                "recall_at_5": recall_at_k(retrieved, relevant_ids, 5),
                "mrr": mrr(retrieved, relevant_ids),
                "ndcg_at_10": ndcg_at_k(retrieved, relevant_ids, 10),
            }
        )

    if not per_question:
        raise ValueError(
            "Goldset has no answerable questions with relevant_ids. Fill eval/goldset.jsonl first."
        )

    count = len(per_question)
    metrics = {
        "recall_at_5": sum(float(row["recall_at_5"]) for row in per_question) / count,
        "mrr": sum(float(row["mrr"]) for row in per_question) / count,
        "ndcg_at_10": sum(float(row["ndcg_at_10"]) for row in per_question) / count,
    }
    return {"num_questions": count, "metrics": metrics, "per_question": per_question}


def run_evaluation(
    goldset_path: str | Path = GOLDSET_PATH,
    results_path: str | Path = RESULTS_PATH,
) -> dict[str, object]:
    goldset = load_goldset(goldset_path)
    retrievers: dict[str, Callable[[str, int], list[int]]] = {
        "bm25": lambda question, top_k: bm25_search(question, top_k=top_k),
        "dense": lambda question, top_k: dense_search(question, top_k=top_k),
        "hybrid_rrf": lambda question, top_k: hybrid_ids(question, top_k=top_k),
    }
    results = {
        "goldset_path": str(resolve_repo_path(goldset_path)),
        "num_goldset_records": len(goldset),
        "num_unanswerable_records": sum(
            1 for record in goldset if record.get("answerable", True) is False
        ),
        "retrievers": {
            name: evaluate_retriever(goldset, retrieve_ids)
            for name, retrieve_ids in retrievers.items()
        },
    }

    output_path = resolve_repo_path(results_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate BM25, dense, and hybrid retrieval.")
    parser.add_argument("--goldset", default=str(GOLDSET_PATH))
    parser.add_argument("--results", default=str(RESULTS_PATH))
    args = parser.parse_args(argv)

    results = run_evaluation(args.goldset, args.results)
    print(json.dumps(results["retrievers"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
