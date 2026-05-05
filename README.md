# Hybrid RAG over Robotics Papers

Hybrid retrieval-augmented generation for a robotics/SLAM paper corpus. The system chunks PDFs, builds BM25 and FAISS dense indices, fuses both rankings with Reciprocal Rank Fusion, generates grounded answers with Groq, and evaluates BM25 vs dense vs hybrid retrieval.

## Setup

Install Python 3.12 first. The default `python` on this machine is currently Python 3.14, which is too new for a reliable FAISS/PyTorch install path on Windows.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -r requirements.txt
```

Set your Groq key before using generation or the UI:

```powershell
$env:GROQ_API_KEY="your-key-here"
```

## Build The Corpus

Download and chunk the default robotics/SLAM arXiv corpus:

```powershell
python -m src.ingest --download --max-results 40
```

If arXiv is slow, place PDFs manually in `data/papers/` and run:

```powershell
python -m src.ingest
```

This writes `indices/chunks.pkl`.

## Build Indices

```powershell
python -m src.index
```

This writes:

- `indices/bm25.pkl`
- `indices/faiss.index`
- `indices/embeddings.json`

## Search And Generate

Retrieve passages:

```powershell
python -m src.retrieve "How does ORB-SLAM handle loop closure?" --top-n 5
```

Generate a grounded answer:

```powershell
python -m src.generate "How does loop closure work in visual SLAM?"
```

Run the UI:

```powershell
python -m src.app
```

Open the printed local URL, usually `http://127.0.0.1:7860`.

## Evaluation

Create `eval/goldset.jsonl` with records like:

```json
{"qid": "q01", "question": "How does ORB-SLAM detect loop closures?", "answerable": true, "relevant_ids": [42, 117]}
{"qid": "q99", "question": "Which paper proves teleportation-based SLAM?", "answerable": false, "relevant_ids": []}
```

Build it quickly by running hybrid retrieval top-20 for each question, skimming the chunks, and marking 1-3 genuinely relevant IDs. Keep 3-5 unanswerable questions for refusal checks.

Run:

```powershell
python -m src.eval
```

The evaluator writes `eval/results.json` with Recall@5, MRR, and nDCG@10 for BM25, dense, and hybrid RRF.

## Tests

The pure unit tests do not require FAISS, sentence-transformers, Gradio, or Groq:

```powershell
python -m unittest discover -s tests -v
```

After installing dependencies, `pytest` can also run them:

```powershell
pytest -q
```
