# wikembed

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/wikembed/blob/main/COLAB.ipynb)

Embeds wikichunk output into a FAISS vector index. Takes `chunks.jsonl`, runs a sentence-transformer embedding model, and writes `faiss.index` + `chunks.db` — ready for retrieval with **wikibench** or any FAISS-based RAG system.

```
wikichunk → wikembed → wikibench
   ZIM         FAISS       Benchmarks
```

---

## Full pipeline walkthrough

```bash
# 1 — Chunk a ZIM (wikichunk repo)
wikichunk wikipedia_en_medicine.zim --strategy section --chunk-size 500

# 2 — Embed the chunks
wikembed output/wikipedia_en_medicine/section_500_50/chunks/chunks.jsonl

# Output lands next to the chunks/ directory:
#   output/wikipedia_en_medicine/section_500_50/faiss.index
#   output/wikipedia_en_medicine/section_500_50/chunks.db

# 3 — Benchmark on Pi (wikibench repo)
wikibench run configs/my_run.yaml
```

To run wikichunk + wikembed on **Google Colab** with GPU acceleration, open the notebook above. It handles ZIM download, both pipeline stages, and outputs a downloadable index ZIP.

---

## Installation

```bash
pip install -e .

# Optional: Streamlit UI
pip install -e ".[streamlit]"

# Optional: GPU acceleration
pip install -e ".[gpu]"

# Optional: PyTorch model fallback
pip install -e ".[torch]"
```

Requires Python 3.10+.

---

## Quick start

```bash
# Default: bge-small-en-v1.5, auto FAISS type
wikembed /path/to/chunks/chunks.jsonl

# IVFFlat, larger model, custom output directory
wikembed chunks.jsonl --model BAAI/bge-base-en-v1.5 --faiss-type ivf --out /data/index

# IVFPQ (compressed, low RAM)
wikembed chunks.jsonl --faiss-type ivfpq --m-pq 32
```

Or launch the Streamlit UI:

```bash
streamlit run app.py
```

Or run in Google Colab:

```
COLAB.ipynb
```

---

## Output structure

```
output/
├── faiss.index     ← FAISS vector index (IndexIDMap; vector ID == chunks.id)
├── chunks.db       ← SQLite: articles, chunks, FTS5 index
└── .done           ← written on successful completion; delete to re-run
```

The `chunks.db` schema:

```
articles(id, title, path, source, indexed_at)
chunks(id, article_id, section, depth, chunk_index, text, char_count, embedded)
chunks_fts          ← contentless FTS5, rowid = chunks.id
```

---

## Embedding behaviour

Before embedding, each chunk is optionally prefixed with its section name:

```
Pathophysiology

Inflammatory exudates accumulate in the alveoli...
```

This is skipped for lead sections (depth 0) and generic section names (`References`, `See also`, `Notes`, etc.) that carry no discriminating signal. The prefix improves recall for section-specific queries without inflating the token budget for top-level content.

> **Note:** If you rebuild the index after this behaviour was added, existing indexes are inconsistent. Delete `.done` and re-run wikembed to regenerate.

---

## FAISS index types

| Type | Recall | RAM | Query speed | Training required | Best for |
|------|--------|-----|-------------|-------------------|----------|
| `flat` | 100% | High | Slow at scale | No | < 500k chunks |
| `ivf` | ~97% | Medium | Fast | Yes | 500k – 5M chunks |
| `ivfpq` | ~85% | Low | Fast | Yes | Very large indexes, RAM-constrained |
| `hnsw` | ~98% | High | Very fast | No | Fast queries, no training |
| `auto` | — | — | — | — | flat below threshold, ivf above (default) |

`auto` switches from FlatIP to IVFFlat when chunk count exceeds `--ivf-threshold` (default 500,000).

---

## Embedding models

| Model ID | Dim | Size | Notes |
|----------|-----|------|-------|
| `BAAI/bge-small-en-v1.5` | 384 | 67 MB | Default. Fast, strong for size. |
| `BAAI/bge-base-en-v1.5` | 768 | 279 MB | Better recall, 4× larger. |
| `BAAI/bge-large-en-v1.5` | 1024 | 1.2 GB | Highest quality, GPU recommended. |
| `sentence-transformers/all-MiniLM-L6-v2` | 384 | 80 MB | Faster alternative. |

Any HuggingFace `sentence-transformers` model works. Models in the fastembed registry run via ONNX (fast, no GPU required). Others fall back to PyTorch.

---

## CLI reference

```
wikembed <chunks> [options]

Arguments:
  chunks                    Path to chunks.jsonl (wikichunk output)

Options:
  --model       MODEL_ID    Embedding model (default: BAAI/bge-small-en-v1.5)
  --batch-size  INT         Chunks per embedding call (default: 128)
  --faiss-type  {auto,flat,ivf,ivfpq,hnsw}
                            FAISS index type (default: auto)
  --ivf-threshold INT       Chunk count threshold for auto IVF switch (default: 500000)
  --nprobe      INT         IVF cells probed per query, ivf/ivfpq only (default: 64)
  --m-pq        INT         IVFPQ subquantizers M, must divide model dim (default: 64)
  --save-every  INT         Checkpoint FAISS every N chunks (default: 1024)
  --out         DIR         Output directory (default: same dir as chunks.jsonl)
```

---

## Resume behaviour

Interrupted runs are resumable. On re-run:
- Ingest phase skips articles already in `chunks.db`
- Embed phase skips chunks already marked `embedded=1`

Delete `.done` to force a full re-run. Delete `chunks.db` and `faiss.index` to start completely fresh.

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `fastembed` | ONNX embedding inference (default backend) |
| `faiss-cpu` | Vector index (all index types) |
| `numpy` | Vector math |
| `requests` | Model downloads |
| `tqdm` | Progress display |
| `streamlit` | Web UI — optional (`pip install -e ".[streamlit]"`) |
| `ipywidgets` | Colab UI — optional (`pip install -e ".[colab]"`) |
| `faiss-gpu` | GPU FAISS — optional (`pip install -e ".[gpu]"`) |
| `sentence-transformers` | PyTorch model fallback — optional (`pip install -e ".[torch]"`) |
