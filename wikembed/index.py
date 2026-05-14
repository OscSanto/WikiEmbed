"""
FAISS index management.

Supported types (all wrapped in IndexIDMap so FAISS ID == SQLite chunk ID):
  flat   — IndexFlatIP       exact search, no training
  ivf    — IndexIVFFlat      approximate, fast at scale, requires training
  ivfpq  — IndexIVFPQ        IVF + product quantisation, tiny RAM footprint
  hnsw   — IndexHNSWFlat     graph-based, log(n) queries, no training

Atomic save via .tmp → rename so a crash never corrupts the index file.
"""
from __future__ import annotations

import os
import math
import numpy as np
import faiss
from pathlib import Path

_NPROBE_DEFAULT  = 64
_EF_SEARCH       = 64
_HNSW_M          = 16
_HNSW_EF_CONSTR  = 200


def _make_flat(dim: int) -> faiss.IndexIDMap:
    return faiss.IndexIDMap(faiss.IndexFlatIP(dim))


def _nlist(n_total: int) -> int:
    return max(4, min(int(math.sqrt(n_total)), 4096))


def make_ivf(
    n_total:    int,
    train_vecs: np.ndarray,
    nprobe:     int = _NPROBE_DEFAULT,
) -> faiss.IndexIDMap:
    dim   = train_vecs.shape[1]
    nl    = _nlist(n_total)
    q     = faiss.IndexFlatIP(dim)
    inner = faiss.IndexIVFFlat(q, dim, nl, faiss.METRIC_INNER_PRODUCT)
    inner.train(train_vecs)
    inner.nprobe = min(nl, nprobe)
    idx = faiss.IndexIDMap(inner)
    print(f"  IVFFlat trained: nlist={nl} nprobe={inner.nprobe} "
          f"train_n={len(train_vecs):,}", flush=True)
    return idx


def make_ivfpq(
    n_total:    int,
    train_vecs: np.ndarray,
    m_pq:       int = 64,
    nbits:      int = 8,
    nprobe:     int = _NPROBE_DEFAULT,
) -> faiss.IndexIDMap:
    dim = train_vecs.shape[1]
    # M must divide dim; step down to nearest valid value
    m = m_pq
    while m > 1 and dim % m != 0:
        m -= 1
    m = max(1, m)
    if m != m_pq:
        print(f"  IVFPQ: adjusted M {m_pq}→{m} (must divide dim={dim})", flush=True)
    nl    = _nlist(n_total)
    q     = faiss.IndexFlatIP(dim)
    inner = faiss.IndexIVFPQ(q, dim, nl, m, nbits)
    inner.train(train_vecs)
    inner.nprobe = min(nl, nprobe)
    idx = faiss.IndexIDMap(inner)
    print(f"  IVFPQ trained: nlist={nl} M={m} nbits={nbits} "
          f"nprobe={inner.nprobe} train_n={len(train_vecs):,}", flush=True)
    return idx


def make_hnsw(
    dim:            int,
    M:              int = _HNSW_M,
    ef_construction: int = _HNSW_EF_CONSTR,
) -> faiss.IndexIDMap:
    inner = faiss.IndexHNSWFlat(dim, M, faiss.METRIC_INNER_PRODUCT)
    inner.hnsw.efConstruction = ef_construction
    print(f"  HNSW created: dim={dim} M={M} efConstruction={ef_construction}", flush=True)
    return faiss.IndexIDMap(inner)


def load_or_create(
    index_path: Path,
    dim:        int = 384,
    nprobe:     int = _NPROBE_DEFAULT,
) -> faiss.IndexIDMap:
    if index_path.exists() and index_path.stat().st_size > 100:
        idx   = faiss.read_index(str(index_path))
        inner = faiss.downcast_index(idx.index)
        if hasattr(inner, "nprobe"):
            inner.nprobe = min(nprobe, getattr(inner, "nlist", nprobe))
        if hasattr(inner, "hnsw"):
            inner.hnsw.efSearch = _EF_SEARCH
        if hasattr(inner, "make_direct_map"):
            inner.make_direct_map()
        print(f"  Loaded FAISS index: {idx.ntotal:,} vectors", flush=True)
        return idx
    print(f"  Creating new FAISS FlatIP index (dim={dim})", flush=True)
    return _make_flat(dim)


def save(index: faiss.IndexIDMap, index_path: Path) -> None:
    tmp = index_path.with_suffix(".tmp")
    faiss.write_index(index, str(tmp))
    if tmp.exists():
        os.replace(str(tmp), str(index_path))


def add_vectors(
    index:     faiss.IndexIDMap,
    chunk_ids: list[int],
    vectors:   np.ndarray,
) -> None:
    index.add_with_ids(vectors, np.array(chunk_ids, dtype=np.int64))


def search(
    index:     faiss.IndexIDMap,
    query_vec: np.ndarray,
    top_k:     int = 10,
) -> list[tuple[int, float]]:
    q = query_vec.reshape(1, -1).astype(np.float32)
    scores, ids = index.search(q, top_k)
    return [
        (int(cid), float(score))
        for cid, score in zip(ids[0], scores[0])
        if cid != -1
    ]
