"""
Embedding engine — fastembed (ONNX) with sentence-transformers fallback.

fastembed uses ONNX Runtime and auto-selects:
  CUDA → ROCm → DirectML → CPU
Models not in the fastembed registry fall back to sentence-transformers (PyTorch).
"""
from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

_lock        = threading.Lock()
_model_pools: dict[str, list] = {}
_pool_locks:  dict[str, threading.Semaphore] = {}
_backends:    dict[str, str] = {}   # model_id → "fastembed" | "sentence-transformers"

NUM_STREAMS = 4   # parallel CUDA streams; auto-reduced to 1 on CPU


def _detect_providers() -> list[str]:
    try:
        import onnxruntime as ort
        avail = ort.get_available_providers()
        for p in ("CUDAExecutionProvider", "ROCMExecutionProvider", "DmlExecutionProvider"):
            if p in avail:
                return [p, "CPUExecutionProvider"]
    except Exception:
        pass
    return ["CPUExecutionProvider"]


def gpu_available() -> bool:
    return _detect_providers()[0] != "CPUExecutionProvider"


def gpu_info() -> str:
    return {
        "CUDAExecutionProvider": "NVIDIA CUDA",
        "ROCMExecutionProvider": "AMD ROCm",
        "DmlExecutionProvider":  "AMD/Intel DirectML",
    }.get(_detect_providers()[0], "CPU only")


def _init_fastembed(model_name: str, cache_dir: str) -> list:
    from fastembed import TextEmbedding
    providers  = _detect_providers()
    n_streams  = NUM_STREAMS if gpu_available() else 1
    print(f"  Loading {n_streams}× {model_name!r} via fastembed ({gpu_info()})…", flush=True)
    try:
        pool = []
        for i in range(n_streams):
            m = TextEmbedding(model_name, cache_dir=cache_dir, providers=providers)
            if i == 0:
                list(m.embed(["warmup"]))
            pool.append(m)
    except Exception as e:
        if providers[0] != "CPUExecutionProvider":
            print(f"  [warn] GPU init failed ({e}); falling back to CPU.", flush=True)
            providers = ["CPUExecutionProvider"]
            pool = [TextEmbedding(model_name, cache_dir=cache_dir, providers=providers)]
            list(pool[0].embed(["warmup"]))
        else:
            raise
    print(f"  Model ready ({gpu_info()}, {len(pool)} streams).", flush=True)
    return pool


def _init_sentence_transformers(model_name: str, cache_dir: str) -> list:
    from sentence_transformers import SentenceTransformer
    device = "cuda" if gpu_available() else "cpu"
    print(f"  Loading {model_name!r} via sentence-transformers ({device})…", flush=True)
    m = SentenceTransformer(model_name, cache_folder=cache_dir, device=device)
    m.encode(["warmup"], show_progress_bar=False)
    print(f"  Model ready.", flush=True)
    return [m]


def _init_pool(model_name: str, cache_dir: str | None) -> None:
    if model_name in _model_pools:
        return
    cache = cache_dir or str(Path.home() / ".cache" / "wikembed")
    os.makedirs(cache, exist_ok=True)

    from wikembed.models import is_fastembed_native
    if is_fastembed_native(model_name):
        pool    = _init_fastembed(model_name, cache)
        backend = "fastembed"
    else:
        pool    = _init_sentence_transformers(model_name, cache)
        backend = "sentence-transformers"

    _model_pools[model_name] = pool
    _pool_locks[model_name]  = threading.Semaphore(len(pool))
    _backends[model_name]    = backend


def _l2_norm(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vecs / norms


def encode(
    texts:      list[str],
    model_name: str,
    cache_dir:  str | None = None,
) -> np.ndarray:
    """Encode texts → L2-normalised (N, dim) float32 array. Thread-safe."""
    with _lock:
        _init_pool(model_name, cache_dir)
        pool    = _model_pools[model_name]
        backend = _backends[model_name]
        model   = pool[0]

    if backend == "fastembed":
        vecs = np.array(list(model.embed(texts)), dtype=np.float32)
    else:
        vecs = model.encode(texts, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)

    return _l2_norm(vecs)


def encode_parallel(
    batches:    list[list[str]],
    model_name: str,
    cache_dir:  str | None = None,
) -> list[np.ndarray]:
    """Encode multiple batches in parallel using available CUDA streams."""
    with _lock:
        _init_pool(model_name, cache_dir)

    pool    = _model_pools[model_name]
    backend = _backends[model_name]
    n       = len(pool)
    locks   = [threading.Lock() for _ in range(n)]
    results = [None] * len(batches)

    def _process(batch_idx: int, texts: list[str]) -> tuple[int, np.ndarray]:
        mi = batch_idx % n
        with locks[mi]:
            m = pool[mi]
            if backend == "fastembed":
                vecs = np.array(list(m.embed(texts)), dtype=np.float32)
            else:
                vecs = m.encode(texts, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
        return batch_idx, _l2_norm(vecs)

    with ThreadPoolExecutor(max_workers=n) as ex:
        futures = [ex.submit(_process, i, b) for i, b in enumerate(batches)]
        for f in as_completed(futures):
            idx, vecs = f.result()
            results[idx] = vecs

    return results


def unload(model_name: str | None = None) -> None:
    """Release model(s) from memory."""
    with _lock:
        if model_name:
            _model_pools.pop(model_name, None)
            _pool_locks.pop(model_name, None)
            _backends.pop(model_name, None)
        else:
            _model_pools.clear()
            _pool_locks.clear()
            _backends.clear()
