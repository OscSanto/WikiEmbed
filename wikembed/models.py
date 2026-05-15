from __future__ import annotations

# (hf_model_id, dim, size_mb, languages, description)
EMBED_MODELS: list[tuple] = [
    (
        "BAAI/bge-small-en-v1.5",
        384, 130, "English",
        "Small English model, good quality/size ratio. Recommended default.",
    ),
    (
        "BAAI/bge-base-en-v1.5",
        768, 430, "English",
        "Higher quality 768-dim output. Better recall, 4× larger than bge-small.",
    ),
    (
        "BAAI/bge-large-en-v1.5",
        1024, 1340, "English",
        "Highest quality English. Needs 8 GB+ VRAM for fast inference.",
    ),
    (
        "sentence-transformers/all-MiniLM-L6-v2",
        384, 90, "English",
        "Very small and fast. Lower semantic quality than bge.",
    ),
    (
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        384, 470, "50+ languages",
        "Multilingual, balanced quality/speed. Good for non-English ZIMs.",
    ),
    (
        "Snowflake/snowflake-arctic-embed-xs",
        384, 23, "English",
        "Smallest available (~23 MB). Best for minimal storage/RAM.",
    ),
    (
        "intfloat/multilingual-e5-small",
        384, 470, "100+ languages",
        "Strong multilingual. Good for Arabic, Chinese, etc. Wikipedia ZIMs.",
    ),
]

MODEL_IDS:  list[str]        = [m[0] for m in EMBED_MODELS]
MODEL_DIM:  dict[str, int]   = {m[0]: m[1] for m in EMBED_MODELS}
MODEL_INFO: dict[str, tuple] = {m[0]: m for m in EMBED_MODELS}

_FASTEMBED_SUPPORTED = {
    "BAAI/bge-small-en-v1.5",
    "BAAI/bge-base-en-v1.5",
    "BAAI/bge-large-en-v1.5",
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "Snowflake/snowflake-arctic-embed-xs",
    "intfloat/multilingual-e5-small",
}


def is_fastembed_native(model_id: str) -> bool:
    """True if fastembed has a pre-built ONNX for this model."""
    try:
        from fastembed import TextEmbedding
        supported = {m["model"] for m in TextEmbedding.list_supported_models()}
        return model_id in supported
    except Exception:
        return model_id in _FASTEMBED_SUPPORTED


def infer_dim(model_id: str) -> int:
    """Return known dimension or probe the model (slow, first call only)."""
    if model_id in MODEL_DIM:
        return MODEL_DIM[model_id]
    # Try fastembed registry
    try:
        from fastembed import TextEmbedding
        for m in TextEmbedding.list_supported_models():
            if m["model"] == model_id:
                return m["dim"]
    except Exception:
        pass
    # Probe by encoding one string
    from wikembed.embed import encode
    import numpy as np
    vec = encode(["probe"], model_id)
    return vec.shape[1]
