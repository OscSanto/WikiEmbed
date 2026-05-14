"""Streamlit UI for wikembed — local use."""
from __future__ import annotations

from pathlib import Path
import threading
import streamlit as st

from wikembed.models import MODEL_IDS, MODEL_INFO
from wikembed.embed import gpu_available, gpu_info

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(page_title="wikembed", page_icon="🧮", layout="wide")
st.title("🧮 wikembed")
st.caption("chunks.jsonl → FAISS index · companion to wikichunk")

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("Settings")

    # ── Embedding ─────────────────────────────────────────────────────────────
    st.subheader("Embedding")

    model_preset = st.selectbox("Model preset", options=MODEL_IDS, index=0)
    info = MODEL_INFO.get(model_preset)
    if info:
        _, dim, mb, langs, desc = info
        st.caption(f"dim={dim} · {mb} MB · {langs} · {desc}")

    model_custom = st.text_input(
        "Custom model (HuggingFace ID)",
        placeholder="Leave blank to use preset above",
        help=(
            "Any HuggingFace sentence-transformers model ID. "
            "Models in the fastembed registry run via ONNX (fast). "
            "Others fall back to PyTorch."
        ),
    )
    model_name = model_custom.strip() or model_preset

    batch_size = st.slider("Batch size", min_value=8, max_value=512, value=128, step=8,
                           help="Chunks embedded per call. Larger = faster on GPU; reduce if OOM.")

    st.divider()

    # ── FAISS ─────────────────────────────────────────────────────────────────
    st.subheader("FAISS Index")

    faiss_type = st.radio(
        "Index type",
        options=["auto", "flat", "ivf", "ivfpq", "hnsw"],
        index=0,
        horizontal=True,
        help=(
            "**auto** — FlatIP below threshold, IVFFlat above.\n\n"
            "**flat** — exact, no training. Best for <500k chunks.\n\n"
            "**ivf** — IVFFlat, ~97% recall, fast at scale. Requires training.\n\n"
            "**ivfpq** — IVF + product quantisation, tiny RAM footprint (~5–15% recall loss).\n\n"
            "**hnsw** — graph index, log(n) queries, ~98% recall, no training."
        ),
    )
    ivf_disabled  = faiss_type in ("flat", "hnsw")
    pq_enabled    = (faiss_type == "ivfpq")
    ivf_threshold = st.slider(
        "IVF threshold (chunks)", min_value=10_000, max_value=2_000_000,
        value=500_000, step=10_000, disabled=ivf_disabled,
        help="Switch from FlatIP to IVFFlat when total chunks exceeds this (auto mode only).",
    )
    nprobe = st.slider(
        "nprobe", min_value=1, max_value=256, value=64, step=1,
        disabled=ivf_disabled,
        help="IVF cells probed per query. Higher = more accurate, slower. ivf/ivfpq only.",
    )
    m_pq = st.slider(
        "M — IVFPQ subquantizers", min_value=8, max_value=128, value=64, step=8,
        disabled=not pq_enabled,
        help="Number of sub-codebooks. Must divide the model dimension. Lower M = smaller index, lower recall.",
    )
    if pq_enabled:
        st.caption("Valid M values for dim=384: 8, 12, 16, 24, 32, 48, 64, 96, 128")
    save_every = st.slider(
        "Save every N chunks", min_value=64, max_value=4096, value=1024, step=64,
        help="Checkpoint the FAISS index every N embeddings. Lower = safer on crash.",
    )

    st.divider()

    # ── Hardware ──────────────────────────────────────────────────────────────
    st.subheader("Hardware")
    _gpu = gpu_info()
    if gpu_available():
        st.success(f"GPU detected: {_gpu}")
    else:
        st.info(f"No GPU — CPU inference ({_gpu})")

    st.divider()
    st.markdown("**wikembed v0.1.0**")

# ── Input / output ────────────────────────────────────────────────────────────

chunks_path_str = st.text_input(
    "chunks.jsonl path",
    placeholder="/path/to/wikichunk_output/wikipedia_en_medicine_maxi_2026-04/chunks.jsonl",
    help="Output from wikichunk. Must contain JSON lines with 'text', 'path', 'article' fields.",
)

out_dir_str = st.text_input(
    "Output directory",
    value="",
    placeholder="Leave blank to save alongside chunks.jsonl",
    help="Where to write faiss.index and chunks.db.",
)

# ── Run ───────────────────────────────────────────────────────────────────────

st.divider()

if chunks_path_str:
    chunks_path = Path(chunks_path_str)
    if not chunks_path.exists():
        st.error(f"File not found: `{chunks_path_str}`")
        st.stop()

    out_dir = Path(out_dir_str) if out_dir_str.strip() else chunks_path.parent
    done_path = out_dir / ".done"

    if done_path.exists():
        st.success(f"Index already complete at `{out_dir}`. Delete `.done` to re-run.")
    else:
        col1, col2, col3 = st.columns([2, 2, 1])
        col1.metric("chunks.jsonl", chunks_path.name)
        col2.metric("Output dir", str(out_dir))
        col3.metric("Model", model_name.split("/")[-1])

        if st.button("▶ Run Embedding", type="primary"):
            from wikembed.pipeline import EmbedPipeline

            progress_bar = st.progress(0, text="Starting…")
            status_text  = st.empty()
            log_area     = st.empty()

            def _tick(info: dict) -> None:
                phase = info.get("phase", "embed")
                done  = info.get("done", 0)
                total = info.get("total", 1) or 1
                rate  = info.get("rate", 0)
                eta   = info.get("eta", 0)
                pct   = min(done / total, 1.0)
                progress_bar.progress(pct, text=f"{phase}: {done:,} / {total:,}")
                eta_s = f"{int(eta//60)}m {int(eta%60)}s" if eta > 60 else f"{int(eta)}s"
                status_text.caption(
                    f"{rate:.0f} chunks/s · ETA {eta_s}"
                    if rate > 0 else "Starting…"
                )

            try:
                pipeline = EmbedPipeline(
                    chunks_path=chunks_path,
                    output_dir=out_dir,
                    model_name=model_name,
                    batch_size=batch_size,
                    faiss_type=faiss_type,
                    ivf_threshold=ivf_threshold,
                    nprobe=nprobe,
                    m_pq=m_pq,
                    save_every=save_every,
                    tick_cb=_tick,
                )
                result = pipeline.run()
                progress_bar.progress(1.0, text="Done!")
                status_text.empty()
                if result:
                    st.success(
                        f"✓ {result['embedded']:,} chunks embedded from "
                        f"{result['articles']:,} articles · "
                        f"{result['faiss_total']:,} FAISS vectors"
                    )
                    st.code(
                        f"faiss.index → {out_dir}/faiss.index\n"
                        f"chunks.db   → {out_dir}/chunks.db"
                    )
            except Exception as e:
                st.error(f"Embedding failed: {e}")
else:
    st.info("Enter the path to a chunks.jsonl file above to get started.")
