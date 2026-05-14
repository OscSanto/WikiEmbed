from __future__ import annotations

import argparse
from pathlib import Path
from wikembed.pipeline import EmbedPipeline
from wikembed.models import MODEL_IDS


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="wikembed",
        description="wikembed — embed wikichunk chunks.jsonl into a FAISS index",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("chunks",          help="Path to chunks.jsonl (wikichunk output)")
    parser.add_argument("--model",         default="BAAI/bge-small-en-v1.5",
                        help=f"HuggingFace model ID. Presets: {', '.join(MODEL_IDS)}")
    parser.add_argument("--batch-size",    type=int, default=128,
                        help="Chunks per embedding call")
    parser.add_argument("--faiss-type",    default="auto",
                        choices=["auto", "flat", "ivf", "ivfpq", "hnsw"],
                        help="FAISS index type")
    parser.add_argument("--ivf-threshold", type=int, default=500_000,
                        help="Switch to IVFFlat above this many chunks (auto mode)")
    parser.add_argument("--nprobe",        type=int, default=64,
                        help="IVF cells probed per query (ivf/ivfpq only)")
    parser.add_argument("--m-pq",          type=int, default=64,
                        help="IVFPQ subquantizers M — must divide model dim (ivfpq only)")
    parser.add_argument("--save-every",    type=int, default=1024,
                        help="Checkpoint FAISS every N chunks")
    parser.add_argument("--out",           default=None,
                        help="Output directory (default: same directory as chunks.jsonl)")
    args = parser.parse_args()

    EmbedPipeline(
        chunks_path=Path(args.chunks),
        output_dir=args.out,
        model_name=args.model,
        batch_size=args.batch_size,
        faiss_type=args.faiss_type,
        ivf_threshold=args.ivf_threshold,
        nprobe=args.nprobe,
        m_pq=args.m_pq,
        save_every=args.save_every,
    ).run()


if __name__ == "__main__":
    main()
