"""
wikembed pipeline — chunks.jsonl → FAISS index + SQLite DB.

Two phases (kept separate so peak RAM stays low):
  Phase 1 — ingest:  read chunks.jsonl → insert into SQLite (embedded=0)
  Phase 2 — embed:   read pending chunks from SQLite → embed → add to FAISS

Resume: on re-run the ingest phase skips articles already in the DB,
        the embed phase skips chunks already marked embedded=1.
        A .done marker is written on successful completion.
"""
from __future__ import annotations

import gc
import json
import sys
import time
import threading
from pathlib import Path
from typing import Callable

from wikembed import db, embed as embed_mod, index as faiss_mod
from wikembed.models import infer_dim

_BAR = "━" * 51

_SKIP_SECTIONS = frozenset({
    "", "lead", "introduction", "overview",
    "see also", "notes", "references",
    "external links", "further reading", "bibliography",
})


def _prep_text(text: str, section: str, depth: int) -> str:
    """Prefix chunk text with its section name before embedding.

    Skipped for lead sections (depth=0) and generic section names that
    carry no discriminating signal.
    """
    sec = (section or "").strip()
    if depth == 0 or sec.lower() in _SKIP_SECTIONS:
        return text
    return f"{sec}\n\n{text}"


class EmbedPipeline:
    def __init__(
        self,
        chunks_path:   str | Path,
        output_dir:    str | Path | None = None,
        model_name:    str               = "BAAI/bge-small-en-v1.5",
        batch_size:    int               = 128,
        faiss_type:    str               = "auto",   # "auto"|"flat"|"ivf"|"ivfpq"|"hnsw"
        ivf_threshold: int               = 500_000,
        nprobe:        int               = 64,
        m_pq:          int               = 64,
        save_every:    int               = 1_024,
        cache_dir:     str | None        = None,
        tick_cb:       Callable | None   = None,
        tick_every:    int               = 500,
    ):
        self.chunks_path   = Path(chunks_path)
        self.model_name    = model_name
        self.batch_size    = batch_size
        self.faiss_type    = faiss_type
        self.ivf_threshold = ivf_threshold
        self.nprobe        = nprobe
        self.m_pq          = m_pq
        self.save_every    = save_every
        self.cache_dir     = cache_dir
        self.tick_cb       = tick_cb
        self.tick_every    = tick_every
        self.output_dir    = (
            Path(output_dir) if output_dir
            else self.chunks_path.parent
        )

        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    # ── Header / Summary ──────────────────────────────────────────────────────

    def _print_header(self, resuming: bool, pending: int) -> None:
        _gpu = embed_mod.gpu_info()
        print(f"\nwikembed v0.1.0")
        print(_BAR)
        print(f"Input       : {self.chunks_path.name}")
        print(f"Model       : {self.model_name}")
        print(f"Batch size  : {self.batch_size}")
        ft = self.faiss_type
        print(f"FAISS type  : {ft}"
              + (f"  ivf_threshold={self.ivf_threshold:,}" if ft in ("auto", "ivf") else "")
              + (f"  M={self.m_pq}" if ft == "ivfpq" else ""))
        if ft not in ("flat", "hnsw"):
            print(f"nprobe      : {self.nprobe}")
        print(f"Hardware    : {_gpu}")
        print(f"Output dir  : {self.output_dir}/")
        if resuming:
            print(f"Resuming    : {pending:,} chunks still pending")
        print(_BAR)

    def _print_summary(self, s: dict, elapsed: float) -> None:
        print(f"\n\nResults")
        print(_BAR)
        print(f"Articles    : {s['articles']:,}")
        print(f"Chunks      : {s['chunks']:,}")
        print(f"Embedded    : {s['embedded']:,}")
        print(f"FAISS vecs  : {s.get('faiss_total', 0):,}")
        print(f"Done in     : {elapsed:.1f}s")
        print(f"  index  → {self.output_dir / 'faiss.index'}")
        print(f"  db     → {self.output_dir / 'chunks.db'}")
        print(_BAR)

    # ── Phase 1: Ingest ───────────────────────────────────────────────────────

    def _ingest(self, con, source: str) -> int:
        """Load chunks.jsonl into SQLite. Returns number of new chunks inserted."""
        new_chunks = 0
        buffer: list[dict] = []
        current_path  = None
        current_title = None
        current_id    = None

        def _flush_article():
            nonlocal current_id
            if buffer and current_path is not None:
                if not db.article_exists(con, current_path):
                    current_id = db.insert_article(con, current_title, current_path, source)
                    db.insert_chunks(con, current_id, buffer)
                    con.commit()

        with open(self.chunks_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    continue

                path = chunk.get("path", "")

                if path != current_path:
                    _flush_article()
                    buffer        = []
                    current_path  = path
                    current_title = chunk.get("article", path)

                buffer.append(chunk)
                new_chunks += 1

        _flush_article()
        return new_chunks

    # ── Phase 2: Embed ────────────────────────────────────────────────────────

    def _embed(self, con, idx, idx_path: Path) -> tuple[int, object]:
        """Embed all pending chunks into FAISS. Returns (n_embedded, final_index)."""
        total_pending = db.pending_count(con)
        if total_pending == 0:
            print("  All chunks already embedded.", flush=True)
            return 0, idx

        # Index creation / training pre-pass (only needed when index is empty)
        ft = self.faiss_type
        use_ivf = (ft == "ivf" or (ft == "auto" and total_pending >= self.ivf_threshold))

        if idx.ntotal == 0:
            if ft == "hnsw":
                dim_val = infer_dim(self.model_name)
                idx = faiss_mod.make_hnsw(dim_val)

            elif ft == "ivfpq" or use_ivf:
                train_n = min(max(int(total_pending ** 0.5) * 39, 5_000), total_pending)
                label   = "IVFPQ" if ft == "ivfpq" else "IVFFlat"
                print(f"  Training {label} — fetching {train_n:,} samples…", flush=True)
                rows = con.execute(
                    "SELECT id, text, section, depth FROM chunks WHERE embedded=0 ORDER BY id LIMIT ?",
                    (train_n,),
                ).fetchall()
                train_ids  = [r[0] for r in rows]
                train_vecs = embed_mod.encode(
                    [_prep_text(r[1], r[2], r[3]) for r in rows],
                    self.model_name, self.cache_dir,
                )
                if ft == "ivfpq":
                    idx = faiss_mod.make_ivfpq(total_pending, train_vecs,
                                               m_pq=self.m_pq, nprobe=self.nprobe)
                else:
                    idx = faiss_mod.make_ivf(total_pending, train_vecs, nprobe=self.nprobe)
                faiss_mod.add_vectors(idx, train_ids, train_vecs)
                faiss_mod.save(idx, idx_path)
                db.mark_embedded(con, train_ids)
                del train_vecs, train_ids
                gc.collect()

        t0   = time.time()
        done = 0
        last_id = 0

        while not self._stop.is_set():
            rows = con.execute(
                "SELECT id, text, section, depth FROM chunks"
                " WHERE embedded=0 AND id > ? ORDER BY id LIMIT ?",
                (last_id, self.batch_size),
            ).fetchall()
            if not rows:
                break

            chunk_ids = [r[0] for r in rows]
            texts     = [_prep_text(r[1], r[2], r[3]) for r in rows]
            vecs      = embed_mod.encode(texts, self.model_name, self.cache_dir)

            faiss_mod.add_vectors(idx, chunk_ids, vecs)
            db.mark_embedded(con, chunk_ids)
            last_id = chunk_ids[-1]
            done   += len(chunk_ids)

            if done % self.save_every < self.batch_size:
                faiss_mod.save(idx, idx_path)
                gc.collect()

            if done % self.tick_every < self.batch_size or done >= total_pending:
                elapsed = time.time() - t0
                rate    = done / elapsed if elapsed > 0 else 0
                eta     = (total_pending - done) / rate if rate > 0 else 0
                eta_s   = f"{int(eta//3600)}h{int(eta%3600//60)}m{int(eta%60)}s"
                sys.stdout.write(
                    f"\r  embedded {done:,}/{total_pending:,}"
                    f"  {rate:.0f} chunks/s  ETA {eta_s}   "
                )
                sys.stdout.flush()
                if self.tick_cb:
                    self.tick_cb({
                        "phase": "embed",
                        "done": done,
                        "total": total_pending,
                        "rate": rate,
                        "eta": eta,
                    })

        sys.stdout.write("\n")
        faiss_mod.save(idx, idx_path)
        return done, idx

    # ── Main entry point ──────────────────────────────────────────────────────

    def run(self) -> dict:
        db_path   = self.output_dir / "chunks.db"
        idx_path  = self.output_dir / "faiss.index"
        done_path = self.output_dir / ".done"

        if done_path.exists():
            print(f"\nOutput already complete at {self.output_dir}")
            print(f"Delete {done_path} to re-run.")
            return {}

        self.output_dir.mkdir(parents=True, exist_ok=True)
        con = db.open_db(db_path)
        resuming = db.total_count(con) > 0

        # Phase 1 — ingest
        if not resuming:
            print("\nPhase 1 — ingesting chunks.jsonl into SQLite…", flush=True)
            if self.tick_cb:
                self.tick_cb({"phase": "ingest", "done": 0, "total": 1})
            n_new = self._ingest(con, str(self.chunks_path))
            print(f"  {n_new:,} chunks ingested.", flush=True)
        else:
            pending = db.pending_count(con)
            print(f"\nResuming — {pending:,} chunks still pending.", flush=True)

        pending = db.pending_count(con)
        dim     = infer_dim(self.model_name)
        idx     = faiss_mod.load_or_create(idx_path, dim=dim, nprobe=self.nprobe)

        self._print_header(resuming, pending)

        # Phase 2 — embed
        t0 = time.time()
        print("\nPhase 2 — embedding…", flush=True)
        n_embedded, idx = self._embed(con, idx, idx_path)

        if self._stop.is_set():
            print("\nStopped early — index is incomplete. Re-run to resume.", flush=True)
            con.close()
            return {}

        # Phase 3 — FTS
        print("\nPhase 3 — building FTS indexes…", flush=True)
        db.init_fts(con)
        print("  FTS ready.", flush=True)

        s = db.stats(con)
        s["faiss_total"] = idx.ntotal

        meta = {
            "model":          self.model_name,
            "faiss_type":     self.faiss_type,
            "section_prefix": True,
        }
        db.set_run_meta(con, meta)
        con.close()

        done_path.write_text(
            json.dumps({
                "completed":      time.strftime("%Y-%m-%dT%H:%M:%S"),
                "model":          self.model_name,
                "faiss_type":     self.faiss_type,
                "section_prefix": True,
                **s,
            }) + "\n"
        )

        self._print_summary(s, time.time() - t0)
        return s
