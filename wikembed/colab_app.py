"""
wikembed Colab UI — ipywidgets.
Handles the full pipeline: ZIM URL → wikichunk → wikembed → output.
Output is saved to Google Drive if mounted, otherwise to /content/.
A Download Index button lets you save chunks.db + faiss.index to your browser.
Call launch() in a Colab cell to display the UI.
"""
from __future__ import annotations

import gc
import json
import math
import os
import threading
import time
from pathlib import Path

import ipywidgets as W
from IPython.display import display

from wikembed.models import MODEL_IDS, MODEL_INFO


# ── Detect environment ────────────────────────────────────────────────────────

def _on_gdrive() -> bool:
    return os.path.exists("/content/drive/MyDrive")

def _default_output() -> str:
    if _on_gdrive():
        return "/content/drive/MyDrive/wikembed_output"
    return "/content/wikembed_output"

def _gpu_label() -> str:
    try:
        from wikembed.embed import gpu_info
        return gpu_info()
    except Exception:
        return "unknown"


# ── Style helpers ─────────────────────────────────────────────────────────────

def _section(title: str) -> W.HTML:
    return W.HTML(
        f"<div style='margin:12px 0 4px;font-weight:bold;"
        f"border-bottom:1px solid #ccc;padding-bottom:3px'>{title}</div>"
    )

def _label(txt: str, width: str = "200px") -> W.Label:
    return W.Label(txt, layout=W.Layout(width=width))

def _row(*widgets, gap: str = "8px") -> W.HBox:
    return W.HBox(list(widgets), layout=W.Layout(gap=gap, align_items="center"))


# ── Calculator ────────────────────────────────────────────────────────────────

def _render_calculator(
    n_chunks:      int,
    chars_total:   int,
    dim:           int,
    m_pq:          int,
    selected_type: str,
    is_exact:      bool,
) -> str:
    """Build the full HTML for the storage/RAM calculator section."""
    # Adjust M to nearest valid divisor of dim
    adj_m = m_pq
    while adj_m > 1 and dim % adj_m != 0:
        adj_m -= 1
    adj_m = max(1, adj_m)

    nlist   = max(4, min(int(math.sqrt(n_chunks)), 4096))
    M_hnsw  = 16

    vec      = n_chunks * dim * 4
    ids      = n_chunks * 8
    cents    = nlist * dim * 4
    graph    = n_chunks * M_hnsw * 2 * 4
    pq_codes = n_chunks * adj_m
    pq_cbook = adj_m * 256 * (dim // adj_m) * 4
    db_est   = int(chars_total * 2.2)

    sizes = {
        "flat":  vec + ids,
        "ivf":   vec + ids + cents,
        "ivfpq": pq_codes + ids + cents + pq_cbook,
        "hnsw":  vec + ids + graph,
    }
    flat_sz = sizes["flat"]

    def _fmt(b: int) -> str:
        if b >= 1e9: return f"{b/1e9:.2f} GB"
        if b >= 1e6: return f"{b/1e6:.0f} MB"
        return f"{b/1e3:.0f} KB"

    def _vs_flat(key: str) -> str:
        if key == "flat": return "—"
        r = sizes[key] / flat_sz
        if r < 0.98:
            return f"<span style='color:green;font-weight:bold'>{1/r:.1f}× smaller</span>"
        return f"<span style='color:#888'>{r:.2f}× larger</span>"

    source = ("<b>Exact</b> — from last wikichunk run"
              if is_exact else
              "<b>Estimate</b> — from ZIM file size (±40%)")
    m_note = (f" &nbsp;·&nbsp; <span style='color:orange'>M adjusted {m_pq}→{adj_m} "
              f"(must divide dim={dim})</span>" if adj_m != m_pq else "")

    header = (
        f"<div style='font-size:0.85em;margin-bottom:6px'>"
        f"Source: {source} &nbsp;·&nbsp; "
        f"<b>Chunks:</b> {n_chunks:,} &nbsp;·&nbsp; <b>dim:</b> {dim}"
        f"{m_note}</div>"
    )

    rows = [
        ("FlatIP",  "flat",  "100%",  "Slow — O(n)",  "None",   "#e8f4fd"),
        ("IVFFlat", "ivf",   "~97%",  "Fast",         "~39√n",  "#e8fdf0"),
        ("IVFPQ",   "ivfpq", "~85%",  "Fast",         "~39√n",  "#fdf8e8"),
        ("HNSW",    "hnsw",  "~98%",  "Very fast",    "None",   "#fde8f4"),
    ]

    th = "style='padding:5px 8px;text-align:left'"
    td = "style='padding:4px 8px;border:1px solid #ddd'"

    table = (
        "<table style='border-collapse:collapse;font-size:0.83em;width:100%'>"
        "<thead><tr style='background:#333;color:white'>"
        f"<th {th}>Index</th><th {th}>Storage/RAM</th><th {th}>vs FlatIP</th>"
        f"<th {th}>Recall</th><th {th}>Query time</th><th {th}>Training</th>"
        "</tr></thead><tbody>"
    )
    for name, key, recall, query, train, bg in rows:
        sel = "outline:2px solid #1a7a1a;font-weight:bold" if key == selected_type else ""
        table += (
            f"<tr style='background:{bg};{sel}'>"
            f"<td {td}><b>{name}</b></td>"
            f"<td {td}>{_fmt(sizes[key])}</td>"
            f"<td {td}>{_vs_flat(key)}</td>"
            f"<td {td}>{recall}</td>"
            f"<td {td}>{query}</td>"
            f"<td {td}>{train}</td>"
            "</tr>"
        )
    table += (
        f"<tr style='background:#f0f0f0'>"
        f"<td {td}><b>SQLite DB</b></td>"
        f"<td {td}>{_fmt(db_est)}</td>"
        f"<td {td} style='color:#888'>same for all</td>"
        f"<td {td} style='color:#888'>—</td>"
        f"<td {td} style='color:#888'>disk only</td>"
        f"<td {td} style='color:#888'>—</td>"
        "</tr></tbody></table>"
    )

    guide = """
<details style='font-size:0.82em;margin-top:8px'>
<summary style='cursor:pointer;color:#1a56db;font-weight:bold'>
  ℹ How to choose — pros, cons, when to use each index type
</summary>
<div style='margin-top:8px;line-height:1.7;border-left:3px solid #ddd;padding-left:10px'>

<b>FlatIP</b> — Brute-force inner-product search. Scans every vector per query.<br>
✓ Perfect 100% recall. No training. Zero configuration.<br>
✗ Slow at scale: 1M-chunk query ≈ 0.5 s CPU / 50 ms GPU.<br>
<i>Use when: corpus &lt; 500k chunks, or recall is non-negotiable.</i><br><br>

<b>IVFFlat</b> — Partitions vectors into √n clusters; queries scan only nprobe of them.<br>
✓ ~97% recall at nprobe=64. Same storage as Flat. 10–30× faster queries.<br>
✗ One-time training pass (~39√n vectors). Recall degrades if nprobe is too low.<br>
<i>Use when: 500k–10M chunks and you want speed with minimal accuracy loss.</i><br><br>

<b>IVFPQ</b> — IVFFlat + Product Quantisation. Compresses each vector from dim×4 B
to M bytes using learned sub-codebooks. M=64 → ~24× storage reduction.<br>
✓ Dramatic RAM savings (e.g. 1.5 GB → 90 MB). Only option on RAM-constrained devices.<br>
✗ 5–15% recall loss. M must divide dim (for dim=384 valid M: 8,12,16,24,32,48,64,96,128).<br>
<i>Use when: RAM is the bottleneck, e.g. Raspberry Pi or mobile devices.</i><br><br>

<b>HNSW</b> — Hierarchical Navigable Small World graph. Queries traverse graph edges in O(log n).<br>
✓ ~98% recall with no training. Very fast queries. Good for dynamic (growing) collections.<br>
✗ 10–15% more storage than Flat (vectors + graph edges). No GPU acceleration.<br>
<i>Use when: query latency is the top priority and RAM is available.</i>

</div>
</details>"""

    return header + table + guide


# ── Main UI ───────────────────────────────────────────────────────────────────

def launch() -> None:
    """Render the full wikembed pipeline UI in a Colab cell."""

    # ── Source ────────────────────────────────────────────────────────────────
    zim_url = W.Text(
        placeholder="https://dumps.wikimedia.org/kiwix/zim/wikipedia/wikipedia_en_medicine_maxi_2026-04.zim",
        layout=W.Layout(width="700px"),
    )
    zim_local = W.Text(
        value="/content/",
        description="Save ZIM to:",
        style={"description_width": "90px"},
        layout=W.Layout(width="500px"),
    )
    dl_btn      = W.Button(description="⬇ Download ZIM", button_style="info",
                           layout=W.Layout(width="160px"))
    dl_progress = W.FloatProgress(min=0, max=1, layout=W.Layout(width="500px", display="none"))
    dl_status   = W.HTML("")

    # ── Chunking ──────────────────────────────────────────────────────────────
    strategy    = W.Dropdown(options=["section", "flat", "paragraph"], value="section",
                             layout=W.Layout(width="160px"))
    chunk_size  = W.IntSlider(min=50, max=2000, step=50, value=500,
                              layout=W.Layout(width="400px"))
    overlap     = W.IntSlider(min=0, max=400, step=10, value=50,
                              layout=W.Layout(width="400px"))
    min_size    = W.IntSlider(min=5, max=200, step=5, value=50,
                              layout=W.Layout(width="400px"))
    keep_tables   = W.Checkbox(value=False, description="Keep tables")
    keep_captions = W.Checkbox(value=False, description="Keep captions")
    keep_infobox  = W.Checkbox(value=False, description="Keep infoboxes (grouped)")

    def _on_strategy(change):
        overlap.disabled = (change["new"] == "paragraph")
    strategy.observe(_on_strategy, names="value")

    # ── Embedding ─────────────────────────────────────────────────────────────
    model_preset = W.Dropdown(options=MODEL_IDS, value=MODEL_IDS[0],
                              layout=W.Layout(width="420px"))
    model_info   = W.HTML("")
    model_custom = W.Text(
        placeholder="Custom HuggingFace model ID (leave blank to use preset above)",
        layout=W.Layout(width="420px"),
    )

    def _update_model_info(change=None):
        mid  = model_preset.value
        info = MODEL_INFO.get(mid)
        if info:
            _, dim, mb, langs, desc = info
            model_info.value = (
                f"<span style='color:#555;font-size:0.88em'>"
                f"dim={dim} · {mb} MB · {langs} · {desc}</span>"
            )
        else:
            model_info.value = ""
    model_preset.observe(_update_model_info, names="value")
    _update_model_info()

    batch_size    = W.IntSlider(min=8, max=512, step=8, value=128,
                                layout=W.Layout(width="400px"))
    faiss_type    = W.RadioButtons(
        options=["auto", "flat", "ivf", "ivfpq", "hnsw"],
        value="auto",
        layout=W.Layout(width="200px"),
    )
    ivf_threshold = W.IntSlider(min=10_000, max=2_000_000, step=10_000, value=500_000,
                                layout=W.Layout(width="400px"))
    nprobe        = W.IntSlider(min=1, max=256, step=1, value=64,
                                layout=W.Layout(width="400px"))
    m_pq          = W.IntSlider(min=8, max=128, step=8, value=64,
                                layout=W.Layout(width="400px"))
    m_pq_row      = _row(_label("M (IVFPQ):"), m_pq)
    m_pq_row.layout.display = "none"
    save_every    = W.IntSlider(min=64, max=4096, step=64, value=1024,
                                layout=W.Layout(width="400px"))

    def _on_faiss_type(change):
        t = change["new"]
        ivf_threshold.disabled  = t in ("flat", "hnsw")
        nprobe.disabled         = t in ("flat", "hnsw")
        m_pq_row.layout.display = "" if t == "ivfpq" else "none"
    faiss_type.observe(_on_faiss_type, names="value")

    # ── Section 3.5 — Storage & RAM calculator ────────────────────────────────
    calc_out = W.HTML(
        "<span style='color:#888;font-size:0.85em'>"
        "Select a ZIM file to see storage estimates.</span>"
    )

    def _update_calculator(change=None):
        zim_str = zim_local.value.strip()
        if not zim_str:
            calc_out.value = (
                "<span style='color:#888;font-size:0.85em'>"
                "Select a ZIM file to see storage estimates.</span>"
            )
            return

        zim = Path(zim_str)

        # Get model dim from preset or custom field
        from wikembed.models import MODEL_INFO, infer_dim as _infer_dim
        mid  = model_custom.value.strip() or model_preset.value
        info = MODEL_INFO.get(mid)
        dim  = info[1] if info else 384

        # Try to get exact chunk count from the wikichunk .done file
        n_chunks    = None
        chars_total = None
        is_exact    = False
        outd_str    = output_dir.value.strip() if hasattr(output_dir, "value") else ""

        if outd_str and zim.stem:
            lbl = (f"paragraph_{chunk_size.value}"
                   if strategy.value == "paragraph"
                   else f"{strategy.value}_{chunk_size.value}_{overlap.value}")
            done_file = Path(outd_str) / zim.stem / lbl / "chunks" / ".done"
            if done_file.exists():
                try:
                    data        = json.loads(done_file.read_text())
                    n_chunks    = data.get("chunks_produced", 0)
                    chars_total = data.get("chars_total", 0)
                    is_exact    = True
                except Exception:
                    pass

        # Fall back to estimate from ZIM file size
        if n_chunks is None:
            if not zim.exists():
                calc_out.value = (
                    "<span style='color:#888;font-size:0.85em'>"
                    "ZIM not found — download it first to see estimates.</span>"
                )
                return
            try:
                from libzim import Archive as _ZimArchive
                _a       = _ZimArchive(str(zim))
                n_arts   = getattr(_a, "article_count", None) or (zim.stat().st_size // 8000)
            except Exception:
                n_arts   = zim.stat().st_size // 8000
            cs          = chunk_size.value
            n_chunks    = max(1, int(n_arts * 5000 / cs))
            chars_total = n_chunks * cs

        calc_out.value = _render_calculator(
            n_chunks=n_chunks,
            chars_total=chars_total,
            dim=dim,
            m_pq=m_pq.value,
            selected_type=faiss_type.value,
            is_exact=is_exact,
        )

    # Observe all widgets that affect the calculation
    for _w in (zim_local, strategy, chunk_size, overlap, model_preset, model_custom,
               faiss_type, m_pq):
        _w.observe(_update_calculator, names="value")

    gpu_label = W.HTML(
        f"<span style='color:#1a7a1a;font-weight:bold'>GPU: {_gpu_label()}</span>"
        if "CPU" not in _gpu_label()
        else f"<span style='color:#888'>Hardware: {_gpu_label()}</span>"
    )

    # ── Output ────────────────────────────────────────────────────────────────
    output_dir = W.Text(
        value=_default_output(),
        description="Output dir:",
        style={"description_width": "90px"},
        layout=W.Layout(width="600px"),
    )
    output_dir.observe(_update_calculator, names="value")

    gdrive_note = W.HTML(
        "<span style='color:#1a7a1a;font-size:0.88em'>✓ Google Drive mounted — "
        "output will persist after session ends.</span>"
        if _on_gdrive()
        else "<span style='color:#555;font-size:0.88em'>Google Drive not mounted — "
             "output will be saved to <code>/content/</code> and lost when the session ends. "
             "Run Cell 2 to mount Drive, or use the Download button after the run.</span>"
    )

    # ── Run controls ──────────────────────────────────────────────────────────
    run_btn       = W.Button(description="▶ Run Pipeline", button_style="success",
                             layout=W.Layout(width="180px"))
    stop_btn      = W.Button(description="■ Stop", button_style="danger",
                             layout=W.Layout(width="100px"), disabled=True)
    dl_index_btn  = W.Button(description="⬇ Download Index", button_style="info",
                             layout=W.Layout(width="160px"), disabled=True,
                             tooltip="Download chunks.db + faiss.index as a ZIP file")
    dl_index_status = W.HTML("")
    phase_label   = W.HTML("")
    phase_bar     = W.FloatProgress(min=0, max=1, bar_style="info",
                                    layout=W.Layout(width="600px", display="none"))
    detail_label  = W.HTML("")
    log_out       = W.Output(layout=W.Layout(
        border="1px solid #ddd", max_height="300px", overflow_y="auto",
        padding="6px", margin_top="6px",
    ))

    # ── ZIM URL observer — auto-fill local path and check if already exists ──────
    def _on_url_change(change):
        url = change["new"].strip()
        if not url:
            return
        fname = url.split("/")[-1]
        dest  = Path("/content") / fname
        zim_local.value = str(dest)
        if dest.exists():
            size_gb = dest.stat().st_size / 1e9
            dl_status.value = (
                f"<span style='color:#1a7a1a'>✓ Already downloaded "
                f"({size_gb:.2f} GB) — ready to use.</span>"
            )
            dl_progress.layout.display = ""
            dl_progress.value = 1
        else:
            dl_status.value = ""
            dl_progress.layout.display = "none"

    zim_url.observe(_on_url_change, names="value")

    # ── ZIM download logic ────────────────────────────────────────────────────
    def _do_download(_):
        url = zim_url.value.strip()
        if not url:
            dl_status.value = "<span style='color:red'>Paste a ZIM URL above.</span>"
            return

        fname = url.split("/")[-1]
        dest  = Path(zim_local.value.strip())
        if not str(dest).endswith(".zim"):
            dest = dest / fname
        dest.parent.mkdir(parents=True, exist_ok=True)
        zim_local.value = str(dest)

        # Already present — skip download
        if dest.exists():
            size_gb = dest.stat().st_size / 1e9
            dl_status.value = (
                f"<span style='color:#1a7a1a'>✓ Already downloaded "
                f"({size_gb:.2f} GB) — skipping download.</span>"
            )
            dl_progress.layout.display = ""
            dl_progress.value = 1
            return

        dl_btn.disabled            = True
        dl_progress.layout.display = ""
        dl_progress.value          = 0
        dl_status.value            = "Connecting…"

        def _run():
            tmp = None
            try:
                import requests
                r = requests.get(url, stream=True, timeout=30)
                r.raise_for_status()
                total = int(r.headers.get("content-length", 0))
                done  = 0
                tmp   = dest.with_suffix(".part")
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(65536):
                        if not chunk:
                            continue
                        f.write(chunk)
                        done += len(chunk)
                        if total:
                            dl_progress.value = done / total
                            dl_status.value   = f"{done/1e9:.2f} / {total/1e9:.2f} GB"
                tmp.rename(dest)
                dl_progress.value = 1
                dl_status.value   = (
                    f"<span style='color:#1a7a1a'>✓ Saved to {dest} "
                    f"({done/1e9:.2f} GB)</span>"
                )
            except Exception as e:
                dl_status.value = f"<span style='color:red'>Error: {e}</span>"
                if tmp is not None and tmp.exists():
                    tmp.unlink(missing_ok=True)
            finally:
                dl_btn.disabled = False

        threading.Thread(target=_run, daemon=True).start()

    dl_btn.on_click(_do_download)

    # ── Pipeline logic ────────────────────────────────────────────────────────
    _pipeline_ref: list = []
    _last_run_dir: list = []  # holds the Path of the most recent completed run

    def _run_label() -> str:
        """Encode chunking settings into a directory-safe label."""
        if strategy.value == "paragraph":
            return f"paragraph_{chunk_size.value}"
        return f"{strategy.value}_{chunk_size.value}_{overlap.value}"

    def _do_run(_):
        zim  = Path(zim_local.value.strip())
        outd = Path(output_dir.value.strip())

        if not zim.exists():
            with log_out:
                print(f"[error] ZIM not found: {zim}")
            return

        run_btn.disabled       = True
        stop_btn.disabled      = False
        dl_index_btn.disabled  = True
        dl_index_status.value  = ""
        phase_bar.layout.display = ""
        phase_bar.value        = 0
        log_out.clear_output()

        label       = _run_label()
        zim_run_dir = outd / zim.stem / label   # e.g. .../wikipedia_en_medicine/section_500_50/
        chunker_out = zim_run_dir / "chunks"    # wikichunk writes here (.done stays isolated)
        model       = model_custom.value.strip() or model_preset.value

        def _tick(info: dict):
            phase = info.get("phase", "")
            done  = info.get("done", 0)
            total = info.get("total", 1) or 1
            rate  = info.get("rate", 0)
            eta   = info.get("eta", 0)

            phase_label.value = (
                f"<b>Phase: {phase}</b> &nbsp; {done:,} / {total:,}"
            )
            phase_bar.value = min(done / total, 1.0)

            if rate > 0:
                eta_s = f"{int(eta//3600)}h{int(eta%3600//60)}m{int(eta%60)}s"
                detail_label.value = (
                    f"<span style='color:#555;font-size:0.9em'>"
                    f"{rate:.0f} chunks/s · ETA {eta_s}</span>"
                )

        def _run_pipeline():
            try:
                # Step 1 — chunk
                with log_out:
                    print(f"[wikichunk] Chunking {zim.name}  [{label}]…", flush=True)
                    phase_label.value = "<b>Phase: chunking</b>"

                from wikichunk.pipeline import WikiChunker
                wc = WikiChunker(
                    zim_path=zim,
                    strategy=strategy.value,
                    chunk_size=chunk_size.value,
                    chunk_overlap=overlap.value,
                    min_chunk_size=min_size.value,
                    keep_tables=keep_tables.value,
                    keep_captions=keep_captions.value,
                    keep_infobox=keep_infobox.value,
                    output_dir=chunker_out,
                    tick_cb=lambda s: _tick({
                        "phase": "chunking",
                        "done": s["articles_scanned"],
                        "total": s.get("total", s["articles_scanned"] + 1),
                    }),
                    tick_every=500,
                )
                wc.run()

                chunks_file = chunker_out / "chunks.jsonl"
                if not chunks_file.exists():
                    with log_out:
                        print("[error] chunks.jsonl not found after chunking.", flush=True)
                    return

                # Refresh calculator with exact chunk counts now that .done exists
                _update_calculator()

                # Step 2 — embed (output_dir is zim_run_dir, separate from chunker_out)
                with log_out:
                    print(f"\n[wikembed] Embedding {chunks_file.name}…", flush=True)

                from wikembed.pipeline import EmbedPipeline
                pipeline = EmbedPipeline(
                    chunks_path=chunks_file,
                    output_dir=zim_run_dir,
                    model_name=model,
                    batch_size=batch_size.value,
                    faiss_type=faiss_type.value,
                    ivf_threshold=ivf_threshold.value,
                    nprobe=nprobe.value,
                    m_pq=m_pq.value,
                    save_every=save_every.value,
                    tick_cb=_tick,
                    tick_every=batch_size.value * 4,
                )
                _pipeline_ref.clear()
                _pipeline_ref.append(pipeline)
                pipeline.run()

                phase_label.value   = "<b style='color:green'>✓ Complete</b>"
                phase_bar.value     = 1
                phase_bar.bar_style = "success"
                _last_run_dir.clear()
                _last_run_dir.append(zim_run_dir)
                dl_index_btn.disabled = False
                dl_index_status.value = (
                    f"<span style='color:#555;font-size:0.88em'>"
                    f"chunks.db + faiss.index ready at "
                    f"<code>{zim_run_dir}</code></span>"
                )
                with log_out:
                    print(f"\n✓ Done. Output at {zim_run_dir}", flush=True)

            except Exception as e:
                with log_out:
                    import traceback
                    print(f"[error] {e}")
                    traceback.print_exc()
                phase_label.value = f"<b style='color:red'>Error: {e}</b>"
            finally:
                run_btn.disabled  = False
                stop_btn.disabled = True
                gc.collect()

        threading.Thread(target=_run_pipeline, daemon=True).start()

    def _do_stop(_):
        if _pipeline_ref:
            _pipeline_ref[0].stop()
        stop_btn.disabled = True

    def _do_download_index(_):
        if not _last_run_dir:
            dl_index_status.value = "<span style='color:red'>No completed run found.</span>"
            return

        run_dir = _last_run_dir[0]
        zim_stem = Path(zim_local.value.strip()).stem
        zip_path = Path("/content") / f"{zim_stem}_{_run_label()}_index.zip"

        dl_index_btn.disabled = True
        dl_index_status.value = "<span style='color:#555;font-size:0.88em'>Zipping…</span>"

        def _do_zip():
            try:
                import zipfile
                with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                    for f in run_dir.iterdir():
                        if f.name != "chunks":   # skip chunker output subdir
                            zf.write(f, f.name)
                size_mb = zip_path.stat().st_size / 1e6
                dl_index_status.value = (
                    f"<span style='color:#555;font-size:0.88em'>"
                    f"ZIP ready ({size_mb:.1f} MB) — starting download…</span>"
                )
                from google.colab import files
                files.download(str(zip_path))
            except Exception as e:
                dl_index_status.value = (
                    f"<span style='color:red;font-size:0.88em'>Error: {e}</span>"
                )
            finally:
                dl_index_btn.disabled = False

        threading.Thread(target=_do_zip, daemon=True).start()

    run_btn.on_click(_do_run)
    stop_btn.on_click(_do_stop)
    dl_index_btn.on_click(_do_download_index)

    # ── Layout ────────────────────────────────────────────────────────────────
    ui = W.VBox([
        W.HTML("<h3 style='margin:0 0 8px'>wikembed — ZIM → FAISS pipeline</h3>"),

        _section("1 · ZIM Source"),
        _row(_label("Wikipedia dumps URL:"), zim_url),
        _row(_label(""), W.HTML(
            "<span style='color:#555;font-size:0.85em'>"
            "Example: https://dumps.wikimedia.org/kiwix/zim/wikipedia/wikipedia_en_medicine_maxi_2026-04.zim"
            "</span>"
        )),
        _row(zim_local, dl_btn),
        _row(_label(""), dl_progress),
        _row(_label(""), dl_status),

        _section("2 · Chunking  (wikichunk)"),
        _row(_label("Strategy:"), strategy),
        _row(_label("Chunk size:"), chunk_size),
        _row(_label("Overlap:"), overlap),
        _row(_label("Min chunk size:"), min_size),
        _row(keep_tables, keep_captions, keep_infobox),

        _section("3 · Embedding  (wikembed)"),
        _row(_label("Model preset:"), model_preset),
        _row(_label(""), model_info),
        _row(_label("Custom model:"), model_custom),
        _row(_label(""), W.HTML(
            "<span style='color:#555;font-size:0.85em'>"
            "Any HuggingFace sentence-transformers model ID. "
            "Non-fastembed models fall back to PyTorch.</span>"
        )),
        _row(_label("Batch size:"), batch_size),
        _row(_label("FAISS type:"), faiss_type),
        _row(_label("IVF threshold:"), ivf_threshold),
        _row(_label("nprobe:"), nprobe),
        m_pq_row,
        _row(_label("Save every N:"), save_every),
        _row(gpu_label),

        _section("3.5 · Storage & RAM Calculator"),
        _row(W.HTML(
            "<span style='color:#555;font-size:0.85em'>"
            "Updates automatically as you change ZIM, chunking, model, and index settings. "
            "Uses exact chunk counts after wikichunk runs, file-size estimates before.</span>"
        )),
        W.HBox([calc_out], layout=W.Layout(width="100%")),

        _section("4 · Output"),
        _row(output_dir),
        _row(gdrive_note),

        _section("5 · Run"),
        _row(run_btn, stop_btn),
        _row(_label(""), phase_label),
        _row(_label(""), phase_bar),
        _row(_label(""), detail_label),
        log_out,
        _section("6 · Download"),
        _row(dl_index_btn, dl_index_status),
        _row(W.HTML(
            "<span style='color:#555;font-size:0.85em'>"
            "Downloads <code>chunks.db</code> + <code>faiss.index</code> as a ZIP. "
            "Available after a successful run. "
            "Only needed if Google Drive is not mounted.</span>"
        )),
    ], layout=W.Layout(padding="16px", max_width="820px"))

    display(ui)
