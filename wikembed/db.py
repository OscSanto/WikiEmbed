"""SQLite helpers for wikembed."""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path


def open_db(db_path: Path) -> sqlite3.Connection:
    schema = Path(__file__).parent / "schema.sql"
    con = sqlite3.connect(str(db_path), check_same_thread=False)
    con.executescript(schema.read_text())
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=NORMAL")
    con.commit()
    return con


# ── Ingest ────────────────────────────────────────────────────────────────────

def article_exists(con: sqlite3.Connection, path: str) -> bool:
    return con.execute(
        "SELECT 1 FROM articles WHERE path = ?", (path,)
    ).fetchone() is not None


def insert_article(
    con:    sqlite3.Connection,
    title:  str,
    path:   str,
    source: str,
) -> int:
    cur = con.execute(
        "INSERT OR IGNORE INTO articles (title, path, source, indexed_at) VALUES (?, ?, ?, ?)",
        (title, path, source, time.time()),
    )
    if cur.lastrowid:
        return cur.lastrowid
    return con.execute("SELECT id FROM articles WHERE path = ?", (path,)).fetchone()[0]


def insert_chunks(con: sqlite3.Connection, article_id: int, chunks: list[dict]) -> None:
    con.executemany(
        "INSERT INTO chunks (article_id, section, depth, chunk_index, text, char_count, embedded) "
        "VALUES (?, ?, ?, ?, ?, ?, 0)",
        [
            (article_id, c["section"], c.get("depth", 0),
             c["chunk_index"], c["text"], c.get("char_count", len(c["text"])))
            for c in chunks
        ],
    )


# ── Embedding ─────────────────────────────────────────────────────────────────

def mark_embedded(con: sqlite3.Connection, chunk_ids: list[int]) -> None:
    con.executemany(
        "UPDATE chunks SET embedded = 1 WHERE id = ?",
        [(cid,) for cid in chunk_ids],
    )
    con.commit()


def pending_count(con: sqlite3.Connection) -> int:
    return con.execute("SELECT COUNT(*) FROM chunks WHERE embedded = 0").fetchone()[0]


def total_count(con: sqlite3.Connection) -> int:
    return con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]


# ── FTS ───────────────────────────────────────────────────────────────────────

def init_fts(con: sqlite3.Connection) -> None:
    """Build / incrementally update FTS5 indexes."""
    # Article title FTS
    try:
        con.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS articles_fts USING fts5(
                title, tokenize='porter unicode61'
            )
        """)
    except Exception:
        con.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS articles_fts USING fts5(
                title, tokenize='unicode61'
            )
        """)
    con.execute("""
        INSERT INTO articles_fts(rowid, title)
        SELECT id, title FROM articles
        WHERE id NOT IN (SELECT rowid FROM articles_fts)
    """)

    # Chunk text FTS (contentless)
    try:
        con.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                text, tokenize='porter unicode61', content=''
            )
        """)
    except Exception:
        con.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                text, tokenize='unicode61', content=''
            )
        """)

    row     = con.execute("SELECT value FROM fts_meta WHERE key='chunks_fts_last_id'").fetchone()
    last_id = int(row[0]) if row else 0
    new_rows = con.execute(
        "SELECT id, text FROM chunks WHERE id > ? ORDER BY id", (last_id,)
    ).fetchall()
    if new_rows:
        con.executemany(
            "INSERT INTO chunks_fts(rowid, text) VALUES (?, ?)",
            new_rows,
        )
        con.execute(
            "INSERT OR REPLACE INTO fts_meta(key, value) VALUES ('chunks_fts_last_id', ?)",
            (str(new_rows[-1][0]),),
        )
    con.commit()


# ── Retrieval ─────────────────────────────────────────────────────────────────

def get_chunk(con: sqlite3.Connection, chunk_id: int) -> dict | None:
    row = con.execute(
        """SELECT c.id, c.section, c.depth, c.chunk_index, c.text, c.char_count,
                  a.title, a.path
           FROM chunks c JOIN articles a ON c.article_id = a.id
           WHERE c.id = ?""",
        (chunk_id,),
    ).fetchone()
    if not row:
        return None
    return {
        "chunk_id":    row[0],
        "section":     row[1],
        "depth":       row[2],
        "chunk_index": row[3],
        "text":        row[4],
        "char_count":  row[5],
        "article":     row[6],
        "path":        row[7],
    }


def set_run_meta(con: sqlite3.Connection, meta: dict) -> None:
    """Persist key/value pairs to the run_meta table."""
    con.executemany(
        "INSERT OR REPLACE INTO run_meta (key, value) VALUES (?, ?)",
        [(k, str(v)) for k, v in meta.items()],
    )
    con.commit()


def get_run_meta(con: sqlite3.Connection) -> dict:
    """Return all run_meta entries as a dict."""
    rows = con.execute("SELECT key, value FROM run_meta").fetchall()
    return {r[0]: r[1] for r in rows}


def stats(con: sqlite3.Connection) -> dict:
    articles = con.execute("SELECT COUNT(*) FROM articles").fetchone()[0]
    chunks   = con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    embedded = con.execute("SELECT COUNT(*) FROM chunks WHERE embedded=1").fetchone()[0]
    return {"articles": articles, "chunks": chunks, "embedded": embedded}
