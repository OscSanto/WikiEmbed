-- wikembed database schema
-- FAISS vector ID == chunks.id (via IndexIDMap)

CREATE TABLE IF NOT EXISTS articles (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    title      TEXT    NOT NULL,
    path       TEXT    NOT NULL UNIQUE,   -- wikichunk article path
    source     TEXT    NOT NULL,          -- chunks.jsonl file this came from
    indexed_at REAL    NOT NULL           -- unix timestamp
);

CREATE INDEX IF NOT EXISTS idx_articles_path  ON articles(path);
CREATE INDEX IF NOT EXISTS idx_articles_title ON articles(title);

CREATE TABLE IF NOT EXISTS chunks (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    article_id  INTEGER NOT NULL REFERENCES articles(id),
    section     TEXT    NOT NULL,
    depth       INTEGER NOT NULL DEFAULT 0,
    chunk_index INTEGER NOT NULL,
    text        TEXT    NOT NULL,
    char_count  INTEGER NOT NULL DEFAULT 0,
    embedded    INTEGER NOT NULL DEFAULT 0   -- 0=pending, 1=done
);

CREATE INDEX IF NOT EXISTS idx_chunks_article  ON chunks(article_id);
CREATE INDEX IF NOT EXISTS idx_chunks_embedded ON chunks(embedded);

-- FTS5 incremental index state
CREATE TABLE IF NOT EXISTS fts_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- Run provenance
CREATE TABLE IF NOT EXISTS run_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
