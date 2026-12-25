"""SQLite storage for events, photos and their face encodings."""
import sqlite3
import os
import io
import re
from contextlib import contextmanager
from typing import List, Tuple, Optional
import numpy as np

DB_PATH = os.environ.get(
    "PHOTO_SORT_DB",
    os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "photos.db"),
)


def _ensure_dir(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)


def _slugify(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", name.strip().lower()).strip("-")
    return s or "event"


def init_db() -> None:
    _ensure_dir(DB_PATH)
    with get_conn() as conn:
        # WAL gives us concurrent readers + one writer (good for the typical
        # workload here: many client reads, occasional admin writes).
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS events (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                name        TEXT NOT NULL,
                slug        TEXT NOT NULL UNIQUE,
                created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS photos (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                event_id    INTEGER,
                filename    TEXT NOT NULL,
                stored_path TEXT NOT NULL UNIQUE,
                uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (event_id) REFERENCES events(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS face_encodings (
                id        INTEGER PRIMARY KEY AUTOINCREMENT,
                photo_id  INTEGER NOT NULL,
                encoding  BLOB NOT NULL,
                FOREIGN KEY (photo_id) REFERENCES photos(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_face_photo  ON face_encodings(photo_id);
            CREATE INDEX IF NOT EXISTS idx_photo_event ON photos(event_id);
            """
        )

        # Migration: older DB had photos without event_id
        cols = [r["name"] for r in conn.execute("PRAGMA table_info(photos)").fetchall()]
        if "event_id" not in cols:
            conn.execute("ALTER TABLE photos ADD COLUMN event_id INTEGER")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_photo_event ON photos(event_id)")

        conn.execute(
            "INSERT OR IGNORE INTO events (id, name, slug) VALUES (1, 'Default', 'default')"
        )
        conn.execute("UPDATE photos SET event_id = 1 WHERE event_id IS NULL")


@contextmanager
def get_conn():
    _ensure_dir(DB_PATH)
    # 5s busy timeout so concurrent writers wait briefly instead of erroring.
    conn = sqlite3.connect(DB_PATH, timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


# ---- Encoding (de)serialization -------------------------------------------
def encoding_to_blob(enc: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, enc.astype(np.float64), allow_pickle=False)
    return buf.getvalue()


def blob_to_encoding(blob: bytes) -> np.ndarray:
    return np.load(io.BytesIO(blob), allow_pickle=False)


# ---- Events ---------------------------------------------------------------
def create_event(name: str, slug: Optional[str] = None) -> int:
    slug = _slugify(slug or name)
    with get_conn() as conn:
        base = slug
        i = 2
        while conn.execute("SELECT 1 FROM events WHERE slug = ?", (slug,)).fetchone():
            slug = f"{base}-{i}"
            i += 1
        cur = conn.execute(
            "INSERT INTO events (name, slug) VALUES (?, ?)", (name.strip(), slug)
        )
        return cur.lastrowid


def list_events() -> List[sqlite3.Row]:
    with get_conn() as conn:
        return conn.execute(
            """
            SELECT e.id, e.name, e.slug, e.created_at,
                   COUNT(p.id) AS photo_count
            FROM events e
            LEFT JOIN photos p ON p.event_id = e.id
            GROUP BY e.id
            ORDER BY e.id DESC
            """
        ).fetchall()


def get_event(event_id: int):
    with get_conn() as conn:
        return conn.execute(
            "SELECT id, name, slug FROM events WHERE id = ?", (event_id,)
        ).fetchone()


def get_event_by_slug(slug: str):
    with get_conn() as conn:
        return conn.execute(
            "SELECT id, name, slug FROM events WHERE slug = ?", (slug,)
        ).fetchone()


def delete_event(event_id: int) -> List[str]:
    """Delete an event and all its photos. Returns stored file paths to unlink."""
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT stored_path FROM photos WHERE event_id = ?", (event_id,)
        ).fetchall()
        paths = [r["stored_path"] for r in rows]
        conn.execute("DELETE FROM events WHERE id = ?", (event_id,))
        return paths


# ---- Photos ---------------------------------------------------------------
def add_photo(
    event_id: int, filename: str, stored_path: str, encodings: List[np.ndarray]
) -> int:
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO photos (event_id, filename, stored_path) VALUES (?, ?, ?)",
            (event_id, filename, stored_path),
        )
        photo_id = cur.lastrowid
        for enc in encodings:
            conn.execute(
                "INSERT INTO face_encodings (photo_id, encoding) VALUES (?, ?)",
                (photo_id, encoding_to_blob(enc)),
            )
        return photo_id


def list_photos(event_id: Optional[int] = None) -> List[sqlite3.Row]:
    with get_conn() as conn:
        if event_id is None:
            return conn.execute(
                "SELECT id, event_id, filename, stored_path, uploaded_at "
                "FROM photos ORDER BY id DESC"
            ).fetchall()
        return conn.execute(
            "SELECT id, event_id, filename, stored_path, uploaded_at "
            "FROM photos WHERE event_id = ? ORDER BY id DESC",
            (event_id,),
        ).fetchall()


def get_photo(photo_id: int):
    with get_conn() as conn:
        return conn.execute(
            "SELECT id, event_id, filename, stored_path FROM photos WHERE id = ?",
            (photo_id,),
        ).fetchone()


def all_encodings(event_id: Optional[int] = None) -> List[Tuple[int, np.ndarray]]:
    """Return list of (photo_id, encoding). Optionally scoped to one event."""
    with get_conn() as conn:
        if event_id is None:
            rows = conn.execute(
                "SELECT photo_id, encoding FROM face_encodings"
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT fe.photo_id, fe.encoding
                FROM face_encodings fe
                JOIN photos p ON p.id = fe.photo_id
                WHERE p.event_id = ?
                """,
                (event_id,),
            ).fetchall()
    return [(r["photo_id"], blob_to_encoding(r["encoding"])) for r in rows]


def delete_photo(photo_id: int) -> Optional[str]:
    """Delete a photo row and its encodings; returns stored_path if found."""
    with get_conn() as conn:
        row = conn.execute(
            "SELECT stored_path FROM photos WHERE id = ?", (photo_id,)
        ).fetchone()
        if not row:
            return None
        conn.execute("DELETE FROM face_encodings WHERE photo_id = ?", (photo_id,))
        conn.execute("DELETE FROM photos WHERE id = ?", (photo_id,))
        return row["stored_path"]
