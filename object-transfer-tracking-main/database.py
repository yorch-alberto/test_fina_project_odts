
import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DB_DIR = BASE_DIR / "database"
DB_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = DB_DIR / "object_tracking.db"


def get_connection():

    conn = sqlite3.connect(DB_PATH)

    conn.row_factory = sqlite3.Row

    conn.execute("PRAGMA foreign_keys = ON")

    return conn


def init_db():

    conn = get_connection()

    try:

        conn.executescript("""

        CREATE TABLE IF NOT EXISTS analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video_name TEXT NOT NULL,
            original_path TEXT,
            processed_path TEXT,
            result_path TEXT,
            frames INTEGER,
            fps REAL,
            duration_seconds REAL,
            processing_seconds REAL,
            status TEXT NOT NULL DEFAULT 'pending',
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS persons (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            analysis_id INTEGER NOT NULL,
            track_id INTEGER NOT NULL,
            first_seen REAL,
            last_seen REAL,

            UNIQUE(analysis_id, track_id),

            FOREIGN KEY (analysis_id)
                REFERENCES analyses(id)
                ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS objects (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            analysis_id INTEGER NOT NULL,
            track_id INTEGER NOT NULL,
            class_name TEXT NOT NULL,
            first_seen REAL,
            last_seen REAL,

            UNIQUE(analysis_id, track_id),

            FOREIGN KEY (analysis_id)
                REFERENCES analyses(id)
                ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS transfer_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            object_id INTEGER NOT NULL,
            from_person_id INTEGER,
            to_person_id INTEGER,
            event_type TEXT NOT NULL,
            timestamp REAL NOT NULL,
            confirmed_at REAL,

            FOREIGN KEY (object_id)
                REFERENCES objects(id)
                ON DELETE CASCADE,

            FOREIGN KEY (from_person_id)
                REFERENCES persons(id)
                ON DELETE SET NULL,

            FOREIGN KEY (to_person_id)
                REFERENCES persons(id)
                ON DELETE SET NULL
        );

        CREATE TABLE IF NOT EXISTS trajectories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            object_id INTEGER NOT NULL,
            holder_person_id INTEGER,
            frame INTEGER NOT NULL,
            timestamp REAL NOT NULL,
            center_x REAL,
            center_y REAL,
            x1 REAL,
            y1 REAL,
            x2 REAL,
            y2 REAL,
            confidence REAL,
            association_status TEXT,

            UNIQUE(object_id, frame),

            FOREIGN KEY (object_id)
                REFERENCES objects(id)
                ON DELETE CASCADE,

            FOREIGN KEY (holder_person_id)
                REFERENCES persons(id)
                ON DELETE SET NULL
        );

        CREATE INDEX IF NOT EXISTS idx_events_object
        ON transfer_events(object_id, timestamp);

        CREATE INDEX IF NOT EXISTS idx_trajectory_object
        ON trajectories(object_id, timestamp);

        """)

        conn.commit()

        print(f"Database initialized: {DB_PATH}")

    finally:

        conn.close()


if __name__ == "__main__":
    init_db()
