"""
Database Connection and Transaction Management Module.
Provides thread-safe SQLite connection factories, context managers,
foreign key enforcement, and schema initialization.
"""
from pathlib import Path
import sqlite3
from typing import Optional, Generator
from contextlib import contextmanager

from src.config import PROJECT_ROOT

DEFAULT_DB_DIR = PROJECT_ROOT / "database"
DEFAULT_DB_PATH = DEFAULT_DB_DIR / "readmission.db"
SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


def get_db_connection(db_path: Optional[Path] = None) -> sqlite3.Connection:
    """
    Creates and returns an active SQLite database connection with:
    - Foreign key constraints enabled (PRAGMA foreign_keys = ON)
    - Row factory configured to sqlite3.Row for dict-like column access
    """
    db_file = Path(db_path or DEFAULT_DB_PATH)
    db_file.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(db_file), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def get_db_context(db_path: Optional[Path] = None) -> Generator[sqlite3.Connection, None, None]:
    """
    Context manager for atomic database transactions.
    Automatically commits on normal block termination,
    and rolls back changes if any exception is encountered.
    """
    conn = get_db_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# Convenient alias for context manager
DatabaseConnection = get_db_context


def init_db(db_path: Optional[Path] = None) -> Path:
    """
    Initializes the SQLite database schema from schema.sql.
    Idempotent operation (uses CREATE TABLE IF NOT EXISTS) with automatic column migrations.
    """
    target_path = Path(db_path or DEFAULT_DB_PATH)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    if not SCHEMA_PATH.exists():
        raise FileNotFoundError(f"Schema definition file not found at: {SCHEMA_PATH}")

    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        schema_sql = f.read()

    with get_db_context(target_path) as conn:
        conn.executescript(schema_sql)

        # Automatic schema migration for existing databases
        cursor = conn.cursor()

        # 1. Predictions migrations
        cursor.execute("PRAGMA table_info(predictions)")
        existing_pred_cols = {row["name"] for row in cursor.fetchall()}
        if "follow_up_date" not in existing_pred_cols:
            conn.execute("ALTER TABLE predictions ADD COLUMN follow_up_date TEXT DEFAULT NULL")
        if "follow_up_status" not in existing_pred_cols:
            conn.execute("ALTER TABLE predictions ADD COLUMN follow_up_status TEXT DEFAULT 'Scheduled'")
        if "follow_up_notes" not in existing_pred_cols:
            conn.execute("ALTER TABLE predictions ADD COLUMN follow_up_notes TEXT DEFAULT NULL")

        # 2. Patients migrations
        cursor.execute("PRAGMA table_info(patients)")
        existing_pat_cols = {row["name"] for row in cursor.fetchall()}
        if "blood_group" not in existing_pat_cols:
            conn.execute("ALTER TABLE patients ADD COLUMN blood_group TEXT DEFAULT 'Unknown'")
        if "address" not in existing_pat_cols:
            conn.execute("ALTER TABLE patients ADD COLUMN address TEXT DEFAULT NULL")
        if "password_hash" not in existing_pat_cols:
            conn.execute("ALTER TABLE patients ADD COLUMN password_hash TEXT DEFAULT NULL")
        if "salt" not in existing_pat_cols:
            conn.execute("ALTER TABLE patients ADD COLUMN salt TEXT DEFAULT NULL")

        # 3. Medical Admissions migrations (Vitals & Physical metrics)
        cursor.execute("PRAGMA table_info(medical_admissions)")
        existing_adm_cols = {row["name"] for row in cursor.fetchall()}
        admission_vitals = [
            ("blood_pressure_systolic", "INTEGER DEFAULT NULL"),
            ("blood_pressure_diastolic", "INTEGER DEFAULT NULL"),
            ("heart_rate", "INTEGER DEFAULT NULL"),
            ("oxygen_saturation", "REAL DEFAULT NULL"),
            ("temperature", "REAL DEFAULT NULL"),
            ("blood_sugar", "REAL DEFAULT NULL"),
            ("cholesterol", "REAL DEFAULT NULL"),
            ("height", "REAL DEFAULT NULL"),
            ("weight", "REAL DEFAULT NULL"),
            ("bmi", "REAL DEFAULT NULL"),
            ("medical_history_notes", "TEXT DEFAULT NULL"),
        ]
        for col_name, col_def in admission_vitals:
            if col_name not in existing_adm_cols:
                conn.execute(f"ALTER TABLE medical_admissions ADD COLUMN {col_name} {col_def}")

    return target_path
