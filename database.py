"""SQLite database setup and query helpers for the lead CRM."""

import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).parent / "leads.db"


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db() -> None:
    """Create tables if they don't exist."""
    conn = _connect()
    try:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS leads (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                company_name TEXT,
                website TEXT,
                description TEXT,
                industry TEXT,
                email TEXT,
                phone TEXT,
                linkedin_url TEXT,
                address TEXT,
                status TEXT DEFAULT 'new',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                lead_id INTEGER REFERENCES leads(id),
                content TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)
        conn.commit()
    finally:
        conn.close()


def lead_exists(company_name: str = "", website: str = "") -> bool:
    """Check if a lead already exists by company name or website URL."""
    conn = _connect()
    try:
        if website:
            row = conn.execute(
                "SELECT id FROM leads WHERE website = ?", (website.strip(),)
            ).fetchone()
            if row:
                return True
        if company_name:
            row = conn.execute(
                "SELECT id FROM leads WHERE LOWER(company_name) = LOWER(?)",
                (company_name.strip(),),
            ).fetchone()
            if row:
                return True
        return False
    finally:
        conn.close()


def insert_lead(data: dict) -> int | None:
    """Insert a new lead. Returns the new ID, or None if duplicate (by website URL).

    # DUPLICATE CHECK — skips insert if website URL already exists in the database.
    """
    conn = _connect()
    try:
        # DUPLICATE CHECK — by website URL or company name
        website = data.get("website", "").strip()
        if website:
            row = conn.execute(
                "SELECT id FROM leads WHERE website = ?", (website,)
            ).fetchone()
            if row:
                return None  # duplicate

        company_name = data.get("company_name", "").strip()
        if company_name:
            row = conn.execute(
                "SELECT id FROM leads WHERE LOWER(company_name) = LOWER(?)",
                (company_name,),
            ).fetchone()
            if row:
                return None  # duplicate

        columns = [k for k in data if k != "id" and k != "created_at"]
        placeholders = ", ".join("?" for _ in columns)
        col_names = ", ".join(columns)
        values = [data[k] for k in columns]

        cursor = conn.execute(
            f"INSERT INTO leads ({col_names}) VALUES ({placeholders})", values
        )
        conn.commit()
        return cursor.lastrowid
    finally:
        conn.close()


def get_leads(status: str | None = None) -> list[dict]:
    """Get all leads, optionally filtered by status."""
    conn = _connect()
    try:
        if status:
            rows = conn.execute(
                "SELECT * FROM leads WHERE status = ? ORDER BY created_at DESC",
                (status,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM leads ORDER BY created_at DESC"
            ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_lead(lead_id: int) -> dict | None:
    """Get a single lead with all its notes."""
    conn = _connect()
    try:
        row = conn.execute(
            "SELECT * FROM leads WHERE id = ?", (lead_id,)
        ).fetchone()
        if not row:
            return None

        lead = dict(row)
        notes = conn.execute(
            "SELECT * FROM notes WHERE lead_id = ? ORDER BY created_at DESC",
            (lead_id,),
        ).fetchall()
        lead["notes"] = [dict(n) for n in notes]
        return lead
    finally:
        conn.close()


def update_lead(lead_id: int, data: dict) -> bool:
    """Update lead fields. Returns True if the lead was found."""
    conn = _connect()
    try:
        fields = {k: v for k, v in data.items() if k not in ("id", "created_at")}
        if not fields:
            return False

        set_clause = ", ".join(f"{k} = ?" for k in fields)
        values = list(fields.values()) + [lead_id]

        cursor = conn.execute(
            f"UPDATE leads SET {set_clause} WHERE id = ?", values
        )
        conn.commit()
        return cursor.rowcount > 0
    finally:
        conn.close()


def delete_lead(lead_id: int) -> bool:
    """Delete a lead and all its notes. Returns True if the lead existed."""
    conn = _connect()
    try:
        conn.execute("DELETE FROM notes WHERE lead_id = ?", (lead_id,))
        cursor = conn.execute("DELETE FROM leads WHERE id = ?", (lead_id,))
        conn.commit()
        return cursor.rowcount > 0
    finally:
        conn.close()


def add_note(lead_id: int, content: str) -> int:
    """Add a note to a lead. Returns the note ID."""
    conn = _connect()
    try:
        cursor = conn.execute(
            "INSERT INTO notes (lead_id, content) VALUES (?, ?)",
            (lead_id, content),
        )
        conn.commit()
        return cursor.lastrowid
    finally:
        conn.close()
