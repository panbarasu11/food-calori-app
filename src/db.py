"""SQLite database helpers for storing and summarizing confirmed meal entries."""

from __future__ import annotations

import math
import sqlite3
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS food_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    food_name TEXT NOT NULL,
    grams REAL NOT NULL,
    grams_low REAL,
    grams_high REAL,
    kcal REAL NOT NULL,
    carbs_g REAL NOT NULL,
    protein_g REAL NOT NULL,
    fat_g REAL NOT NULL,
    confidence REAL,
    calibrated INTEGER NOT NULL DEFAULT 0,
    measurement_source TEXT NOT NULL DEFAULT 'estimated',
    notes TEXT DEFAULT '',
    logged_at TEXT NOT NULL,
    log_date TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_food_logs_log_date ON food_logs (log_date);
"""


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path) -> None:
    """Initialize SQLite schema if it does not yet exist."""
    with _connect(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(food_logs)")}
        if "measurement_source" not in columns:
            conn.execute(
                "ALTER TABLE food_logs ADD COLUMN measurement_source TEXT NOT NULL DEFAULT 'estimated'"
            )
        conn.commit()


def _parse_timestamp(timestamp_str: str | None) -> tuple[str, str]:
    """Return (iso_timestamp, YYYY-MM-DD) from optional user-provided timestamp."""
    if not timestamp_str:
        now = datetime.now().astimezone()
        return now.isoformat(timespec="seconds"), now.date().isoformat()
    cleaned = timestamp_str.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError:
        # Fallback only if exact YYYY-MM-DD was provided
        if len(cleaned) != 10:
            raise
        d = date.fromisoformat(cleaned)
        dt = datetime(d.year, d.month, d.day, 12, 0, 0, tzinfo=timezone.utc)
    return dt.isoformat(timespec="seconds"), dt.date().isoformat()


def add_log(
    db_path: Path,
    food_name: str,
    grams: float,
    kcal: float,
    carbs_g: float,
    protein_g: float,
    fat_g: float,
    grams_low: float | None = None,
    grams_high: float | None = None,
    confidence: float | None = None,
    calibrated: bool = False,
    measurement_source: str = "estimated",
    notes: str = "",
    timestamp: str | None = None,
) -> dict[str, Any]:
    """Insert a confirmed meal entry and return the saved row dictionary."""
    if not isinstance(measurement_source, str):
        raise ValueError("measurement_source must be 'estimated' or 'measured'.")
    measurement_source = measurement_source.strip().lower()
    if measurement_source not in {"estimated", "measured"}:
        raise ValueError("measurement_source must be 'estimated' or 'measured'.")

    try:
        grams_value = float(grams)
        kcal_value = float(kcal)
        carbs_value = float(carbs_g)
        protein_value = float(protein_g)
        fat_value = float(fat_g)
        low_value = float(grams_low) if grams_low is not None else None
        high_value = float(grams_high) if grams_high is not None else None
        confidence_value = float(confidence) if confidence is not None else None
    except (TypeError, ValueError) as exc:
        raise ValueError("Meal measurements must be numeric.") from exc

    if not math.isfinite(grams_value) or grams_value <= 0:
        raise ValueError("grams must be a finite positive number.")
    for field_name, value in (
        ("kcal", kcal_value),
        ("carbs_g", carbs_value),
        ("protein_g", protein_value),
        ("fat_g", fat_value),
    ):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{field_name} must be finite and non-negative.")
    if (low_value is None) != (high_value is None):
        raise ValueError("grams_low and grams_high must be provided together.")
    if low_value is not None and high_value is not None:
        if (
            not math.isfinite(low_value)
            or not math.isfinite(high_value)
            or low_value < 0
            or low_value > grams_value
            or high_value < grams_value
        ):
            raise ValueError("Weight range must satisfy 0 <= grams_low <= grams <= grams_high.")
    if confidence_value is not None and (
        not math.isfinite(confidence_value) or not 0.0 <= confidence_value <= 1.0
    ):
        raise ValueError("confidence must be a finite value between 0 and 1.")

    init_db(db_path)
    logged_at, log_date = _parse_timestamp(timestamp)
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO food_logs (
                food_name, grams, grams_low, grams_high,
                kcal, carbs_g, protein_g, fat_g,
                confidence, calibrated, measurement_source, notes, logged_at, log_date
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                food_name,
                grams_value,
                low_value,
                high_value,
                kcal_value,
                carbs_value,
                protein_value,
                fat_value,
                confidence_value,
                1 if calibrated else 0,
                measurement_source,
                notes,
                logged_at,
                log_date,
            ),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM food_logs WHERE id = ?", (cur.lastrowid,)).fetchone()
        return _row_to_dict(row)


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    data["calibrated"] = bool(data["calibrated"])
    return data


def get_history(db_path: Path, date_str: str | None = None) -> list[dict[str, Any]]:
    """Return logged entries for a specific YYYY-MM-DD date, or recent entries if omitted."""
    init_db(db_path)
    with _connect(db_path) as conn:
        if date_str:
            date.fromisoformat(date_str)
            rows = conn.execute(
                "SELECT * FROM food_logs WHERE log_date = ? ORDER BY logged_at DESC, id DESC",
                (date_str,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM food_logs ORDER BY logged_at DESC, id DESC LIMIT 100"
            ).fetchall()
        return [_row_to_dict(r) for r in rows]


def get_summary(db_path: Path, date_str: str | None = None, days: int = 7) -> dict[str, Any]:
    """Return daily totals for `date_str` and a trailing `days`-day calorie/macro trend."""
    if days < 1:
        raise ValueError("days must be >= 1.")
    init_db(db_path)
    target_date = date.fromisoformat(date_str) if date_str else datetime.now().astimezone().date()
    start_date = target_date - timedelta(days=days - 1)

    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                log_date,
                COUNT(*) AS entries_count,
                COALESCE(SUM(grams), 0.0) AS total_grams,
                COALESCE(SUM(kcal), 0.0) AS total_kcal,
                COALESCE(SUM(carbs_g), 0.0) AS total_carbs_g,
                COALESCE(SUM(protein_g), 0.0) AS total_protein_g,
                COALESCE(SUM(fat_g), 0.0) AS total_fat_g
            FROM food_logs
            WHERE log_date BETWEEN ? AND ?
            GROUP BY log_date
            ORDER BY log_date ASC
            """,
            (start_date.isoformat(), target_date.isoformat()),
        ).fetchall()

    by_date = {row["log_date"]: dict(row) for row in rows}
    trend: list[dict[str, Any]] = []
    for offset in range(days):
        d = (start_date + timedelta(days=offset)).isoformat()
        rec = by_date.get(d)
        trend.append(
            {
                "date": d,
                "entries_count": int(rec["entries_count"]) if rec else 0,
                "grams": round(float(rec["total_grams"]), 1) if rec else 0.0,
                "kcal": round(float(rec["total_kcal"]), 1) if rec else 0.0,
                "carbs_g": round(float(rec["total_carbs_g"]), 1) if rec else 0.0,
                "protein_g": round(float(rec["total_protein_g"]), 1) if rec else 0.0,
                "fat_g": round(float(rec["total_fat_g"]), 1) if rec else 0.0,
            }
        )

    today_stats = trend[-1]
    return {
        "date": target_date.isoformat(),
        "totals": {
            "entries_count": today_stats["entries_count"],
            "grams": today_stats["grams"],
            "kcal": today_stats["kcal"],
            "carbs_g": today_stats["carbs_g"],
            "protein_g": today_stats["protein_g"],
            "fat_g": today_stats["fat_g"],
        },
        "trend_7d": trend,
    }


def delete_log(db_path: Path, log_id: int) -> bool:
    """Delete a log entry by ID. Returns True if a row was deleted."""
    init_db(db_path)
    with _connect(db_path) as conn:
        cur = conn.execute("DELETE FROM food_logs WHERE id = ?", (log_id,))
        conn.commit()
        return cur.rowcount > 0
