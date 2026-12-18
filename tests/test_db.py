"""Unit tests for SQLite meal logging, daily summary, and 7-day trend helpers."""

from pathlib import Path
import sqlite3

import pytest

from src.db import SCHEMA_SQL, add_log, delete_log, get_history, get_summary, init_db


def test_db_crud_and_summary(tmp_path: Path) -> None:
    db_path = tmp_path / "test_food.db"
    init_db(db_path)

    e1 = add_log(
        db_path=db_path,
        food_name="pizza",
        grams=180.0,
        kcal=478.8,
        carbs_g=59.4,
        protein_g=19.8,
        fat_g=18.0,
        confidence=0.91,
        calibrated=True,
        timestamp="2026-12-15T12:30:00",
    )
    e2 = add_log(
        db_path=db_path,
        food_name="caesar_salad",
        grams=120.0,
        kcal=204.0,
        carbs_g=9.0,
        protein_g=8.4,
        fat_g=15.6,
        confidence=0.84,
        calibrated=False,
        measurement_source="measured",
        timestamp="2026-12-15T19:00:00",
    )
    add_log(
        db_path=db_path,
        food_name="samosa",
        grams=100.0,
        kcal=262.0,
        carbs_g=24.0,
        protein_g=5.5,
        fat_g=16.0,
        timestamp="2026-12-14T16:00:00",
    )

    history = get_history(db_path, date_str="2026-12-15")
    assert len(history) == 2
    assert history[0]["id"] == e2["id"]
    assert history[0]["measurement_source"] == "measured"
    assert history[1]["calibrated"] is True
    assert history[1]["measurement_source"] == "estimated"

    summary = get_summary(db_path, date_str="2026-12-15", days=7)
    assert summary["totals"]["entries_count"] == 2
    assert summary["totals"]["kcal"] == 682.8
    assert len(summary["trend_7d"]) == 7
    assert summary["trend_7d"][-2]["kcal"] == 262.0
    assert summary["trend_7d"][-1]["kcal"] == 682.8

    assert delete_log(db_path, e1["id"]) is True
    assert delete_log(db_path, 999999) is False
    assert len(get_history(db_path, date_str="2026-12-15")) == 1

    with pytest.raises(ValueError):
        add_log(
            db_path=db_path,
            food_name="pizza",
            grams=100.0,
            kcal=266.0,
            carbs_g=33.0,
            protein_g=11.0,
            fat_g=10.0,
            timestamp="2026-12-15-garbage",
        )

    with pytest.raises(ValueError):
        get_summary(db_path, date_str="2026-12-15", days=0)

    with pytest.raises(ValueError):
        add_log(
            db_path=db_path,
            food_name="pizza",
            grams=100.0,
            kcal=266.0,
            carbs_g=33.0,
            protein_g=11.0,
            fat_g=10.0,
            measurement_source="unknown",
        )

    with pytest.raises(ValueError):
        add_log(
            db_path=db_path,
            food_name="pizza",
            grams=100.0,
            grams_low=110.0,
            grams_high=120.0,
            kcal=266.0,
            carbs_g=33.0,
            protein_g=11.0,
            fat_g=10.0,
        )


def test_init_db_migrates_existing_table_to_track_measurement_source(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_food.db"
    legacy_schema = SCHEMA_SQL.replace(
        "    measurement_source TEXT NOT NULL DEFAULT 'estimated',\n",
        "",
    )
    with sqlite3.connect(db_path) as conn:
        conn.executescript(legacy_schema)

    init_db(db_path)
    entry = add_log(
        db_path=db_path,
        food_name="pizza",
        grams=100.0,
        kcal=266.0,
        carbs_g=33.0,
        protein_g=11.0,
        fat_g=10.0,
    )

    assert entry["measurement_source"] == "estimated"
