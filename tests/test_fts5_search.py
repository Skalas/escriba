"""SQLite FTS5 index: migration, trigger sync, backfill and ranked search."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from escriba.app.database import Database, fts_match_expression, normalize_since


@pytest.fixture
def db(tmp_path: Path) -> Iterator[Database]:
    database = Database(tmp_path / "fts.db")
    yield database
    database.close()


def _fts_rows(db: Database) -> list[tuple]:
    return [
        tuple(r)
        for r in db._conn.execute(
            "SELECT rowid, text, session_id, segment_id FROM segments_fts ORDER BY rowid"
        ).fetchall()
    ]


def _session(db: Database, name: str, *texts: str, started_at: str | None = None) -> str:
    sid = db.create_session(name=name)
    db.add_segments(
        sid,
        [{"start": float(i), "end": float(i) + 0.5, "text": t, "speaker": "SPEAKER_00"} for i, t in enumerate(texts)],
    )
    if started_at:
        db._conn.execute("UPDATE sessions SET started_at = ? WHERE id = ?", (started_at, sid))
        db._conn.commit()
    return sid


def test_fts_table_and_triggers_created(db: Database) -> None:
    names = {
        row[0]
        for row in db._conn.execute(
            "SELECT name FROM sqlite_master WHERE name LIKE 'segments_fts%'"
        ).fetchall()
    }
    assert {"segments_fts", "segments_fts_ai", "segments_fts_ad", "segments_fts_au"} <= names
    ddl = db._conn.execute(
        "SELECT sql FROM sqlite_master WHERE name = 'segments_fts'"
    ).fetchone()[0]
    assert "remove_diacritics 2" in ddl


def test_migration_is_idempotent_on_reopen(tmp_path: Path) -> None:
    path = tmp_path / "reopen.db"
    first = Database(path)
    _session(first, "S", "hola mundo")
    first.close()
    second = Database(path)
    try:
        assert len(_fts_rows(second)) == 1
        assert second.search_fts("hola")[0]["text"] == "hola mundo"
    finally:
        second.close()


def test_triggers_sync_insert_update_delete(db: Database) -> None:
    sid = _session(db, "S", "alpha", "beta")
    seg_ids = [s["id"] for s in db.get_segments(sid)]
    assert [r[0] for r in _fts_rows(db)] == seg_ids
    assert all(r[2] == sid and r[3] == r[0] for r in _fts_rows(db))

    db._conn.execute("UPDATE segments SET text = 'gamma' WHERE id = ?", (seg_ids[0],))
    db._conn.commit()
    assert db.search_fts("alpha") == []
    assert db.search_fts("gamma")[0]["segment_id"] == seg_ids[0]

    db._conn.execute("DELETE FROM segments WHERE id = ?", (seg_ids[1],))
    db._conn.commit()
    assert [r[0] for r in _fts_rows(db)] == [seg_ids[0]]

    db.delete_session(sid)
    assert _fts_rows(db) == []


def test_split_session_moves_fts_rows_with_segments(db: Database) -> None:
    sid = _session(db, "S", "uno", "dos", "tres")
    db.stop_session(sid)
    tail = db.get_segments(sid)[1]["id"]
    new_id, _, _ = db.split_session(sid, tail)
    hit = db.search_fts("tres")[0]
    assert hit["session_id"] == new_id


def test_backfill_indexes_legacy_database(tmp_path: Path) -> None:
    path = tmp_path / "legacy.db"
    legacy = Database(path)
    sid = _session(legacy, "Legacy", "reunión heredada")
    legacy._conn.executescript(
        "DROP TRIGGER segments_fts_ai; DROP TRIGGER segments_fts_ad; "
        "DROP TRIGGER segments_fts_au; DROP TABLE segments_fts; "
        "UPDATE schema_version SET version = 6;"
    )
    legacy.close()

    upgraded = Database(path)
    try:
        hits = upgraded.search_fts("reunion")
        assert [h["session_id"] for h in hits] == [sid]
        rows_before = len(_fts_rows(upgraded))
    finally:
        upgraded.close()
    reopened = Database(path)
    try:
        assert len(_fts_rows(reopened)) == rows_before == 1
    finally:
        reopened.close()


def test_accent_insensitive_multi_term_spanish_search(db: Database) -> None:
    sid = _session(db, "Junta", "Tuvimos una reunión sobre la arquitectura del RFC", "otra cosa")
    hits = db.search_fts("reunion arquitectura")
    assert len(hits) == 1
    hit = hits[0]
    assert hit["session_id"] == sid
    assert hit["session_title"] == "Junta"
    assert hit["speaker"] == "SPEAKER_00"
    assert "**reunión**" in hit["snippet"] and "**arquitectura**" in hit["snippet"]
    assert set(hit) >= {"segment_id", "start_time", "started_at", "text", "snippet"}
    assert db.search_fts("REUNIÓN arquitectura")[0]["segment_id"] == hit["segment_id"]


def test_search_resolves_renamed_speaker(db: Database) -> None:
    sid = _session(db, "S", "presupuesto anual")
    db.set_speaker_labels(sid, {"SPEAKER_00": "Ana"})
    assert db.search_fts("presupuesto")[0]["speaker"] == "Ana"


def test_results_ranked_by_bm25(db: Database) -> None:
    _session(db, "A", "kubernetes cluster once mentioned among many other unrelated words here")
    best = _session(db, "B", "kubernetes kubernetes kubernetes")
    assert db.search_fts("kubernetes")[0]["session_id"] == best


@pytest.mark.parametrize(
    "query",
    ["foo-bar", "a:b", '"quoted"', 'unbalanced "quote', "OR", "AND NOT", "NEAR(x", "*", "-", "^", "col:val", "()"],
)
def test_special_characters_never_raise(db: Database, query: str) -> None:
    _session(db, "S", 'foo-bar a:b "quoted" col:val')
    db.search_fts(query)


def test_punctuation_queries_match_literal_text(db: Database) -> None:
    _session(db, "S", 'deploy foo-bar to a:b with "quoted" flag')
    assert db.search_fts("foo-bar")
    assert db.search_fts("a:b")
    assert db.search_fts('"quoted"')
    assert db.search_fts("-") == []


def test_fts_match_expression_quotes_every_term() -> None:
    assert fts_match_expression('foo-bar  "x" OR') == '"foo-bar" """x""" "OR"'
    assert fts_match_expression("  - * ") == ""


def test_since_and_session_filters(db: Database) -> None:
    old = _session(db, "Old", "roadmap review", started_at="2026-01-05T10:00:00+00:00")
    new = _session(db, "New", "roadmap review", started_at="2026-06-05T10:00:00+00:00")
    assert {h["session_id"] for h in db.search_fts("roadmap")} == {old, new}
    assert [h["session_id"] for h in db.search_fts("roadmap", since="2026-03-01")] == [new]
    assert [h["session_id"] for h in db.search_fts("roadmap", session_id=old)] == [old]
    with pytest.raises(ValueError, match="ISO-8601"):
        db.search_fts("roadmap", since="last tuesday")


def test_title_matches_included_when_no_segment_matched(db: Database) -> None:
    titled = _session(db, "Planeación trimestral", "nada relevante")
    both = _session(db, "Planeacion extra", "planeacion en el texto")
    hits = db.search_fts("planeacion")
    by_session = {h["session_id"]: h for h in hits}
    assert by_session[titled]["segment_id"] is None
    assert by_session[titled]["snippet"] == "Planeación trimestral"
    assert by_session[both]["segment_id"] is not None
    assert hits[0]["session_id"] == both
    assert len(hits) == 2


def test_limit_applies_to_combined_results(db: Database) -> None:
    for i in range(5):
        _session(db, f"needle title {i}", f"needle {i}")
    assert len(db.search_fts("needle", limit=3)) == 3
    assert db.search_fts("needle", limit=0) == []


def test_search_segments_legacy_api_still_works(db: Database) -> None:
    _session(db, "Acme sync", "100% done")
    assert db.search_segments("%")[0]["snippet"] == "100% done"
    assert db.search_segments("Acme")[0]["session_name"] == "Acme sync"


def test_normalize_since_converts_offsets_to_utc() -> None:
    assert normalize_since("2026-01-01T06:00:00-06:00") == "2026-01-01T12:00:00+00:00"
    assert normalize_since("2026-01-01") == "2026-01-01T00:00:00+00:00"
    assert normalize_since("  ") is None


def test_list_sessions_filtered_and_latest(db: Database) -> None:
    a = _session(db, "Reunión de diseño", "x", started_at="2026-01-01T00:00:00+00:00")
    b = _session(db, "Standup", "y", started_at="2026-02-01T00:00:00+00:00")
    db.set_session_status(b, "completed")
    assert db.get_latest_session()["id"] == b
    assert [s["id"] for s in db.list_sessions_filtered(query="reunion DISENO")] == [a]
    assert [s["id"] for s in db.list_sessions_filtered(since="2026-01-15")] == [b]
    assert [s["id"] for s in db.list_sessions_filtered(status="completed")] == [b]
    assert [s["id"] for s in db.list_sessions_filtered(limit=1)] == [b]
    assert db.list_sessions_filtered(limit=1)[0]["segment_count"] == 1


def test_create_completed_session_is_atomic(db: Database) -> None:
    with pytest.raises(sqlite3.Error):
        db.create_completed_session(
            "Bad",
            started_at="2026-01-01T00:00:00+00:00",
            stopped_at="2026-01-01T00:01:00+00:00",
            duration_seconds=60.0,
            segments=[
                {"start": 0.0, "end": 1.0, "text": "ok"},
                {"start": 1.0, "end": 2.0, "text": object()},
            ],
            source="cli_file",
        )
    assert db.list_sessions() == []
    assert _fts_rows(db) == []
