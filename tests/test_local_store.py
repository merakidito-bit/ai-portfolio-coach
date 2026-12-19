"""Tests for core/local_store.py.

No Streamlit runtime needed: the storage layer is deliberately
Streamlit-free, the same split ui/lab_drafts.py already uses. Every
test writes to a real SQLite file in tmp_path -- mocking sqlite3
would test the mock, and the whole point of choosing SQLite was that
it can be verified for real rather than written blind against a
service.
"""

import json
import sqlite3

import pytest

from core import local_store
from core.local_store import StoreError, db_path, load, save

DRAFT = {
    "detailed": {
        "equity_core": 40.0,
        "equity_satellite": 10.0,
        "bonds_long": 20.0,
        "bonds_short": 20.0,
        "cash": 10.0,
    },
    "amount": 50000,
    "horizon_years": 10,
}


@pytest.fixture
def store(tmp_path, monkeypatch):
    """Point the store at a throwaway file."""
    path = tmp_path / "coach.db"
    monkeypatch.setenv(local_store.DB_ENV_VAR, str(path))
    return path


def test_default_path_when_unset(monkeypatch):
    """An unset variable means the default, not "off".

    The common case is someone running the app for the first time.
    They should get working persistence without reading a config
    guide, so only an explicit empty value disables it.
    """
    monkeypatch.delenv(local_store.DB_ENV_VAR, raising=False)
    assert db_path() == local_store.DEFAULT_DB_PATH


def test_empty_value_disables_persistence(monkeypatch):
    """The documented off switch, for a deployed instance."""
    monkeypatch.setenv(local_store.DB_ENV_VAR, "")
    assert db_path() is None


def test_whitespace_value_disables_persistence(monkeypatch):
    """A blank line in .env is an empty value, not a path."""
    monkeypatch.setenv(local_store.DB_ENV_VAR, "   ")
    assert db_path() is None


def test_explicit_path_is_used(monkeypatch, tmp_path):
    """A set path moves the file, it does not add to a default."""
    monkeypatch.setenv(local_store.DB_ENV_VAR, str(tmp_path / "x.db"))
    assert db_path() == tmp_path / "x.db"


def test_save_then_load_round_trip(store):
    """The actual feature: a draft survives, byte for byte."""
    save("lab_drafts", [DRAFT])
    assert load("lab_drafts") == [DRAFT]


def test_load_survives_the_process(store):
    """A second connection sees the first one's write.

    This is the Sprint 1 gap in one assertion: the file, not the
    session, is what holds the data.
    """
    save("lab_drafts", [DRAFT])
    assert store.exists()
    rows = sqlite3.connect(store).execute(
        "SELECT value FROM app_state WHERE key = 'lab_drafts'"
    ).fetchone()
    assert json.loads(rows[0]) == [DRAFT]


def test_save_creates_the_directory(tmp_path, monkeypatch):
    """A fresh clone has no data/ until ingest runs."""
    path = tmp_path / "nested" / "deeper" / "coach.db"
    monkeypatch.setenv(local_store.DB_ENV_VAR, str(path))
    save("lab_drafts", [DRAFT])
    assert path.exists()


def test_save_replaces_rather_than_appends(store):
    """MAX_DRAFTS caps the list; the row must follow it down."""
    save("lab_drafts", [DRAFT, DRAFT, DRAFT])
    save("lab_drafts", [DRAFT])
    assert load("lab_drafts") == [DRAFT]


def test_keys_do_not_collide(store):
    """The table is generic so the profile can move here later."""
    save("lab_drafts", [DRAFT])
    save("profile", {"risk": "conservative"})
    assert load("lab_drafts") == [DRAFT]
    assert load("profile") == {"risk": "conservative"}


def test_load_missing_key_is_none(store):
    """Nothing saved yet reads as nothing saved yet."""
    assert load("lab_drafts") is None


def test_load_returns_none_when_disabled(monkeypatch):
    """Off means off: no file is touched, nothing is returned."""
    monkeypatch.setenv(local_store.DB_ENV_VAR, "")
    assert load("lab_drafts") is None


def test_save_is_a_noop_when_disabled(monkeypatch, tmp_path):
    """Off must not quietly write somewhere anyway."""
    monkeypatch.setenv(local_store.DB_ENV_VAR, "")
    save("lab_drafts", [DRAFT])
    assert list(tmp_path.iterdir()) == []


def test_load_survives_a_corrupt_row(store):
    """A truncated or older-shaped value is absent, not fatal.

    The user loses saved drafts. They do not lose the app.
    """
    save("lab_drafts", [DRAFT])
    conn = sqlite3.connect(store)
    conn.execute(
        "UPDATE app_state SET value = '{not json' "
        "WHERE key = 'lab_drafts'"
    )
    conn.commit()
    conn.close()
    assert load("lab_drafts") is None


def test_load_survives_a_corrupt_file(tmp_path, monkeypatch):
    """A file that is not a database reads as empty."""
    path = tmp_path / "coach.db"
    path.write_bytes(b"this is not a sqlite file at all")
    monkeypatch.setenv(local_store.DB_ENV_VAR, str(path))
    assert load("lab_drafts") is None


def test_save_raises_on_unserialisable(store):
    """Fail loudly rather than write something unreadable."""
    with pytest.raises(StoreError):
        save("lab_drafts", {object()})


def test_save_raises_when_the_write_fails(tmp_path, monkeypatch):
    """A failed write MUST raise, unlike a failed read.

    load() returning None is honest -- "nothing saved yet" is a
    state the Lab already handles. A silent save failure is the
    worst outcome available: the user is told the draft is saved,
    believes it, closes the tab, and it is gone. The caller
    catches this and says so.
    """
    path = tmp_path / "coach.db"
    monkeypatch.setenv(local_store.DB_ENV_VAR, str(path))
    save("lab_drafts", [DRAFT])

    def _boom(*args, **kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(local_store, "_connect", _boom)
    with pytest.raises(StoreError):
        save("lab_drafts", [DRAFT])
