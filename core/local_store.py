"""Durable key-value storage in a local SQLite file.

Sprint 1's review named the gap this closes: a user who closes the
tab loses everything, which is not an app. Drafts survived reruns
and nothing else.

Why SQLite and not a hosted database: **it deletes the identity
problem instead of solving it.** Persistence needs a stable
per-user key, and without one "persistent" data is either shared by
every visitor or lost anyway. A hosted store therefore needs
accounts, and a draft carries the user's AMOUNT -- a guessable
"workspace name" would hand someone's money figure to whoever
guesses it. A local file has exactly one user by construction: the
person at the machine. No account, no key, no network, and the
amount never leaves the device. That is not a workaround; it is the
same thing this app says everywhere else.

The trade is stated rather than hidden: no sync between devices,
and a deployed multi-user instance would need the hosted store and
the accounts after all (see the honest note on DB_PATH below).
`ui/lab_store.py` is the seam where that swap happens, and it is two
functions wide.

No Streamlit import here, on purpose. Storage is testable without a
Streamlit runtime, the same split `ui/lab_drafts.py` already uses.
"""

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

# Where the file lives. `data/` already holds the vector store and
# is already gitignored, so nothing new escapes into Git.
#
# ON by default, which is the opposite of every other optional in
# this project. Saving your own work to your own disk is what a
# local app is expected to do; making the user set an environment
# variable to get it would be a strange default. Set the variable
# to a path to move the file, or to an EMPTY string to turn
# persistence off and go back to session scope -- which is what a
# deployed multi-user instance should do, because there the
# filesystem is shared and volatile and "one device, one user" is
# no longer true.
DB_ENV_VAR = "PORTFOLIO_COACH_DB"
DEFAULT_DB_PATH = Path("data") / "coach.db"

# One key-value table, values as JSON text.
#
# Not one column per field, deliberately. A draft is a nested dict
# (five sub-buckets, amount, horizon) whose shape is already on the
# roadmap to change -- the cash 6-class split adds a sixth bucket.
# Normalising it would couple the database schema to
# ui/lab_drafts.py and buy a migration every time that file moves.
# Nothing is ever queried BY field either: the Lab loads all five
# drafts and saves all five. The cost is real and accepted -- no
# querying, no per-field indexes -- and the table is generic so the
# profile can move here later without a migration.
_SCHEMA = """
CREATE TABLE IF NOT EXISTS app_state (
    key        TEXT PRIMARY KEY,
    value      TEXT NOT NULL,
    updated_at TEXT NOT NULL
)
"""


class StoreError(Exception):
    """Storage was configured but could not be read or written."""


def db_path() -> Path | None:
    """Resolve where the store lives, or None if it is disabled.

    Returns:
        The database path, or None when PORTFOLIO_COACH_DB is set
        to an empty string (persistence off).

    An UNSET variable means "use the default": the common case is
    someone running the app for the first time, and they should
    get working persistence without reading a config guide. Only
    an explicit empty value turns it off.
    """
    raw = os.getenv(DB_ENV_VAR)
    if raw is None:
        return DEFAULT_DB_PATH
    raw = raw.strip()
    return Path(raw) if raw else None


def _connect(path: Path) -> sqlite3.Connection:
    """Open the store, creating the file and table if needed.

    A fresh connection per call, closed straight after. Streamlit
    reruns the script on its own threads and a sqlite3 connection
    is not safe to share across them; opening per call sidesteps
    that entirely, and these are single-row reads and writes on a
    local file, so the cost is not worth engineering around.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute(_SCHEMA)
    return conn


def load(key: str) -> object | None:
    """Read one stored value.

    Args:
        key: The row key, e.g. "lab_drafts".

    Returns:
        The decoded value, or None when persistence is off, the
        key was never written, or the stored row is unreadable.

    Never raises. A missing or corrupt store reads as "nothing
    saved yet", which is exactly the state the app already handles
    on every first run.
    """
    path = db_path()
    if path is None:
        return None
    try:
        conn = _connect(path)
        try:
            row = conn.execute(
                "SELECT value FROM app_state WHERE key = ?", (key,)
            ).fetchone()
        finally:
            conn.close()
    except sqlite3.Error:
        return None
    if row is None:
        return None
    try:
        return json.loads(row[0])
    except (json.JSONDecodeError, TypeError):
        # A row written by an older shape, or a truncated file.
        # Treated as absent rather than fatal: the user loses saved
        # drafts, not the app.
        return None


def save(key: str, value: object) -> None:
    """Write one value, replacing any previous one.

    Args:
        key: The row key.
        value: Any JSON-serialisable object.

    Raises:
        StoreError: persistence is configured but the write
            failed.

    This one DOES raise, unlike load(). A silent write failure is
    the worst outcome available here: the user is told their draft
    is saved, believes it, closes the tab, and it is gone. The
    caller is expected to catch this and say so.
    """
    path = db_path()
    if path is None:
        return
    try:
        payload = json.dumps(value)
    except (TypeError, ValueError) as exc:
        raise StoreError(f"Value for {key!r} is not JSON: {exc}")
    now = datetime.now(timezone.utc).isoformat()
    try:
        conn = _connect(path)
        try:
            conn.execute(
                "INSERT INTO app_state (key, value, updated_at) "
                "VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET "
                "value = excluded.value, "
                "updated_at = excluded.updated_at",
                (key, payload, now),
            )
            conn.commit()
        finally:
            conn.close()
    except (sqlite3.Error, OSError) as exc:
        raise StoreError(f"Could not write {key!r}: {exc}")
