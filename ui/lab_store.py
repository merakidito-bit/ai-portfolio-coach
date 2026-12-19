"""Draft persistence seam for the Portfolio Lab.

Two functions wide, on purpose. `ui/portfolio_lab.py` calls
load_drafts() and save_drafts() and knows nothing else; swapping the
backend touches this file and no other. That was the plan when the
seam was written against session_state, and it held: moving to
SQLite changed these two functions and left portfolio_lab.py alone.

Session state is the WORKING copy; SQLite is the DURABLE copy.
Streamlit reruns the whole script on every interaction, so reading
the file each time would put a disk hit on every keystroke. Instead
the file is read once per session, on the first load, and written on
every save. Session state stays the single source of truth for the
running app -- which also means nothing downstream had to change.

Persistence is ON by default and turns itself off cleanly: set
PORTFOLIO_COACH_DB to an empty string and this falls back to exactly
the session-scoped behaviour it had before. That path is not
hypothetical -- it is what a deployed multi-user instance needs,
because a shared filesystem breaks the one-device-one-user
assumption that lets core/local_store.py skip accounts entirely.
"""

import streamlit as st

from core.local_store import StoreError, load, save

_DRAFTS_KEY = "lab_drafts"

# Set once the file has been read this session, so a genuinely
# empty store is not re-read on every rerun.
_LOADED_FLAG = "lab_drafts_loaded"

# Set once a write has failed, so the warning is shown once rather
# than on every rerun.
_WARNED_FLAG = "lab_drafts_write_warned"


def load_drafts() -> list:
    """Return the saved drafts, reading the store on first use.

    Returns:
        The drafts list. Empty when nothing is saved, persistence
        is off, or the store could not be read -- all three are
        the state the Lab already handles on a first run.
    """
    if not st.session_state.get(_LOADED_FLAG):
        stored = load(_DRAFTS_KEY)
        st.session_state[_DRAFTS_KEY] = (
            stored if isinstance(stored, list) else []
        )
        st.session_state[_LOADED_FLAG] = True
    return st.session_state.get(_DRAFTS_KEY, [])


def save_drafts(drafts: list) -> None:
    """Store the drafts list, in session and on disk.

    Args:
        drafts: The full drafts list to persist.

    Session state is updated FIRST and unconditionally, so a
    failing disk write never costs the user the draft they are
    looking at -- it costs them the durability, and they are told
    so rather than left to find out after closing the tab.
    """
    st.session_state[_DRAFTS_KEY] = drafts
    st.session_state[_LOADED_FLAG] = True
    try:
        save(_DRAFTS_KEY, drafts)
    except StoreError as exc:
        if not st.session_state.get(_WARNED_FLAG):
            st.warning(
                "Your drafts are saved for this session, but could "
                f"not be written to disk: {exc}"
            )
            st.session_state[_WARNED_FLAG] = True
