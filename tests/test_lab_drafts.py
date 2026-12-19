"""Tests for ui/lab_drafts.py (Portfolio Lab draft logic)."""

from tools.allocation import (
    get_model_portfolio,
    projection_weights_from_detailed,
)
from tools.projection import compute_projection_from_weights
from ui.lab_drafts import (
    MAX_DRAFTS,
    add_draft,
    build_custom_detailed,
    draft_comparison,
    make_draft,
    remove_draft,
)

BASE = get_model_portfolio("moderate")["detailed"]


def test_build_custom_detailed_preserves_totals():
    d = build_custom_detailed(BASE, satellite_share=50, long_share=50)
    equities = d["equity_core"] + d["equity_satellite"]
    bonds = d["bonds_long"] + d["bonds_short"]
    assert equities == BASE["equity_core"] + BASE["equity_satellite"]
    assert bonds == BASE["bonds_long"] + BASE["bonds_short"]
    assert d["cash"] == BASE["cash"]
    assert abs(sum(d.values()) - 100) < 1e-9


def test_build_custom_detailed_applies_shares():
    d = build_custom_detailed(BASE, satellite_share=50, long_share=0)
    equities = BASE["equity_core"] + BASE["equity_satellite"]
    assert d["equity_satellite"] == equities * 0.5
    assert d["bonds_long"] == 0
    assert d["bonds_short"] == BASE["bonds_long"] + BASE["bonds_short"]


def test_make_and_add_draft():
    d = build_custom_detailed(BASE, 40, 60)
    drafts = add_draft([], make_draft("m1", d, 10000, 10))
    assert len(drafts) == 1
    assert drafts[0]["detailed"]["equity_satellite"] > 0


def test_add_draft_dedupes_identical():
    d = build_custom_detailed(BASE, 40, 60)
    drafts = add_draft([], make_draft("m1", d, 10000, 10))
    drafts = add_draft(drafts, make_draft("m1b", d, 10000, 10))
    assert len(drafts) == 1


def test_add_draft_fifo_cap():
    drafts = []
    for year in range(MAX_DRAFTS + 3):
        d = build_custom_detailed(BASE, 0, 100)
        drafts = add_draft(
            drafts, make_draft(f"y{year}", d, 10000, year + 1)
        )
    assert len(drafts) == MAX_DRAFTS
    kept = {dr["years"] for dr in drafts}
    assert kept == set(range(4, MAX_DRAFTS + 4))


def test_remove_draft():
    d = build_custom_detailed(BASE, 0, 100)
    drafts = add_draft([], make_draft("a", d, 10000, 10))
    drafts = add_draft(drafts, make_draft("b", d, 10000, 20))
    drafts = remove_draft(drafts, 0)
    assert len(drafts) == 1
    assert drafts[0]["label"] == "b"


def test_comparison_matches_engine():
    d = build_custom_detailed(BASE, 50, 50)
    row = draft_comparison([make_draft("m", d, 10000, 10)])[0]
    weights = projection_weights_from_detailed(d)
    expected = compute_projection_from_weights(
        weights, 10000, 10
    )["final_values"]
    assert row["expected"] == expected["expected"]
    assert row["pessimistic"] == expected["pessimistic"]
    assert row["optimistic"] == expected["optimistic"]


def test_satellite_tilt_in_draft_widens_band():
    core = build_custom_detailed(BASE, 0, 50)
    sat = build_custom_detailed(BASE, 100, 50)
    rows = draft_comparison(
        [
            make_draft("core", core, 10000, 10),
            make_draft("sat", sat, 10000, 10),
        ]
    )
    assert rows[0]["expected"] == rows[1]["expected"]
    core_spread = rows[0]["optimistic"] - rows[0]["pessimistic"]
    sat_spread = rows[1]["optimistic"] - rows[1]["pessimistic"]
    assert sat_spread > core_spread
