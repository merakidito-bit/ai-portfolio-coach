"""Tests for ui/charts.py (shared Altair builders).

The builders are pure, so they are tested by compiling the Vega-Lite
spec and inspecting it -- no browser and no Streamlit needed. These
charts had no tests before they were shared by the Lab and the chat
tool renderer; now that one change lands in two views, the contract
is worth pinning down.
"""

from tools.allocation import get_model_portfolio
from tools.projection import compute_projection
from ui.charts import (
    SUBBUCKET_LABEL,
    SUBBUCKET_ORDER,
    band_chart,
    composition_donut,
)

MODERATE = get_model_portfolio("moderate")["detailed"]

# One sub-bucket at 0% (a core-only investor drops the satellite).
CORE_ONLY = {
    "equity_core": 60.0,
    "equity_satellite": 0.0,
    "bonds_long": 20.0,
    "bonds_short": 15.0,
    "cash": 5.0,
}


def _donut_rows(detailed):
    """Compile the donut and return its inline data rows."""
    spec = composition_donut(detailed).to_dict()
    return spec["datasets"][spec["data"]["name"]]


def test_labels_cover_every_subbucket():
    assert set(SUBBUCKET_LABEL) == set(SUBBUCKET_ORDER)


def test_donut_spec_compiles_with_three_layers():
    # Arc, then one text layer per half of the ring.
    spec = composition_donut(MODERATE).to_dict()
    assert len(spec["layer"]) == 3


def test_donut_rows_follow_canonical_order():
    rows = _donut_rows(MODERATE)
    assert [row["bucket"] for row in rows] == [
        SUBBUCKET_LABEL[k] for k in SUBBUCKET_ORDER
    ]


def test_donut_labels_carry_name_and_percent():
    rows = _donut_rows(MODERATE)
    by_bucket = {row["bucket"]: row["label"] for row in rows}
    assert by_bucket["equity core"] == "equity core 50%"


def test_donut_has_no_legend():
    # Each slice names itself, so a legend would duplicate it.
    spec = composition_donut(MODERATE).to_dict()
    arc = spec["layer"][0]
    assert arc["encoding"]["color"]["legend"] is None


def test_donut_hides_labels_for_zero_slices():
    # The row survives (the arc's stack is computed from it); the
    # label is blanked instead, so a 0% label cannot collide with a
    # neighbour and the remaining angles do not move.
    rows = _donut_rows(CORE_ONLY)
    zero = [r for r in rows if r["percent"] == 0]
    assert zero, "fixture must contain a 0% sub-bucket"
    for row in zero:
        assert row["label_right"] == ""
        assert row["label_left"] == ""


def test_donut_never_drops_a_row():
    # Filtering rows out would renumber the theta stack and move
    # every remaining label. Blanking must not shorten the data.
    assert len(_donut_rows(CORE_ONLY)) == len(SUBBUCKET_ORDER)


def test_donut_gives_each_visible_slice_exactly_one_label():
    # A slice belongs to one half. Both blank means it vanished;
    # both filled means it is drawn twice, in opposite directions.
    for row in _donut_rows(MODERATE):
        filled = [
            t for t in (row["label_right"], row["label_left"]) if t
        ]
        assert len(filled) == (1 if row["percent"] > 0 else 0)


def test_donut_labels_read_away_from_the_ring():
    # The clearance in ui/charts.py assumes labels are anchored by
    # their inner end. Centre-aligning them would spend half the
    # label's own width running back over the arc.
    spec = composition_donut(MODERATE).to_dict()
    right, left = spec["layer"][1], spec["layer"][2]
    assert right["mark"]["align"] == "left"
    assert left["mark"]["align"] == "right"
    assert right["encoding"]["text"]["field"] == "label_right"
    assert left["encoding"]["text"]["field"] == "label_left"


def test_donut_puts_each_label_on_its_own_side():
    # equity core starts at 12 o'clock and so is always on the
    # right; with moderate weights bonds short spans the left half.
    rows = {r["bucket"]: r for r in _donut_rows(MODERATE)}
    assert rows["equity core"]["label_right"]
    assert not rows["equity core"]["label_left"]
    assert rows["bonds short"]["label_left"]
    assert not rows["bonds short"]["label_right"]


def test_band_chart_spec_compiles_with_two_layers():
    result = compute_projection("moderate", 10000.0, 10)
    spec = band_chart(result["series"]).to_dict()
    assert len(spec["layer"]) == 2


def test_band_chart_encodes_the_pessimistic_optimistic_span():
    result = compute_projection("moderate", 10000.0, 10)
    spec = band_chart(result["series"]).to_dict()
    area = spec["layer"][0]
    assert area["encoding"]["y"]["field"] == "pessimistic"
    assert area["encoding"]["y2"]["field"] == "optimistic"
    line = spec["layer"][1]
    assert line["encoding"]["y"]["field"] == "expected"
