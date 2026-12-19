"""Shared Altair chart builders for Portfolio Coach.

The Portfolio Lab and the chat's tool-result renderer show the same
two pictures: the composition donut and the projection band. They
live here so both call sites draw an identical chart -- a label or
color tweak lands in one place instead of drifting between the two
views.

These builders are pure: they take plain data (a sub-bucket ->
weight mapping, or a projection series) and return an Altair chart.
They never touch Streamlit or session_state, so they can be unit
tested by compiling the spec.

Colour lives in .streamlit/config.toml, not here. The donut takes
chartCategoricalColors in SUBBUCKET_ORDER, so the palette and the
slice order are one decision made in one place. The band is the
exception below, and says why.
"""

import altair as alt
import pandas as pd

# The band draws ONE series, so it has no colour encoding, and a
# mark with no colour encoding never reads chartCategoricalColors --
# it takes Vega's default mark colour, which is blue. This is the
# one place the accent has to be repeated by hand; it must match
# primaryColor in .streamlit/config.toml.
ACCENT = "#6741D9"

# Donut geometry. LABEL_GAP is the whole story: labels are anchored
# by their INNER end (see composition_donut), so the gap between the
# ring and the nearest glyph is LABEL_GAP and nothing else. Label
# length does not enter the calculation, which is the point -- a
# centred label spends half its own width fighting the ring, and
# buying that clearance back with radius is what pushed the text
# into the far corners of the chart.
RING_INNER = 78
RING_OUTER = 130
LABEL_GAP = 14
LABEL_RADIUS = RING_OUTER + LABEL_GAP
LABEL_SIZE = 13
CHART_HEIGHT = 400

# Canonical slice order for every composition view: growth engine
# first, then the defensive sleeves, cash last.
SUBBUCKET_ORDER = (
    "equity_core",
    "equity_satellite",
    "bonds_long",
    "bonds_short",
    "cash",
)

# Display labels for the composition views.
SUBBUCKET_LABEL = {
    "equity_core": "equity core",
    "equity_satellite": "equity satellite",
    "bonds_long": "bonds long",
    "bonds_short": "bonds short",
    "cash": "cash (bank)",
}


def band_chart(series):
    """Layered band: pessimistic-optimistic area plus expected line.

    Args:
        series: The projection's year-by-year records, each with
            year, pessimistic, expected, and optimistic values.

    Returns:
        An Altair layered chart.
    """
    frame = pd.DataFrame(series)
    band = (
        alt.Chart(frame)
        .mark_area(opacity=0.18, color=ACCENT)
        .encode(
            x=alt.X("year:Q", title="Year"),
            y=alt.Y(
                "pessimistic:Q",
                title="Projected value (your currency)",
            ),
            y2="optimistic:Q",
        )
    )
    line = (
        alt.Chart(frame)
        .mark_line(color=ACCENT, strokeWidth=2)
        .encode(x="year:Q", y="expected:Q")
    )
    return band + line


def composition_donut(detailed):
    """Donut with outside "name + share" labels; slices in order.

    Labels sit just outside the ring and read outward: slices on
    the right half are left-aligned, slices on the left half are
    right-aligned, so every label starts at the ring and grows away
    from it. A centred label would spend half its own width running
    back over the arc.

    That split is done with two text layers over the SAME frame,
    blanking the labels that belong to the other half, rather than
    filtering. The theta stack is computed from the data Vega-Lite
    is given, so dropping rows would renumber the angles and move
    every remaining label. Blanking the text leaves the row in
    place with nothing drawn.

    Zero-weight sub-buckets are blanked the same way; the caller's
    composition table still lists every one, including any at 0%.
    The color legend is dropped because each slice names itself.

    Args:
        detailed: Sub-bucket -> weight (percent points).

    Returns:
        An Altair layered chart (arc plus labels).
    """
    labels_in_order = [
        SUBBUCKET_LABEL[k] for k in SUBBUCKET_ORDER
    ]
    frame = pd.DataFrame(
        [
            {
                "bucket": SUBBUCKET_LABEL[k],
                "percent": detailed[k],
                "order": i,
                "label": f"{SUBBUCKET_LABEL[k]} {detailed[k]:.0f}%",
            }
            for i, k in enumerate(SUBBUCKET_ORDER)
        ]
    )
    # Which half each slice's midpoint falls in, clockwise from 12
    # o'clock. Mirrors the stack Vega-Lite computes from the same
    # column and order.
    total = frame["percent"].sum() or 1
    middle = frame["percent"].cumsum() - frame["percent"] / 2
    on_right = (middle / total * 360) < 180
    shown = frame["percent"] > 0
    frame["label_right"] = frame["label"].where(on_right & shown, "")
    frame["label_left"] = frame["label"].where(~on_right & shown, "")
    base = alt.Chart(frame).encode(
        theta=alt.Theta("percent:Q", stack=True),
        order=alt.Order("order:Q"),
    )
    arc = base.mark_arc(
        innerRadius=RING_INNER, outerRadius=RING_OUTER
    ).encode(
        color=alt.Color(
            "bucket:N", sort=labels_in_order, legend=None
        ),
        tooltip=["bucket", "percent"],
    )
    text_right = base.mark_text(
        radius=LABEL_RADIUS, size=LABEL_SIZE, align="left"
    ).encode(text="label_right:N")
    text_left = base.mark_text(
        radius=LABEL_RADIUS, size=LABEL_SIZE, align="right"
    ).encode(text="label_left:N")
    return (arc + text_right + text_left).properties(
        height=CHART_HEIGHT
    )
