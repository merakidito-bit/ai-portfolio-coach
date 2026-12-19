"""Portfolio Lab: on-demand allocation editor + projection band.

The top-level split (equities / bonds / cash) is FIXED by the
profile's risk level (D3/D4): the user does not hand-edit the big
buckets. Within each bucket they set the composition by entering an
absolute portfolio percent for the satellite (thematic/single-stock)
sleeve and for the long-duration bond sleeve; the sibling sub-bucket
auto-fills so the fixed total can never break. A donut and a summary
table show the resulting mix, and the projection band responds.
Satellite widens the band without raising the expected line, because
concentration adds volatility, not expected return (D29 revised).

Layout is top-down: the fixed split, then the donut, then the
composition table, then the adjustment inputs. Streamlit runs the
script top-to-bottom, so the current input values are read from
session_state to draw the donut and table before the input widgets
are rendered below; editing an input reruns the page and the donut
and table update. Donut slices, legend, and table all share one
order.

The Lab calls the pure tools directly (D10). Every field carries a
click-through help ("?" icon); a glossary expander explains them
all. Drafts (up to MAX_DRAFTS) live in st.session_state via
lab_store; cross-session persistence is deferred.

Deferred (next session): an editable cash bank/money-market split,
which needs the projection engine extended to six classes.
"""

import pandas as pd
import streamlit as st

from tools.allocation import (
    get_model_portfolio,
    projection_weights_from_detailed,
)
from tools.profile import RISK_TOLERANCES
from tools.projection import compute_projection_from_weights
from tools.report import build_portfolio_workbook, report_filename
from ui.charts import band_chart, composition_donut
from ui.styles import section
from ui.lab_drafts import (
    MAX_DRAFTS,
    add_draft,
    build_custom_detailed,
    draft_comparison,
    make_draft,
    remove_draft,
)
from ui.lab_store import load_drafts, save_drafts

_DEFAULT_PRINCIPAL = 10000.0

# Canonical order shared by the donut slices, legend, and table.
# Reference-only assumption for the cash money-market sleeve. Not in
# the engine yet (the current model uses bank-deposit cash); shown in
# the assumptions table for education and ready for the future cash
# sub-split.
REFERENCE_CMA = {
    "cash_bills_mmf": {"return": 0.020, "volatility": 0.010},
}

# Click-through help ("?" icon) for each concept, with examples.
SUBBUCKET_HELP = {
    "equity_core": (
        "Broadly diversified equity: global or regional index "
        "funds/ETFs. Your main growth engine; aims for the market's "
        "return, not narrow bets. Examples: world/all-country ETF, "
        "total-market ETF, developed-markets ETF."
    ),
    "equity_satellite": (
        "Sector, thematic, factor, or single-stock tilts around the "
        "core. Same expected return as the market but more volatile "
        "(concentration risk). Best for advanced investors; small "
        "for intermediate. Examples: technology or AI-theme ETFs, "
        "factor ETFs, individual stocks."
    ),
    "bonds_long": (
        "Long / intermediate-term nominal bonds: more sensitive to "
        "interest-rate moves, with higher yield and bigger price "
        "swings than short bonds. Examples: 7-30y government bonds, "
        "longer-duration aggregate or investment-grade bond funds."
    ),
    "bonds_short": (
        "Short-term high-quality bonds: modest income with low "
        "price volatility; they sit between cash and long bonds. "
        "Examples: under-3y treasuries, short-duration bond ETFs."
    ),
    "cash": (
        "Retail cash in bank deposits/savings: highly liquid, low "
        "return, may lag inflation. A bills / money-market option "
        "(a bit more yield) can be added later as a sub-split."
    ),
    "cash_bills_mmf": (
        "Cash-like via very short-term government bills or money "
        "market funds: usually a little more yield than bank "
        "deposits with still-low volatility. Examples: T-bills, "
        "money market fund/ETF, broker cash sweep."
    ),
}

# Help shown on the long-duration input.
_LONG_INPUT_HELP = (
    "How much of the bonds sleeve is long-duration. Long bonds "
    "react more to rate moves (higher return and bigger swings); "
    "the rest becomes short-duration."
)

# Guidance shown under the satellite input, keyed to experience.
EXPERIENCE_SATELLITE_CAPTION = {
    "advanced": "Satellite tilts are optional; size them to your "
    "convictions.",
    "intermediate": "At your experience level, keep satellite small.",
    "beginner": "For beginners, core-only (satellite 0%) is a "
    "reasonable start.",
}

def _composition_table(detailed, top):
    """Parent/sub-bucket/percent summary table (image-4 style)."""
    rows = [
        {
            "bucket": "Equities",
            "sub-bucket": "equity core",
            "%": f"{detailed['equity_core']:.1f}%",
            "total": f"{top['equities']}%",
        },
        {
            "bucket": "",
            "sub-bucket": "equity satellite",
            "%": f"{detailed['equity_satellite']:.1f}%",
            "total": "",
        },
        {
            "bucket": "Bonds",
            "sub-bucket": "bonds long",
            "%": f"{detailed['bonds_long']:.1f}%",
            "total": f"{top['bonds']}%",
        },
        {
            "bucket": "",
            "sub-bucket": "bonds short",
            "%": f"{detailed['bonds_short']:.1f}%",
            "total": "",
        },
        {
            "bucket": "Cash",
            "sub-bucket": "cash (bank)",
            "%": f"{detailed['cash']:.1f}%",
            "total": f"{top['cash']}%",
        },
    ]
    return pd.DataFrame(rows)


def _cma_table(result):
    """Growth/volatility assumptions used, plus the MMF reference."""
    rows = [
        {
            "class": cls,
            "return": f"{info['return']:.2%}",
            "volatility": f"{info['volatility']:.2%}",
        }
        for cls, info in result["cma"].items()
    ]
    for cls, info in REFERENCE_CMA.items():
        rows.append(
            {
                "class": f"{cls} (reference)",
                "return": f"{info['return']:.2%}",
                "volatility": f"{info['volatility']:.2%}",
            }
        )
    return pd.DataFrame(rows)


def _assumptions_panel(result):
    """Assumptions, the CMA table, and sources beside the band."""
    with st.expander("Assumptions and sources"):
        st.markdown("**Growth and volatility assumptions used**")
        st.table(_cma_table(result))
        st.caption(
            "cash_bills_mmf is shown for reference; the current "
            "model uses bank-deposit cash. It becomes editable when "
            "the cash sub-split is enabled."
        )
        st.markdown("**Method**")
        for line in result["assumptions"]:
            st.markdown(f"- {line}")
        for src in result["sources"]:
            st.caption(src)


def _glossary():
    """A click-to-open explainer of every sub-bucket."""
    with st.expander("What do these mean?"):
        for key in (
            "equity_core",
            "equity_satellite",
            "bonds_long",
            "bonds_short",
            "cash",
            "cash_bills_mmf",
        ):
            st.markdown(f"**{key}** \u2014 {SUBBUCKET_HELP[key]}")


def _current_detailed(base_detailed):
    """Build the current allocation from the session-state inputs.

    Read before the input widgets are drawn so the donut and table
    (above the inputs) reflect the latest values.
    """
    equities = (
        base_detailed["equity_core"] + base_detailed["equity_satellite"]
    )
    bonds = base_detailed["bonds_long"] + base_detailed["bonds_short"]
    sat_abs = st.session_state.get(
        "lab_sat_abs", base_detailed["equity_satellite"]
    )
    long_abs = st.session_state.get(
        "lab_long_abs", base_detailed["bonds_long"]
    )
    sat_share = sat_abs / equities * 100 if equities else 0
    long_share = long_abs / bonds * 100 if bonds else 0
    return build_custom_detailed(base_detailed, sat_share, long_share)


def _composition_inputs(base_detailed):
    """Draw the absolute-percent entry fields; siblings auto-fill."""
    equities = (
        base_detailed["equity_core"] + base_detailed["equity_satellite"]
    )
    bonds = base_detailed["bonds_long"] + base_detailed["bonds_short"]
    col_e, col_b = st.columns(2)
    with col_e:
        satellite = st.number_input(
            f"Equity satellite (% of portfolio, of {equities}% "
            "equities)",
            min_value=0,
            max_value=int(equities),
            step=1,
            key="lab_sat_abs",
            help=SUBBUCKET_HELP["equity_satellite"],
        )
        st.caption(
            f"equity core auto-fills to {equities - satellite}%."
        )
    with col_b:
        long_bonds = st.number_input(
            f"Bonds long (% of portfolio, of {bonds}% bonds)",
            min_value=0,
            max_value=int(bonds),
            step=1,
            key="lab_long_abs",
            help=_LONG_INPUT_HELP,
        )
        st.caption(f"bonds short auto-fills to {bonds - long_bonds}%.")


_XLSX_MIME = (
    "application/vnd.openxmlformats-officedocument."
    "spreadsheetml.sheet"
)


def _paid_in_panel(result):
    """Separate money paid in from money the market added (D41).

    A monthly plan lifts the end value mostly by adding capital, so
    showing the end value alone would read as a better return. This
    puts what the investor pays in next to what growth adds, and
    names a negative pessimistic case as money lost rather than
    letting a big-looking end value hide it.
    """
    paid_in = result["total_contributed"]
    growth = result["growth"]
    # Three columns, not two, so this row lines up with the
    # scenario row above it and "Growth (expected)" sits directly
    # under "Expected". The sum then reads down the column: what
    # you pay in plus what growth adds IS the expected end value.
    # On two columns the two rows straddled each other and the
    # arithmetic was invisible.
    left, middle, _unused = st.columns(3)
    left.metric("You pay in", f"{paid_in:,.0f}")
    middle.metric(
        "Growth (expected)", f"{growth['expected']:,.0f}"
    )
    if growth["pessimistic"] < 0:
        st.caption(
            f"In the pessimistic case you would end with "
            f"{-growth['pessimistic']:,.0f} less than the "
            f"{paid_in:,.0f} you paid in. Investing more money "
            "does not make a weak market a strong one."
        )


def _downloadsection(
    detailed, principal, tier, monthly_contribution, months
):
    """Offer the current allocation as a two-sheet .xlsx download.

    Uses the same plan as the projection band above (D41), so the
    sheet the user tracks against and the chart they were shown
    always agree. The workbook is built on each rerun (small and
    fast), so the download always matches the current composition.
    """
    section("Download your plan")
    st.caption(
        "Take the .xlsx and build out the detail. The second sheet "
        "is a journal: log what you actually bought and why, so "
        "months from now you can see which decisions worked."
    )
    workbook_bytes = build_portfolio_workbook(
        detailed, principal, tier, monthly_contribution, months
    )
    st.download_button(
        "Download .xlsx (Portfolio + invest_journal)",
        data=workbook_bytes,
        file_name=report_filename(tier),
        mime=_XLSX_MIME,
        help="A Portfolio sheet (your plan, split by asset class) "
        "and an invest_journal sheet (a transaction log with "
        "BUY/SELL and reason dropdowns) to track your investing.",
    )


def render_portfolio_lab():
    """Render the Portfolio Lab panel. Call this from the app."""
    st.header("Portfolio Lab")
    profile = st.session_state.get("profile")
    if profile is None:
        st.info(
            "Complete onboarding first \u2014 the Lab uses your "
            "saved profile."
        )
        return

    derived = profile["risk_tolerance"]
    tiers = list(RISK_TOLERANCES)
    # Boxed into its own column. A dropdown with three options does
    # not need the full page width, and stretched to it the control
    # stopped looking like a control.
    picker, _rest = st.columns([2, 3])
    with picker:
        tier = st.selectbox(
            "Risk level (what-if)",
            tiers,
            index=tiers.index(derived),
            help="Explore a different level; your saved profile is "
            "unchanged.",
        )
    if tier != derived:
        st.caption(
            f"Exploring **{tier}** (your derived tier is {derived})."
        )

    base = get_model_portfolio(tier)
    base_detailed = base["detailed"]
    top = base["top_level"]

    # Seed / reset the entry fields BEFORE the input widgets exist.
    # A tier change or a pending reset both restore the tier
    # defaults here; Streamlit forbids writing a widget's key after
    # the widget is instantiated, so the Reset button only sets a
    # flag and reruns -- the actual restore happens on this line.
    if (
        st.session_state.get("lab_tier_seen") != tier
        or st.session_state.pop("lab_reset", False)
    ):
        st.session_state["lab_tier_seen"] = tier
        st.session_state["lab_sat_abs"] = base_detailed[
            "equity_satellite"
        ]
        st.session_state["lab_long_abs"] = base_detailed["bonds_long"]

    # Fixed top-level split.
    section("Fixed by your risk behaviour")
    st.caption(
        "The big split follows the risk behaviour your answers "
        "showed. Set the composition within each below."
    )
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Equities", f"{top['equities']}%")
    col_b.metric("Bonds", f"{top['bonds']}%")
    col_c.metric("Cash", f"{top['cash']}%", help=SUBBUCKET_HELP["cash"])

    # Current composition (from the inputs below) as a donut.
    detailed = _current_detailed(base_detailed)
    # Full width, no centring columns. The arc centres itself in the
    # view, and the outside labels need the room: boxed into 3/5 of
    # the page they had nowhere to go but back over the ring.
    st.altair_chart(composition_donut(detailed), use_container_width=True)

    # Composition section: table, then the adjustment inputs.
    section("Composition (adjustable)")
    st.caption(
        EXPERIENCE_SATELLITE_CAPTION.get(
            profile["experience_level"], ""
        )
    )
    st.table(_composition_table(detailed, top))
    _composition_inputs(base_detailed)
    if st.button("Reset to recommended"):
        st.session_state["lab_reset"] = True
        st.rerun()
    _glossary()

    # The plan (D41): an upfront amount, a monthly contribution, or
    # both. One set of inputs drives BOTH the export and the band,
    # so the sheet and the chart can never describe different plans.
    section("Your plan")
    st.caption(
        "Put in a lump sum, add a monthly amount, or both. Time in "
        "the market is what compounds, so set the years "
        "deliberately. The Projection band below shows what the "
        "plan does."
    )
    col_p, col_m, col_y = st.columns(3)
    with col_p:
        principal = st.number_input(
            "Invest now (your currency)",
            min_value=0.0,
            value=_DEFAULT_PRINCIPAL,
            step=1000.0,
            help="Money you put in today. Set 0 if you are only "
            "starting a monthly plan. Amounts are plain numbers "
            "in whatever currency you use; nothing is converted, "
            "so keep every figure in the same one.",
        )
    with col_m:
        monthly = st.number_input(
            "Monthly (your currency)",
            min_value=0.0,
            value=0.0,
            step=100.0,
            help="Added at the end of every month for the whole "
            "horizon. Set 0 for a one-off lump sum. Same currency "
            "as the amount on the left.",
        )
    with col_y:
        years = st.number_input(
            "Years",
            min_value=1,
            max_value=100,
            value=int(profile["horizon_years"]),
        )
    months = int(years) * 12
    if principal <= 0 and monthly <= 0:
        st.info("Enter an amount to invest now, a monthly amount, "
                "or both.")
        return

    # Download the current allocation as a two-sheet .xlsx. Placed
    # before the projection so short-term goals (which skip the
    # projection and return early below) can still export. Uses the
    # live edited composition; the same builder backs the chat tool.
    _downloadsection(
        detailed, float(principal), tier, float(monthly), months
    )

    section("Projection band")
    st.caption(
        "Your plan in three scenarios (pessimistic, expected, "
        "optimistic). The band is the range. The line is the "
        "expected path."
    )
    if profile["goal"] == "short_term":
        st.info(
            "Projections are not shown for short-term goals; this "
            "money should stay low-risk and liquid."
        )
        return

    weights = projection_weights_from_detailed(detailed)
    result = compute_projection_from_weights(
        weights,
        float(principal),
        int(years),
        label=tier,
        monthly_contribution=float(monthly),
    )
    st.altair_chart(
        band_chart(result["series"]), use_container_width=True
    )
    final = result["final_values"]
    col_1, col_2, col_3 = st.columns(3)
    col_1.metric("Pessimistic", f"{final['pessimistic']:,.0f}")
    col_2.metric("Expected", f"{final['expected']:,.0f}")
    col_3.metric("Optimistic", f"{final['optimistic']:,.0f}")
    _paid_in_panel(result)
    _assumptions_panel(result)

    st.divider()
    if st.button("Save this draft"):
        label = (
            f"{tier} \u00b7 sat{detailed['equity_satellite']:.0f}% "
            f"\u00b7 long{detailed['bonds_long']:.0f}% \u00b7 "
            f"{principal:,.0f} \u00b7 {years}y"
        )
        draft = make_draft(label, detailed, float(principal), int(years))
        save_drafts(add_draft(load_drafts(), draft))
    _render_drafts()


def _render_drafts():
    """List saved drafts under the button and compare them."""
    drafts = load_drafts()
    if not drafts:
        return
    section(f"Saved drafts ({len(drafts)}/{MAX_DRAFTS})")
    for index, draft in enumerate(drafts):
        row = st.columns([6, 1])
        row[0].write(draft["label"])
        if row[1].button("\u2715", key=f"lab_rm_{index}"):
            save_drafts(remove_draft(drafts, index))
            st.rerun()
    st.dataframe(
        pd.DataFrame(draft_comparison(drafts)),
        use_container_width=True,
    )
