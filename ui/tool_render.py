"""Render tool results inline in the chat (Tools 1-4).

run_tool_conversation() returns an ordered list of {"name",
"result"} for every tool the model called this turn. The model
describes what the numbers mean in a sentence or two; this module
draws the numbers themselves -- the same donut and band the
Portfolio Lab shows (via ui/charts.py), plus the .xlsx download
button. So the chat gains the Lab's visuals without the model ever
having to render a table in text.

The results are stored on the assistant message and re-rendered on
every Streamlit rerun, so each widget needs a key that is stable
across reruns but unique across messages: callers pass a key_prefix
(the message index) and the renderer appends the tool's position.

Unknown tool names are skipped rather than raised on: an
unregistered name is a bug the tool layer already fails loudly on
(UnknownToolError), and the chat should not crash mid-render for a
display gap.
"""

import streamlit as st

from ui.charts import band_chart, composition_donut

# Same MIME as the Lab's download button (one workbook, two paths).
XLSX_MIME = (
    "application/vnd.openxmlformats-officedocument."
    "spreadsheetml.sheet"
)


def _render_error(result: dict) -> bool:
    """Show a tool's error/skip note. True if one was rendered.

    Errors are surfaced quietly: the model has already explained
    the situation in prose, so this is a small confirmation for the
    user, not an alarm.
    """
    if "error" in result:
        st.caption(f"Tool failed: {result['error']}")
        return True
    if "skipped" in result:
        st.caption(f"Skipped: {result['skipped']}")
        return True
    return False


def _render_portfolio(result: dict, key: str) -> None:
    """Donut of the model portfolio for the saved tier."""
    tier = result.get("risk_tolerance", "your")
    st.caption(f"Model portfolio — {tier}")
    st.altair_chart(
        composition_donut(result["detailed"]),
        use_container_width=True,
    )
    top = result.get("top_level")
    if top:
        st.caption(
            f"Equities {top['equities']}% · Bonds {top['bonds']}% "
            f"· Cash {top['cash']}%"
        )


def _plan_caption(result: dict) -> str:
    """Describe the projected plan in one line (D41)."""
    monthly = result.get("monthly_contribution", 0)
    principal = result["principal"]
    years = result["years"]
    if monthly <= 0:
        plan = f"{principal:,.0f} now"
    elif principal <= 0:
        plan = f"{monthly:,.0f}/month"
    else:
        plan = f"{principal:,.0f} now + {monthly:,.0f}/month"
    return (
        f"Projection — {result['risk_tolerance']}, "
        f"{plan} over {years}y"
    )


def _render_projection(result: dict, key: str) -> None:
    """Projection band, the three end values, and what was paid in.

    The paid-in figure sits next to the end values on purpose: a
    monthly plan raises the end value mostly by adding capital, and
    showing the end value alone would read as a better return (D41).
    """
    st.caption(_plan_caption(result))
    st.altair_chart(
        band_chart(result["series"]), use_container_width=True
    )
    final = result["final_values"]
    low, mid, high = st.columns(3)
    low.metric("Pessimistic", f"{final['pessimistic']:,.0f}")
    mid.metric("Expected", f"{final['expected']:,.0f}")
    high.metric("Optimistic", f"{final['optimistic']:,.0f}")

    paid_in = result.get("total_contributed")
    growth = result.get("growth")
    if paid_in is None or growth is None:
        return
    st.caption(
        f"You pay in {paid_in:,.0f} · growth adds "
        f"{growth['expected']:,.0f} in the expected case."
    )
    if growth["pessimistic"] < 0:
        st.caption(
            f"Pessimistic case ends {-growth['pessimistic']:,.0f} "
            f"below what you paid in."
        )


def _render_report(result: dict, key: str) -> None:
    """Download button for the workbook the tool just built.

    The bytes travel on the private "_download" key, which the tool
    layer strips before the model sees the result: the model knows
    a file is ready, the app is what serves it.
    """
    download = result.get("_download")
    if not download:
        return
    st.download_button(
        "Download .xlsx (Portfolio + invest_journal)",
        data=download["bytes"],
        file_name=download["filename"],
        mime=XLSX_MIME,
        key=f"chat_dl_{key}",
    )


def _render_saved_profile(result: dict, key: str) -> None:
    """Confirm a profile the model saved mid-conversation."""
    profile = result.get("profile")
    if not profile:
        return
    st.caption(
        f"Profile saved. Risk: **{profile['risk_tolerance']}**, "
        f"horizon: {profile['horizon_years']}y, "
        f"region: {profile['region']}"
    )


_RENDERERS = {
    "get_model_portfolio": _render_portfolio,
    "project_returns": _render_projection,
    "generate_portfolio_report": _render_report,
    "save_investor_profile": _render_saved_profile,
}


def render_tool_results(tool_results, key_prefix) -> None:
    """Render every tool result from one assistant turn, in order.

    Args:
        tool_results: The run_tool_conversation() list of
            {"name", "result"} dicts. Empty or None renders nothing,
            which is the normal case for a plain KB answer.
        key_prefix: Stable per-message identifier (the message
            index) used to build unique widget keys.
    """
    if not tool_results:
        return
    for position, entry in enumerate(tool_results):
        result = entry.get("result") or {}
        if _render_error(result):
            continue
        renderer = _RENDERERS.get(entry.get("name"))
        if renderer is None:
            continue
        renderer(result, f"{key_prefix}_{position}")
