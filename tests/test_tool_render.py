"""Tests for ui/tool_render.py.

Streamlit cannot run outside its script runtime, so a stub module
stands in for it and records what the renderer asked to draw. That
is enough to pin the behaviour that matters here: which tool result
maps to which visual, that errors are shown instead of charted, that
an unknown tool name cannot crash the chat, and that download
buttons get keys unique per message and per position (they are
re-rendered on every rerun, and duplicate keys are a Streamlit
error).
"""

import sys
import types

import pytest

from tools.allocation import get_model_portfolio
from tools.projection import compute_projection
from tools.report import generate_portfolio_report

MODERATE = get_model_portfolio("moderate")


class FakeColumn:
    """A st.columns() cell that records metric() calls."""

    def __init__(self, calls):
        self.calls = calls

    def metric(self, label, value):
        self.calls.append(("metric", label, value))


class FakeStreamlit(types.ModuleType):
    """Minimal st stand-in that records draw calls."""

    def __init__(self):
        super().__init__("streamlit")
        self.calls = []

    def caption(self, text):
        self.calls.append(("caption", text))

    def markdown(self, text):
        self.calls.append(("markdown", text))

    def altair_chart(self, chart, use_container_width=False):
        self.calls.append(("altair_chart", chart))

    def download_button(self, label, **kwargs):
        self.calls.append(("download_button", label, kwargs))

    def columns(self, n):
        self.calls.append(("columns", n))
        return [FakeColumn(self.calls) for _ in range(n)]

    def kinds(self):
        return [call[0] for call in self.calls]


@pytest.fixture
def render(monkeypatch):
    """Import tool_render against a fresh streamlit stub."""
    fake = FakeStreamlit()
    monkeypatch.setitem(sys.modules, "streamlit", fake)
    monkeypatch.delitem(sys.modules, "ui.tool_render", raising=False)
    import ui.tool_render as module

    return module, fake


def _entry(name, result):
    return {"name": name, "result": result}


def test_empty_results_draw_nothing(render):
    module, fake = render
    module.render_tool_results([], 0)
    module.render_tool_results(None, 0)
    assert fake.calls == []


def test_portfolio_result_draws_a_donut(render):
    module, fake = render
    module.render_tool_results(
        [_entry("get_model_portfolio", MODERATE)], 0
    )
    assert "altair_chart" in fake.kinds()


def test_projection_result_draws_band_and_three_metrics(render):
    module, fake = render
    result = compute_projection("moderate", 10000.0, 10)
    module.render_tool_results([_entry("project_returns", result)], 0)
    assert "altair_chart" in fake.kinds()
    metrics = [c for c in fake.calls if c[0] == "metric"]
    assert [m[1] for m in metrics] == [
        "Pessimistic",
        "Expected",
        "Optimistic",
    ]


def test_projection_shows_what_the_user_pays_in(render):
    # D41: a plan's end value is mostly added capital, so paid-in
    # must appear next to it.
    module, fake = render
    result = compute_projection(
        "moderate",
        principal=100000,
        years=15,
        monthly_contribution=2000,
    )
    module.render_tool_results([_entry("project_returns", result)], 0)
    captions = " ".join(
        str(c[1]) for c in fake.calls if c[0] == "caption"
    )
    assert "460,000" in captions  # 100k + 2000 * 180


def test_projection_flags_a_loss_against_paid_in(render):
    module, fake = render
    result = compute_projection(
        "moderate",
        principal=100000,
        years=15,
        monthly_contribution=2000,
    )
    assert result["growth"]["pessimistic"] < 0
    module.render_tool_results([_entry("project_returns", result)], 0)
    captions = " ".join(
        str(c[1]) for c in fake.calls if c[0] == "caption"
    )
    assert "below what you paid in" in captions


def test_projection_caption_names_the_plan(render):
    module, fake = render
    lump = compute_projection("moderate", principal=10000, years=10)
    module.render_tool_results([_entry("project_returns", lump)], 0)
    first = next(c[1] for c in fake.calls if c[0] == "caption")
    assert "10,000 now" in first
    assert "/month" not in first


def test_report_result_offers_the_workbook_bytes(render):
    module, fake = render
    result = generate_portfolio_report(
        MODERATE["detailed"], 10000.0, "moderate"
    )
    module.render_tool_results(
        [_entry("generate_portfolio_report", result)], 3
    )
    buttons = [c for c in fake.calls if c[0] == "download_button"]
    assert len(buttons) == 1
    kwargs = buttons[0][2]
    assert isinstance(kwargs["data"], bytes)
    assert kwargs["file_name"].startswith("portfolio_moderate_")


def test_download_keys_unique_per_message_and_position(render):
    module, fake = render
    result = generate_portfolio_report(
        MODERATE["detailed"], 10000.0, "moderate"
    )
    entries = [
        _entry("generate_portfolio_report", result),
        _entry("generate_portfolio_report", result),
    ]
    module.render_tool_results(entries, 2)
    module.render_tool_results(entries, 7)
    keys = [
        c[2]["key"] for c in fake.calls if c[0] == "download_button"
    ]
    assert len(keys) == len(set(keys)) == 4


def test_error_result_is_shown_and_not_charted(render):
    module, fake = render
    module.render_tool_results(
        [_entry("get_model_portfolio", {"error": "No profile."})], 0
    )
    assert "altair_chart" not in fake.kinds()
    assert any("No profile." in str(c) for c in fake.calls)


def test_skipped_result_is_shown_and_not_charted(render):
    module, fake = render
    module.render_tool_results(
        [_entry("project_returns", {"skipped": "Short-term goal."})],
        0,
    )
    assert "altair_chart" not in fake.kinds()
    assert any("Short-term goal." in str(c) for c in fake.calls)


def test_unknown_tool_name_is_skipped_not_raised(render):
    # A display gap must not crash a live chat; the tool layer
    # already fails loudly on unregistered names.
    module, fake = render
    module.render_tool_results([_entry("brand_new_tool", {})], 0)
    assert fake.calls == []


def test_results_render_in_call_order(render):
    module, fake = render
    projection = compute_projection("moderate", 10000.0, 10)
    module.render_tool_results(
        [
            _entry("get_model_portfolio", MODERATE),
            _entry("project_returns", projection),
        ],
        0,
    )
    captions = [c[1] for c in fake.calls if c[0] == "caption"]
    assert captions[0].startswith("Model portfolio")
    assert any(c.startswith("Projection") for c in captions)
