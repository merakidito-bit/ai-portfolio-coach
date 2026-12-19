"""Tests for core/tool_calling.py (Tools 1/2/3 registration).

The LLM is mocked: chat_completion_with_tools is replaced with a
scripted fake that returns pre-built assistant messages, so the
whole tool loop (dispatch, result feedback, final answer) runs
deterministically with no network. This covers the "3 tool calls"
grading path end to end.
"""

import json

import pytest

from core import tool_calling
from core.tool_calling import (
    TOOL_SCHEMAS,
    ToolLoopError,
    UnknownToolError,
    run_tool_conversation,
)

MODERATE_PROFILE = {
    "goal": "wealth_growth",
    "horizon_years": 10,
    "risk_tolerance": "moderate",
    "region": "EU",
    "experience_level": "beginner",
}

VALID_SIGNALS = {
    "goal": "wealth_growth",
    "horizon_years": 10,
    "region": "EU",
    "experience_level": "beginner",
    "reaction": "hold",
    "drawdown_tolerance": "le_20",
}


class FakeFunction:
    def __init__(self, name, arguments):
        self.name = name
        self.arguments = arguments


class FakeToolCall:
    def __init__(self, call_id, name, arguments):
        self.id = call_id
        self.function = FakeFunction(name, arguments)


class FakeMessage:
    def __init__(self, content=None, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls


class ScriptedLLM:
    """Returns queued FakeMessages in order; records each call."""

    def __init__(self, script):
        self._script = list(script)
        self.calls = []

    def __call__(self, messages, tools, model="", max_tokens=0):
        self.calls.append({"messages": list(messages), "tools": tools})
        return self._script.pop(0)


def _patch_llm(monkeypatch, script):
    fake = ScriptedLLM(script)
    monkeypatch.setattr(
        tool_calling, "chat_completion_with_tools", fake
    )
    return fake


def _call(call_id, name, args):
    return FakeToolCall(call_id, name, json.dumps(args))


def test_direct_answer_no_tools(monkeypatch):
    _patch_llm(monkeypatch, [FakeMessage(content="Hello there.")])
    result = run_tool_conversation([{"role": "user", "content": "hi"}])
    assert result["text"] == "Hello there."
    assert result["tool_results"] == []


def test_four_tools_registered():
    names = {s["function"]["name"] for s in TOOL_SCHEMAS}
    assert names == {
        "save_investor_profile",
        "get_model_portfolio",
        "project_returns",
        "generate_portfolio_report",
    }


def test_tier_tools_do_not_expose_risk_tolerance():
    # The core guarantee: the model cannot choose the tier.
    for schema in TOOL_SCHEMAS:
        if schema["function"]["name"] in (
            "get_model_portfolio",
            "project_returns",
            "generate_portfolio_report",
        ):
            props = schema["function"]["parameters"]["properties"]
            assert "risk_tolerance" not in props


def test_save_profile_flow(monkeypatch):
    saved = []
    _patch_llm(
        monkeypatch,
        [
            FakeMessage(
                tool_calls=[
                    _call("c1", "save_investor_profile", VALID_SIGNALS)
                ]
            ),
            FakeMessage(content="You're set up as a moderate investor."),
        ],
    )
    result = run_tool_conversation(
        [{"role": "user", "content": "onboard me"}],
        on_profile_saved=saved.append,
    )
    assert result["text"].startswith("You're set up")
    assert result["profile"]["risk_tolerance"] == "moderate"
    assert saved and saved[0]["risk_tolerance"] == "moderate"
    assert result["tool_results"][0]["name"] == "save_investor_profile"


def test_get_model_portfolio_uses_profile_tier(monkeypatch):
    _patch_llm(
        monkeypatch,
        [
            FakeMessage(
                tool_calls=[_call("c1", "get_model_portfolio", {})]
            ),
            FakeMessage(content="Here is your allocation."),
        ],
    )
    result = run_tool_conversation(
        [{"role": "user", "content": "show my portfolio"}],
        profile=MODERATE_PROFILE,
    )
    tool_result = result["tool_results"][0]["result"]
    assert tool_result["risk_tolerance"] == "moderate"
    assert tool_result["top_level"] == {
        "equities": 60,
        "bonds": 35,
        "cash": 5,
    }


def test_portfolio_without_profile_returns_error(monkeypatch):
    _patch_llm(
        monkeypatch,
        [
            FakeMessage(
                tool_calls=[_call("c1", "get_model_portfolio", {})]
            ),
            FakeMessage(content="Let's onboard you first."),
        ],
    )
    result = run_tool_conversation(
        [{"role": "user", "content": "show my portfolio"}],
        profile=None,
    )
    assert "error" in result["tool_results"][0]["result"]


def test_project_returns_defaults_to_saved_horizon(monkeypatch):
    _patch_llm(
        monkeypatch,
        [
            FakeMessage(
                tool_calls=[_call("c1", "project_returns", {})]
            ),
            FakeMessage(content="Here is your projection."),
        ],
    )
    result = run_tool_conversation(
        [{"role": "user", "content": "project my returns"}],
        profile=MODERATE_PROFILE,
    )
    projection = result["tool_results"][0]["result"]
    assert projection["years"] == 10  # saved horizon
    assert projection["risk_tolerance"] == "moderate"


def test_project_returns_skipped_for_short_term(monkeypatch):
    short_profile = dict(MODERATE_PROFILE)
    short_profile["goal"] = "short_term"
    short_profile["risk_tolerance"] = "conservative"
    _patch_llm(
        monkeypatch,
        [
            FakeMessage(
                tool_calls=[_call("c1", "project_returns", {})]
            ),
            FakeMessage(content="Short-term money stays liquid."),
        ],
    )
    result = run_tool_conversation(
        [{"role": "user", "content": "project my returns"}],
        profile=short_profile,
    )
    assert "skipped" in result["tool_results"][0]["result"]


def test_three_tool_calls_in_one_turn(monkeypatch):
    _patch_llm(
        monkeypatch,
        [
            FakeMessage(
                tool_calls=[
                    _call("c1", "save_investor_profile", VALID_SIGNALS)
                ]
            ),
            FakeMessage(
                tool_calls=[_call("c2", "get_model_portfolio", {})]
            ),
            FakeMessage(
                tool_calls=[_call("c3", "project_returns", {})]
            ),
            FakeMessage(content="Profile, allocation, and projection."),
        ],
    )
    result = run_tool_conversation(
        [{"role": "user", "content": "set me up fully"}]
    )
    names = [r["name"] for r in result["tool_results"]]
    assert names == [
        "save_investor_profile",
        "get_model_portfolio",
        "project_returns",
    ]
    assert result["profile"]["risk_tolerance"] == "moderate"


def test_generate_report_uses_profile_tier(monkeypatch):
    _patch_llm(
        monkeypatch,
        [
            FakeMessage(
                tool_calls=[
                    _call("c1", "generate_portfolio_report", {})
                ]
            ),
            FakeMessage(content="Your report is ready to download."),
        ],
    )
    result = run_tool_conversation(
        [{"role": "user", "content": "download my portfolio"}],
        profile=MODERATE_PROFILE,
    )
    tool_result = result["tool_results"][0]["result"]
    assert tool_result["status"] == "ready"
    download = tool_result["_download"]
    assert download["filename"].startswith("portfolio_moderate_")
    assert isinstance(download["bytes"], bytes)


def test_report_bytes_never_sent_to_model(monkeypatch):
    # The download bytes (an underscore key) must be stripped from
    # the tool message the model reads on the next round.
    fake = _patch_llm(
        monkeypatch,
        [
            FakeMessage(
                tool_calls=[
                    _call("c1", "generate_portfolio_report", {})
                ]
            ),
            FakeMessage(content="Ready."),
        ],
    )
    run_tool_conversation(
        [{"role": "user", "content": "export"}],
        profile=MODERATE_PROFILE,
    )
    # Second model call carries the tool result. Its content must
    # not leak the bytes or the private _download key.
    second_call_messages = fake.calls[1]["messages"]
    tool_msgs = [
        m for m in second_call_messages if m.get("role") == "tool"
    ]
    assert tool_msgs
    content = tool_msgs[-1]["content"]
    assert "_download" not in content
    assert "bytes" not in content
    assert "\"status\": \"ready\"" in content


def test_projection_accepts_a_monthly_plan(monkeypatch):
    _patch_llm(
        monkeypatch,
        [
            FakeMessage(
                tool_calls=[
                    _call(
                        "c1",
                        "project_returns",
                        {
                            "principal": 100000,
                            "monthly_contribution": 2000,
                            "years": 15,
                        },
                    )
                ]
            ),
            FakeMessage(content="Here is the band."),
        ],
    )
    result = run_tool_conversation(
        [{"role": "user", "content": "100k now plus 2k a month"}],
        profile=MODERATE_PROFILE,
    )
    projection = result["tool_results"][0]["result"]
    assert projection["monthly_contribution"] == 2000
    assert projection["total_contributed"] == 100000 + 2000 * 180


def test_projection_allows_a_monthly_only_plan(monkeypatch):
    # principal 0 must survive: it means "I have nothing saved yet,
    # I am starting a monthly plan", not "use the default amount".
    _patch_llm(
        monkeypatch,
        [
            FakeMessage(
                tool_calls=[
                    _call(
                        "c1",
                        "project_returns",
                        {"principal": 0, "monthly_contribution": 500},
                    )
                ]
            ),
            FakeMessage(content="Here is the band."),
        ],
    )
    result = run_tool_conversation(
        [{"role": "user", "content": "just 500 a month"}],
        profile=MODERATE_PROFILE,
    )
    projection = result["tool_results"][0]["result"]
    assert projection["principal"] == 0
    assert projection["total_contributed"] == 500 * 120


def test_projection_defaults_to_a_lump_sum(monkeypatch):
    _patch_llm(
        monkeypatch,
        [
            FakeMessage(
                tool_calls=[_call("c1", "project_returns", {})]
            ),
            FakeMessage(content="Here is the band."),
        ],
    )
    result = run_tool_conversation(
        [{"role": "user", "content": "project it"}],
        profile=MODERATE_PROFILE,
    )
    projection = result["tool_results"][0]["result"]
    assert projection["monthly_contribution"] == 0
    assert projection["total_contributed"] == projection["principal"]


def test_report_accepts_a_monthly_plan(monkeypatch):
    # Regression: the report args are keyword-passed, so a plan
    # cannot land in the wrong parameter.
    _patch_llm(
        monkeypatch,
        [
            FakeMessage(
                tool_calls=[
                    _call(
                        "c1",
                        "generate_portfolio_report",
                        {
                            "principal": 100000,
                            "monthly_contribution": 2000,
                            "contribution_months": 180,
                        },
                    )
                ]
            ),
            FakeMessage(content="File ready."),
        ],
    )
    result = run_tool_conversation(
        [{"role": "user", "content": "export that plan"}],
        profile=MODERATE_PROFILE,
    )
    summary = result["tool_results"][0]["result"]["summary"]
    assert summary["monthly_contribution"] == 2000
    assert summary["contribution_months"] == 180
    assert summary["total_planned"] == 100000 + 2000 * 180


def test_report_contribution_months_defaults_to_horizon(monkeypatch):
    _patch_llm(
        monkeypatch,
        [
            FakeMessage(
                tool_calls=[
                    _call(
                        "c1",
                        "generate_portfolio_report",
                        {"monthly_contribution": 500},
                    )
                ]
            ),
            FakeMessage(content="File ready."),
        ],
    )
    result = run_tool_conversation(
        [{"role": "user", "content": "export"}],
        profile=MODERATE_PROFILE,
    )
    summary = result["tool_results"][0]["result"]["summary"]
    # MODERATE_PROFILE has a 10-year horizon.
    assert summary["contribution_months"] == 120


def test_report_without_profile_returns_error(monkeypatch):
    _patch_llm(
        monkeypatch,
        [
            FakeMessage(
                tool_calls=[
                    _call("c1", "generate_portfolio_report", {})
                ]
            ),
            FakeMessage(content="Let's onboard you first."),
        ],
    )
    result = run_tool_conversation(
        [{"role": "user", "content": "export"}],
        profile=None,
    )
    assert "error" in result["tool_results"][0]["result"]


def test_invalid_signals_returned_as_error(monkeypatch):
    bad = dict(VALID_SIGNALS)
    bad["goal"] = "lambo"  # not in the enum
    _patch_llm(
        monkeypatch,
        [
            FakeMessage(
                tool_calls=[_call("c1", "save_investor_profile", bad)]
            ),
            FakeMessage(content="Let me re-check your goal."),
        ],
    )
    result = run_tool_conversation(
        [{"role": "user", "content": "onboard me"}]
    )
    assert "error" in result["tool_results"][0]["result"]
    assert result["profile"] is None  # no save happened


def test_malformed_json_arguments_recover(monkeypatch):
    bad_call = FakeToolCall("c1", "get_model_portfolio", "{not json")
    _patch_llm(
        monkeypatch,
        [
            FakeMessage(tool_calls=[bad_call]),
            FakeMessage(content="Recovered."),
        ],
    )
    result = run_tool_conversation(
        [{"role": "user", "content": "portfolio"}],
        profile=MODERATE_PROFILE,
    )
    assert "error" in result["tool_results"][0]["result"]
    assert result["text"] == "Recovered."


def test_unknown_tool_raises(monkeypatch):
    _patch_llm(
        monkeypatch,
        [FakeMessage(tool_calls=[_call("c1", "delete_everything", {})])],
    )
    with pytest.raises(UnknownToolError):
        run_tool_conversation([{"role": "user", "content": "hi"}])


def test_loop_bound_raises(monkeypatch):
    # Model keeps calling a tool forever; loop must give up.
    never_ends = [
        FakeMessage(tool_calls=[_call("c1", "get_model_portfolio", {})])
        for _ in range(10)
    ]
    _patch_llm(monkeypatch, never_ends)
    with pytest.raises(ToolLoopError):
        run_tool_conversation(
            [{"role": "user", "content": "loop"}],
            profile=MODERATE_PROFILE,
            max_iterations=3,
        )
