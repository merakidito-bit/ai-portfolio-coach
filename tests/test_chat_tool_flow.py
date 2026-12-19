"""Integration test for the chat-to-tool wiring (app.py cycle 2).

The unit tests cover each piece alone: the prompt assembles, the
tool loop dispatches, the renderer draws. This file checks that the
pieces FIT -- it reproduces exactly what app.py's cycle 2 does with
a scripted LLM standing in for the network:

    build_system_prompt(context, with_tools=True)
        -> run_tool_conversation(messages, profile, on_profile_saved)
        -> render_tool_results(turn["tool_results"], index)

That is the path the "at least 3 tool calls in the running app"
requirement lives on, so it is worth pinning as one flow rather
than trusting three green units to add up.
"""

import json
import sys
import types

import pytest

from core import tool_calling
from core.tool_calling import run_tool_conversation
from prompts.system import build_system_prompt

CONTEXT = "[bogleheads_aa] Asset allocation drives most returns."

MODERATE_PROFILE = {
    "goal": "wealth_growth",
    "horizon_years": 10,
    "risk_tolerance": "moderate",
    "region": "EU",
    "experience_level": "beginner",
}


class FakeFunction:
    def __init__(self, name, arguments):
        self.name = name
        self.arguments = arguments


class FakeToolCall:
    def __init__(self, call_id, name, arguments):
        self.id = call_id
        self.function = FakeFunction(name, json.dumps(arguments))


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


class FakeColumn:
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
        return [FakeColumn(self.calls) for _ in range(n)]

    def kinds(self):
        return [call[0] for call in self.calls]


@pytest.fixture
def renderer(monkeypatch):
    """ui.tool_render imported against a streamlit stub."""
    fake = FakeStreamlit()
    monkeypatch.setitem(sys.modules, "streamlit", fake)
    monkeypatch.delitem(sys.modules, "ui.tool_render", raising=False)
    import ui.tool_render as module

    return module, fake


def _run_turn(monkeypatch, script, question, profile, saved=None):
    """Reproduce app.py cycle 2 for one user turn."""
    fake_llm = ScriptedLLM(script)
    monkeypatch.setattr(
        tool_calling, "chat_completion_with_tools", fake_llm
    )
    system_prompt = build_system_prompt(CONTEXT, with_tools=True)
    api_messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]

    def on_profile_saved(profile_dict):
        if saved is not None:
            saved.append(profile_dict)

    turn = run_tool_conversation(
        api_messages,
        profile=profile,
        on_profile_saved=on_profile_saved,
    )
    return turn, fake_llm


def test_plain_question_answers_without_tools(renderer, monkeypatch):
    # A concept question the KB covers must NOT trigger a tool.
    module, fake_st = renderer
    turn, _ = _run_turn(
        monkeypatch,
        [FakeMessage(content="Diversification spreads risk.")],
        "what is diversification?",
        MODERATE_PROFILE,
    )
    assert turn["tool_results"] == []
    module.render_tool_results(turn["tool_results"], 0)
    assert fake_st.calls == []


def test_three_tools_in_one_turn_flow_through_to_render(
    renderer, monkeypatch
):
    # The grading path: model portfolio, projection, and report in
    # a single turn, each reaching the screen.
    module, fake_st = renderer
    script = [
        FakeMessage(
            tool_calls=[
                FakeToolCall("c1", "get_model_portfolio", {}),
                FakeToolCall(
                    "c2", "project_returns", {"principal": 10000}
                ),
                FakeToolCall(
                    "c3", "generate_portfolio_report", {}
                ),
            ]
        ),
        FakeMessage(content="Here is your plan."),
    ]
    turn, fake_llm = _run_turn(
        monkeypatch,
        script,
        "show my portfolio, project it, and export it",
        MODERATE_PROFILE,
    )

    assert [entry["name"] for entry in turn["tool_results"]] == [
        "get_model_portfolio",
        "project_returns",
        "generate_portfolio_report",
    ]
    assert turn["text"] == "Here is your plan."

    module.render_tool_results(turn["tool_results"], 0)
    kinds = fake_st.kinds()
    assert kinds.count("altair_chart") == 2
    assert kinds.count("download_button") == 1


def test_tools_are_offered_with_the_system_prompt(monkeypatch):
    # The schemas must reach the model, and the tool rules must be
    # in the system turn -- otherwise the model never calls a tool.
    _, fake_llm = _run_turn(
        monkeypatch,
        [FakeMessage(content="ok")],
        "hello",
        MODERATE_PROFILE,
    )
    first_call = fake_llm.calls[0]
    names = {
        schema["function"]["name"] for schema in first_call["tools"]
    }
    assert names == {
        "save_investor_profile",
        "get_model_portfolio",
        "project_returns",
        "generate_portfolio_report",
    }
    system_turn = first_call["messages"][0]
    assert system_turn["role"] == "system"
    assert "Tool rules:" in system_turn["content"]
    assert "<retrieved_context>" in system_turn["content"]


def test_model_cannot_pick_the_tier(renderer, monkeypatch):
    # Even if the model tries to smuggle a tier in, the tools read
    # it from the saved profile (D34): the conservative user gets
    # conservative numbers.
    module, fake_st = renderer
    conservative = dict(MODERATE_PROFILE, risk_tolerance="conservative")
    script = [
        FakeMessage(
            tool_calls=[
                FakeToolCall(
                    "c1",
                    "get_model_portfolio",
                    {"risk_tolerance": "aggressive"},
                )
            ]
        ),
        FakeMessage(content="Here is your allocation."),
    ]
    turn, _ = _run_turn(
        monkeypatch,
        script,
        "show me the aggressive portfolio",
        conservative,
    )
    result = turn["tool_results"][0]["result"]
    assert result["risk_tolerance"] == "conservative"


def test_skip_path_can_onboard_by_talking(renderer, monkeypatch):
    # No profile: the numeric tool fails, the model collects the
    # answers, saves them, and the app is handed the new profile.
    module, fake_st = renderer
    saved = []
    script = [
        FakeMessage(
            tool_calls=[FakeToolCall("c1", "get_model_portfolio", {})]
        ),
        FakeMessage(
            tool_calls=[
                FakeToolCall(
                    "c2",
                    "save_investor_profile",
                    {
                        "goal": "wealth_growth",
                        "horizon_years": 10,
                        "region": "EU",
                        "experience_level": "beginner",
                        "reaction": "hold",
                        "drawdown_tolerance": "le_20",
                    },
                )
            ]
        ),
        FakeMessage(
            tool_calls=[FakeToolCall("c3", "get_model_portfolio", {})]
        ),
        FakeMessage(content="Saved, and here is your allocation."),
    ]
    turn, _ = _run_turn(
        monkeypatch,
        script,
        "what should my allocation be?",
        None,
        saved=saved,
    )

    first, second, third = turn["tool_results"]
    assert "error" in first["result"]
    assert "profile" in second["result"]
    # The app's callback fired, so session_state would now hold it.
    assert len(saved) == 1
    # With a profile in force, the retry succeeds.
    assert "detailed" in third["result"]

    module.render_tool_results(turn["tool_results"], 0)
    kinds = fake_st.kinds()
    assert "altair_chart" in kinds


def test_report_bytes_reach_the_button_not_the_model(
    renderer, monkeypatch
):
    module, fake_st = renderer
    script = [
        FakeMessage(
            tool_calls=[
                FakeToolCall("c1", "generate_portfolio_report", {})
            ]
        ),
        FakeMessage(content="Your file is ready."),
    ]
    turn, fake_llm = _run_turn(
        monkeypatch,
        script,
        "export my portfolio",
        MODERATE_PROFILE,
    )
    # The model's view of the tool result carries no bytes...
    tool_turns = [
        message
        for message in fake_llm.calls[1]["messages"]
        if message.get("role") == "tool"
    ]
    assert "_download" not in tool_turns[-1]["content"]
    # ...but the button gets them.
    module.render_tool_results(turn["tool_results"], 0)
    buttons = [
        call for call in fake_st.calls if call[0] == "download_button"
    ]
    assert isinstance(buttons[0][2]["data"], bytes)


def test_answer_path_sends_a_seed(monkeypatch):
    """The answering model gets a seed, the only lever it takes.

    D23 stands: OpenRouter's supported_parameters for the
    answering model lists no temperature, so none is sent. It DOES
    list seed. Without it the same question with byte-identical
    retrieved sources came back in two different shapes (D47).
    Best effort -- the provider only promises "should return the
    same result" -- but it is what is available.
    """
    from core import llm

    sent = {}

    class FakeChoice:
        finish_reason = "stop"
        message = FakeMessage(content="ok")

    class FakeResponse:
        choices = [FakeChoice()]

    def fake_create(**kwargs):
        sent.update(kwargs)
        return FakeResponse()

    monkeypatch.setattr(
        llm._client.chat.completions, "create", fake_create
    )
    llm.chat_completion_with_tools([{"role": "user"}], tools=[])

    assert sent["seed"] == llm.ANSWER_SEED
    assert "temperature" not in sent
