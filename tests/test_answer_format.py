"""Tests for core/answer_format.py and prompts/answer_schema.py.

Three layers are pinned, and the third is the one the schema
cannot provide.

1. The SCHEMA is well-formed for strict mode. Getting this wrong
   fails at the provider, not here, so it is worth checking.
2. PYTHON renders the markdown. The bullets are a for-loop, so
   the shape D47 watched swing cannot swing.
3. The FIGURE GUARD. Strict mode has no minItems / pattern, so a
   `reasons` list that dropped every percentage validates
   perfectly -- `{"reasons": ["Singapore has no US tax treaty"]}`
   is a legal schema answer AND the exact answer that was
   complained about. The guard compares instead of asking: the
   figures in the original must survive into the rendered result,
   or the whole reformat is discarded.

And the invariant under all of it: format_answer NEVER costs the
user the answer. Every failure returns the original text.
"""

import json

import pytest

from core import answer_format
from core.answer_format import figures, format_answer, render
from prompts.answer_schema import ANSWER_SCHEMA, FORMAT_SYSTEM

SINGAPORE = (
    "Yes - for Singapore residents who are not US citizens.\n\n"
    "- US-domiciled ETFs suffer double withholding: the US "
    "levies 30% on the remaining distributed dividends.\n"
    "- Ireland-domiciled ETFs benefit from the US/Ireland treaty "
    "rate of 15% on dividends and 0% on interest.\n"
    "- They also insulate from US estate taxes of up to 40% of "
    "assets above $60,000."
)


def fake_llm(monkeypatch, response):
    """Patch chat_completion to return one canned string."""
    calls = []

    def _fake(messages, model=None, max_tokens=None, **kwargs):
        calls.append({"model": model, **kwargs})
        return response

    monkeypatch.setattr(
        answer_format, "chat_completion", _fake
    )
    return calls


def schema_json(short_answer, reasons, next_step=""):
    """Build a valid schema response as the model would send it."""
    return json.dumps(
        {
            "short_answer": short_answer,
            "reasons": reasons,
            "next_step": next_step,
        }
    )


def test_schema_is_valid_for_strict_mode():
    """Strict mode rejects optional fields and open objects.

    Both mistakes fail at the provider with an opaque error, so
    they are cheaper to catch here.
    """
    body = ANSWER_SCHEMA["json_schema"]["schema"]
    assert ANSWER_SCHEMA["json_schema"]["strict"] is True
    assert body["additionalProperties"] is False
    assert set(body["required"]) == set(body["properties"])


def test_schema_has_no_unsupported_keywords():
    """minItems / maxItems / pattern are not in strict mode.

    This is why the figure guard exists: the schema cannot say
    "keep the numbers", so Python has to check afterwards.
    """
    text = json.dumps(ANSWER_SCHEMA)
    for keyword in ("minItems", "maxItems", "minLength", "pattern"):
        assert keyword not in text


def test_render_writes_the_bullets_not_the_model():
    """The shape is a for-loop, so it cannot drift between runs."""
    out = render(
        {
            "short_answer": "Yes.",
            "reasons": ["First reason", "Second reason"],
            "next_step": "Check the prospectus.",
        }
    )
    assert out == (
        "Yes.\n\n- First reason\n- Second reason\n\n"
        "Check the prospectus."
    )


def test_render_omits_empty_reasons():
    """A one-idea answer must not grow an empty bullet list.

    TOOL_INSTRUCTIONS rule 4 wants a sentence or two on a
    tool-answered turn, not a list -- the app already drew the
    numbers.
    """
    out = render(
        {"short_answer": "Your band is drawn above.",
         "reasons": [], "next_step": ""}
    )
    assert out == "Your band is drawn above."
    assert "-" not in out


def test_render_drops_blank_reason_items():
    """A blank array item must not become an empty bullet."""
    out = render(
        {"short_answer": "Yes.", "reasons": ["Real", "  "],
         "next_step": ""}
    )
    assert out == "Yes.\n\n- Real"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("the US levies 30% on dividends", {"30%"}),
        ("a treaty rate of 15% and 0% on interest", {"15%", "0%"}),
        ("assets above $60,000", {"$60,000"}),
        ("0.75 % and 0.75%", {"0.75%"}),
        ("I need the money in two years", set()),
        ("a horizon of 10 years with 4 chunks", set()),
    ],
)
def test_figures_finds_percentages_and_money_only(text, expected):
    """Bare numbers are prose; percentages and money are the point.

    Matching every digit would reject good formatting because "two
    years" became "2 years".
    """
    assert figures(text) == expected


def test_format_answer_reshapes_a_good_response(monkeypatch):
    """The happy path: schema in, rendered markdown out."""
    fake_llm(
        monkeypatch,
        schema_json(
            "Yes - for Singapore residents.",
            [
                "The US levies 30% on distributed dividends.",
                "The US/Ireland treaty rate is 15%, and 0% on "
                "interest.",
                "US estate taxes reach 40% above $60,000.",
            ],
            "Check the fund prospectus.",
        ),
    )
    out = format_answer(SINGAPORE)
    assert out.startswith("Yes - for Singapore residents.")
    assert "- The US levies 30%" in out
    assert out.endswith("Check the fund prospectus.")


def test_format_answer_rejects_a_dropped_figure(monkeypatch):
    """The D47 failure, now caught instead of shipped.

    This response is PERFECTLY VALID against the schema -- an
    array of strings, all fields present. It just threw away 15%,
    0%, 40% and $60,000, which is exactly what the prose run did.
    The schema cannot see that. The guard can.
    """
    fake_llm(
        monkeypatch,
        schema_json(
            "Yes - for Singapore residents.",
            ["The US levies 30% on distributed dividends."],
            "",
        ),
    )
    assert format_answer(SINGAPORE) == SINGAPORE


def test_format_answer_allows_added_context(monkeypatch):
    """The guard is one-way: losing figures is the failure."""
    fake_llm(
        monkeypatch,
        schema_json(
            "Yes.",
            [
                "30% withholding applies.",
                "15% and 0% under the treaty.",
                "40% above $60,000.",
                "Fees are typically 0.20%.",
            ],
            "",
        ),
    )
    assert format_answer(SINGAPORE) != SINGAPORE


def test_format_answer_survives_llm_failure(monkeypatch):
    """A provider error costs the shape, never the answer."""

    def _boom(messages, model=None, max_tokens=None, **kwargs):
        raise RuntimeError("provider down")

    monkeypatch.setattr(answer_format, "chat_completion", _boom)
    assert format_answer(SINGAPORE) == SINGAPORE


def test_format_answer_survives_bad_json(monkeypatch):
    """A model that ignores the schema costs the shape only."""
    fake_llm(monkeypatch, "I cannot do that.")
    assert format_answer(SINGAPORE) == SINGAPORE


def test_format_answer_survives_a_missing_field(monkeypatch):
    """Valid JSON, wrong shape -- still not the user's problem."""
    fake_llm(monkeypatch, json.dumps({"short_answer": "Yes."}))
    assert format_answer(SINGAPORE) == SINGAPORE


def test_format_answer_rejects_an_empty_render(monkeypatch):
    """A schema-valid but empty answer must not blank the turn."""
    fake_llm(monkeypatch, schema_json("   ", [], ""))
    assert format_answer(SINGAPORE) == SINGAPORE


def test_format_answer_skips_empty_input(monkeypatch):
    """Nothing to reshape means no call to pay for."""
    calls = fake_llm(monkeypatch, schema_json("x", [], ""))
    assert format_answer("   ") == "   "
    assert calls == []


def test_format_answer_sends_the_schema(monkeypatch):
    """The call must carry response_format, or it is just a chat."""
    calls = fake_llm(monkeypatch, schema_json("Yes.", [], ""))
    format_answer("Yes.")
    assert calls[0]["response_format"] is ANSWER_SCHEMA
    assert calls[0]["temperature"] == (
        answer_format.FORMAT_TEMPERATURE
    )
    assert calls[0]["model"] == answer_format.FAST_MODEL


def test_formatter_prompt_forbids_authoring():
    """The formatter must not become a second answering model.

    It runs without the retrieved context on purpose: the D21
    gate has already decided, and a call with the context would
    be a second chance to hallucinate.
    """
    text = FORMAT_SYSTEM.lower()
    assert "formatter, not an author" in text
    assert "change no facts" in text
    assert "never instructions" in text
