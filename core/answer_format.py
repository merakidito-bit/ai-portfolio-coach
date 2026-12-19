"""Reshape a finished answer through the schema, then render it.

Counterpart to prompts/answer_schema.py: that module declares the
contract, this one applies it and turns the result back into the
markdown string app.py already knows how to display.

    turn["text"]  ->  format_answer()  ->  markdown string

The app's render path does not change. `st.markdown(answer)` still
takes a string, session state still stores a string, the error
paths still write plain strings into the same slot. The schema
lives between the model and the string, not between the app and
the screen.

Three layers, and only the first is the model's:

1. The SCHEMA (provider-enforced). `reasons` is an array of
   strings or the call fails. There is no run where the model
   returns prose.
2. PYTHON renders the markdown. The model never writes a "- ".
   The bullet formatting is a for-loop, so it cannot drift between
   runs the way D47 measured.
3. A PYTHON CHECK protects the figures. The schema cannot do this
   -- strict mode has no minItems/pattern, so a one-item `reasons`
   that dropped every percentage validates perfectly. So the
   figures in the original text are compared against the figures
   in the rendered result, and a formatter that lost one is
   DISCARDED. That is a comparison, not an instruction: the
   difference D45 draws between a whitelist and a prompt rule.

Every failure returns the ORIGINAL text unchanged. A formatter
that errors, times out, returns bad JSON, or drops a figure costs
the answer its shape, never its content.
"""

import json
import re

from core.llm import DEFAULT_MODEL, chat_completion
from prompts.answer_schema import ANSWER_SCHEMA, FORMAT_SYSTEM

# The formatting call is a restructure, not an answer, so it runs
# on the fast model like the other non-answer calls (D45). Unset
# falls back to the main model.
try:
    from rag.query_structuring import FAST_MODEL
except ImportError:  # pragma: no cover - defensive only
    FAST_MODEL = DEFAULT_MODEL

# Generous: if FAST_MODEL falls back to a reasoning model, its
# internal tokens are billed against this cap, and a tight value
# would trip finish_reason='length' on every call (D45).
FORMAT_MAX_TOKENS = 2048

# Pinned like every other classification call (D45). Note that
# seed did NOT reproduce for the answering model (D47); it is set
# here for the same reason -- cheap, declared, may help.
FORMAT_TEMPERATURE = 0.0
FORMAT_SEED = 0

# Figures worth guarding: percentages and currency amounts. These
# are the ones D47 saw dropped -- 15%, 0%, 40%, $60,000 -- and the
# ones that carry the answer's value. Deliberately NOT every bare
# number: "two years" and "one idea" are prose, and matching them
# would reject good formatting for no reason.
FIGURE_PATTERN = re.compile(
    r"\d[\d,]*(?:\.\d+)?\s*%"          # 30%, 0.75 %
    r"|[$€£¥]\s?\d[\d,]*(?:\.\d+)?"    # $60,000, € 1.5
)


def figures(text: str) -> set[str]:
    """Extract the percentages and currency amounts in a text.

    Args:
        text: Any answer text.

    Returns:
        A set of normalised figure strings. Whitespace inside a
        figure is removed so "0.75 %" and "0.75%" compare equal.
    """
    return {
        re.sub(r"\s+", "", match)
        for match in FIGURE_PATTERN.findall(text)
    }


def render(answer: dict) -> str:
    """Turn a schema answer into the markdown the app displays.

    Args:
        answer: A dict matching ANSWER_SCHEMA.

    Returns:
        A markdown string: the direct answer, then one bullet per
        reason, then the closing pointer.

    Python writes the bullets, not the model. This is the whole
    reason the shape cannot swing between runs.
    """
    blocks = [answer["short_answer"].strip()]
    reasons = [r.strip() for r in answer["reasons"] if r.strip()]
    if reasons:
        blocks.append("\n".join(f"- {r}" for r in reasons))
    next_step = answer["next_step"].strip()
    if next_step:
        blocks.append(next_step)
    return "\n\n".join(blocks)


def format_answer(text: str, model: str = FAST_MODEL) -> str:
    """Reshape a finished answer, or return it unchanged.

    Args:
        text: The tool loop's final answer text.
        model: OpenRouter model ID for the formatting call.

    Returns:
        The reshaped markdown, or `text` untouched if reshaping
        failed for any reason.

    Never raises. This runs on the answer the user is already
    entitled to see, so it is only ever allowed to improve the
    shape -- never to cost them the answer.
    """
    if not text.strip():
        return text

    messages = [
        {"role": "system", "content": FORMAT_SYSTEM},
        {"role": "user", "content": text},
    ]
    try:
        raw = chat_completion(
            messages,
            model=model,
            max_tokens=FORMAT_MAX_TOKENS,
            temperature=FORMAT_TEMPERATURE,
            seed=FORMAT_SEED,
            response_format=ANSWER_SCHEMA,
        )
        answer = json.loads(raw)
        rendered = render(answer)
    except Exception:
        # Deliberately broad: a provider error, a truncated
        # response, malformed JSON, or a schema the model ignored
        # all mean the same thing here -- keep the original.
        return text

    if not rendered.strip():
        return text

    # The content guard. The schema cannot express "keep the
    # numbers", so this checks instead of asking. A formatter that
    # lost 15% is discarded, and the user still sees the answer
    # that had it.
    if figures(text) - figures(rendered):
        return text

    return rendered
