"""Single entry point for every LLM call in this project.

Design rule (D6): no other module calls the LLM directly. Every
response is checked on finish_reason and an explicit error is
raised on truncation, instead of silently treating a cut-off
answer as success (Sprint 1 review finding #1).

Four entry points share that guard:
  * chat_completion(): blocking, returns the full text. Used where
    a complete string is required (plain answers, the query
    translation classifiers, and the answer formatter). Takes
    optional temperature / seed / response_format; sends none of
    them unless asked.
  * chat_completion_with_tools(): blocking, returns the whole
    assistant message so the caller can read tool_calls, not just
    content. This is the entry point the tool-calling layer uses;
    it keeps the D6 guard and keeps the raw client private to this
    module.
  * stream_completion(): returns an LLMStream for st.write_stream.
    It streams deltas live, then exposes finish_reason so the
    caller can enforce the SAME truncation guard AFTER the stream
    ends -- the guard is not dropped just because we stream.

Sampling (D23, amended D45): the ANSWER path still sets nothing.
RAG answers are bound to retrieved context, so sampling variety
adds noise rather than value, and OPENROUTER_MODEL is a
reasoning-family model that does not accept temperature at all --
OpenRouter's supported_parameters for openai/gpt-5-mini lists
seed but no temperature. Passing one would be silently dropped,
so we do not pretend to control it.

The query-translation path is the measured exception. Region
extraction and question splitting are classifications, not
answers, and they run on OPENROUTER_FAST_MODEL, whose
supported_parameters DO include temperature. So chat_completion()
takes temperature and seed as OPTIONAL arguments, omitted from
the request unless a caller passes them. Callers that want a
pinned classification pass them; the answer path passes neither
and behaves exactly as before. If FAST_MODEL is unset and falls
back to the reasoning model, OpenRouter ignores the unsupported
parameter rather than erroring: the call still works, it is just
not pinned.
"""

import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = os.getenv("OPENROUTER_MODEL", "")

# Generous default so a reasoning model's internal tokens plus the
# visible answer both fit. Too small a cap lets reasoning eat the
# budget and truncate the answer (Sprint 1 finding #1, second half).
DEFAULT_MAX_TOKENS = 2048

# Seed for the ANSWER path (D47). The answering model cannot take
# temperature, but OpenRouter's supported_parameters lists seed
# for it, so this is the only sampling control available here.
# Measured cause: the same question, with byte-identical retrieved
# sources, came back as a bullet list on one run and a paragraph
# on the next, dropping two percentages the context supplied. The
# prompt now fixes the SHAPE; this makes the run repeatable.
# Provider wording is "should return the same result" -- best
# effort, not a guarantee.
ANSWER_SEED = 0


class LLMTruncatedError(Exception):
    """Response was cut off before completion (finish_reason 'length')."""


class LLMCallError(Exception):
    """Any other unexpected finish_reason or API-level failure."""


_client = OpenAI(
    base_url=OPENROUTER_BASE_URL,
    api_key=os.getenv("OPENROUTER_API_KEY"),
)


def _check_finish_reason(finish_reason: str | None, max_tokens: int):
    """Enforce the D6 truncation guard for one finish_reason.

    Shared by every entry point so blocking, tool-calling, and
    streaming calls apply identical rules.

    Args:
        finish_reason: The value reported by the API, or None if
            the stream ended without one (tolerated).
        max_tokens: The cap in force, for the error message.

    Raises:
        LLMTruncatedError: finish_reason is 'length'.
        LLMCallError: any other non-success, non-None value.
    """
    if finish_reason == "length":
        raise LLMTruncatedError(
            f"Response truncated at max_tokens={max_tokens}. "
            "Increase max_tokens or lower the reasoning effort."
        )
    # None is tolerated: some providers omit finish_reason on the
    # final streamed chunk. 'tool_calls' is accepted so the guard
    # needs no change for the tool-calling layer.
    if finish_reason not in ("stop", "tool_calls", None):
        raise LLMCallError(
            f"Unexpected finish_reason: {finish_reason!r}"
        )


def chat_completion(
    messages: list[dict],
    model: str = DEFAULT_MODEL,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float | None = None,
    seed: int | None = None,
    response_format: dict | None = None,
) -> str:
    """Send a blocking chat request and return the assistant text.

    Args:
        messages: OpenAI-format message list (role/content dicts).
        model: OpenRouter model ID. Defaults to OPENROUTER_MODEL.
        max_tokens: Hard cap on response length.
        temperature: Sampling temperature, or None to send no
            value at all. None is the answer path (D23): the
            reasoning-family answering model does not accept it.
            Classification callers pass 0.0 (D45).
        seed: Sampling seed, or None to send no value. Both
            models accept seed, so this is the one determinism
            lever that works on either. Not a guarantee -- the
            provider only promises best effort, and D47 measured
            it failing to reproduce on the answering model.
        response_format: An OpenRouter/OpenAI response_format
            dict (e.g. prompts.answer_schema.ANSWER_SCHEMA), or
            None to send none. Both models declare
            structured_outputs. Note this constrains the CONTENT
            channel, so it must not be combined with tools --
            see prompts/answer_schema.py.

    Returns:
        The assistant message text. With a json_schema
        response_format this is a JSON document, not prose; the
        caller parses it.

    Raises:
        LLMTruncatedError: finish_reason is 'length'.
        LLMCallError: any other non-success finish_reason.
    """
    # Built conditionally: an explicit None would be sent as a
    # null and is not the same as omitting the key.
    optional = {}
    if temperature is not None:
        optional["temperature"] = temperature
    if seed is not None:
        optional["seed"] = seed
    if response_format is not None:
        optional["response_format"] = response_format

    response = _client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        **optional,
    )
    choice = response.choices[0]
    _check_finish_reason(choice.finish_reason, max_tokens)
    return choice.message.content or ""


def chat_completion_with_tools(
    messages: list[dict],
    tools: list[dict],
    model: str = DEFAULT_MODEL,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    seed: int | None = ANSWER_SEED,
):
    """Blocking chat request that may return tool calls.

    Unlike chat_completion, this returns the whole assistant
    message object, not just its text, so the caller can read
    message.tool_calls and dispatch them. The tool-calling layer
    (core/tool_calling.py) owns the dispatch loop; this function
    only makes the guarded call and keeps the raw client private to
    this module (D6).

    tool_choice is 'auto': the model decides whether to answer
    directly or call a tool. finish_reason 'tool_calls' is already
    accepted by _check_finish_reason, so the D6 guard applies
    unchanged.

    Args:
        messages: OpenAI-format message list. For a multi-step
            loop this includes prior assistant tool_calls and the
            matching tool result messages.
        tools: OpenAI tool schemas (function-calling format).
        model: OpenRouter model ID. Defaults to OPENROUTER_MODEL.
        max_tokens: Hard cap on response length.
        seed: Sampling seed. Defaults to ANSWER_SEED; pass None to
            send no seed at all.

    Returns:
        The assistant message object. Read .content for text and
        .tool_calls for any requested calls (None or empty when the
        model answered directly).

    Raises:
        LLMTruncatedError: finish_reason is 'length'.
        LLMCallError: any other non-success finish_reason.
    """
    optional = {} if seed is None else {"seed": seed}
    response = _client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        tools=tools,
        tool_choice="auto",
        **optional,
    )
    choice = response.choices[0]
    _check_finish_reason(choice.finish_reason, max_tokens)
    return choice.message


class LLMStream:
    """A streaming response that preserves the D6 truncation guard.

    Iterate it to get text deltas (feed straight to
    st.write_stream). finish_reason is captured as chunks arrive;
    AFTER iteration, call raise_for_truncation() so a cut-off
    stream is surfaced, not silently accepted.

    The guard is deliberately NOT raised mid-iteration: the caller
    owns what to show once partial text is already on screen, the
    same split of responsibility used between the retriever and
    the app layer.
    """

    def __init__(self, response_stream, max_tokens: int):
        """Wrap a raw streaming response.

        Args:
            response_stream: The iterable returned by the API with
                stream=True.
            max_tokens: The cap in force, for the error message.
        """
        self._stream = response_stream
        self._max_tokens = max_tokens
        self.finish_reason: str | None = None

    def __iter__(self):
        """Yield text deltas, recording finish_reason as it comes."""
        for chunk in self._stream:
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            if choice.finish_reason is not None:
                self.finish_reason = choice.finish_reason
            delta = choice.delta.content
            if delta:
                yield delta

    def raise_for_truncation(self) -> None:
        """Apply the D6 guard once the stream has been consumed.

        Raises:
            LLMTruncatedError: finish_reason was 'length'.
            LLMCallError: any other non-success finish_reason.
        """
        _check_finish_reason(self.finish_reason, self._max_tokens)


def stream_completion(
    messages: list[dict],
    model: str = DEFAULT_MODEL,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> LLMStream:
    """Start a streaming chat request for live display.

    Args:
        messages: OpenAI-format message list (role/content dicts).
        model: OpenRouter model ID. Defaults to OPENROUTER_MODEL.
        max_tokens: Hard cap on response length.

    Returns:
        An LLMStream: iterate for deltas, then call
        raise_for_truncation() to enforce the D6 guard.
    """
    response_stream = _client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        stream=True,
    )
    return LLMStream(response_stream, max_tokens)
