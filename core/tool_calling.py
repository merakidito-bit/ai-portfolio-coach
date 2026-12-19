"""LLM tool-calling layer for Portfolio Coach (Tools 1-4).

This is LLM function calling, not an autonomous agent (D31): the
model decides WHEN to call a tool and how to phrase the answer, but
the numbers stay deterministic. Every call goes through
core.llm.chat_completion_with_tools, so the D6 single injection
point and truncation guard hold; this module never touches the raw
client.

Key security decision (extends D3 to the tool layer): the model
does NOT choose the risk tier. get_model_portfolio, project_returns,
and generate_portfolio_report take no risk_tolerance argument; the
tier is read from the saved, server-side profile. The model can
decide to SHOW a portfolio, a projection, or a downloadable report,
but it cannot ask for "aggressive" —
that is derived (D4) and stored, never model-supplied. This is the
same trust boundary as the Sprint 1 server-side fix (D1).

Dispatch rules:
- Unknown tool NAME raises UnknownToolError: that is a registration
  bug, so it fails loudly.
- Tool EXECUTION problems (bad model-supplied args, a missing
  profile, a short-term goal) are returned to the model as a
  structured {"error": ...} or {"skipped": ...} result, so the
  model can recover and respond sensibly rather than crashing the
  chat.
- The loop is bounded by max_iterations; exceeding it raises
  ToolLoopError instead of looping forever.

The profile is injected, not read from st.session_state, so this
layer stays UI-agnostic and unit-testable. The app passes
st.session_state["profile"] in and an on_profile_saved callback to
persist a profile the model saves mid-conversation.
"""

import json

from core.llm import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    chat_completion_with_tools,
)
from tools.allocation import get_model_portfolio
from tools.profile import (
    DRAWDOWN_TOLERANCES,
    EXPERIENCE_LEVELS,
    GOALS,
    REACTIONS,
    REGIONS,
    save_investor_profile,
)
from tools.projection import compute_projection
from tools.report import generate_portfolio_report

# Illustrative lump sum used when the model calls project_returns
# without an explicit amount (matches the projection default).
DEFAULT_PRINCIPAL = 10000.0

# Guard against a model that keeps calling tools without settling on
# an answer. Three tools in one turn plus a reply fits well under
# this; exceeding it means something is wrong (D6 spirit).
MAX_ITERATIONS = 5


class UnknownToolError(Exception):
    """The model requested a tool that is not registered."""


class ToolLoopError(Exception):
    """The tool loop exceeded max_iterations without a final answer."""


# Tool schemas (OpenAI function-calling format). Enums come straight
# from the profile vocabularies so the schema cannot drift from the
# validator. Note get_model_portfolio and project_returns expose NO
# risk_tolerance: the tier is read from the saved profile, not
# chosen by the model.
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "save_investor_profile",
            "description": (
                "Validate the six onboarding signals, derive the "
                "investor's risk tolerance deterministically, and "
                "save the profile. Call once the user has given a "
                "goal, horizon, region, experience level, and both "
                "behavioral answers."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "goal": {
                        "type": "string",
                        "enum": list(GOALS),
                        "description": "The investor's primary goal.",
                    },
                    "horizon_years": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 100,
                        "description": "Years until the money is needed.",
                    },
                    "region": {
                        "type": "string",
                        "enum": list(REGIONS),
                        "description": "Investor's market region.",
                    },
                    "experience_level": {
                        "type": "string",
                        "enum": list(EXPERIENCE_LEVELS),
                        "description": "Self-reported experience.",
                    },
                    "reaction": {
                        "type": "string",
                        "enum": list(REACTIONS),
                        "description": (
                            "What the investor would DO if the "
                            "portfolio dropped sharply."
                        ),
                    },
                    "drawdown_tolerance": {
                        "type": "string",
                        "enum": list(DRAWDOWN_TOLERANCES),
                        "description": (
                            "The largest drop the investor believes "
                            "they could tolerate."
                        ),
                    },
                },
                "required": [
                    "goal",
                    "horizon_years",
                    "region",
                    "experience_level",
                    "reaction",
                    "drawdown_tolerance",
                ],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_model_portfolio",
            "description": (
                "Return the educational model asset allocation for "
                "the user's saved risk tolerance. The tier is read "
                "from the saved profile; you do not choose it. "
                "Requires a saved profile."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "project_returns",
            "description": (
                "Project a 3-scenario return band for the user's "
                "saved risk tolerance. The tier is read from the "
                "saved profile; you do not choose it. Covers all "
                "three plans: a lump sum (principal only), a lump "
                "sum plus a monthly plan (both), or a monthly plan "
                "alone (principal 0 with monthly_contribution). "
                "years is optional and defaults to the saved "
                "horizon. Not available for short-term goals."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "principal": {
                        "type": "number",
                        "minimum": 0,
                        "description": (
                            "Optional upfront amount invested now. "
                            "Pass 0 for a monthly-only plan."
                        ),
                    },
                    "monthly_contribution": {
                        "type": "number",
                        "minimum": 0,
                        "description": (
                            "Optional amount added every month, on "
                            "top of the upfront amount. Paid at "
                            "month end for the whole horizon. Omit "
                            "or pass 0 for a pure lump sum."
                        ),
                    },
                    "years": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 100,
                        "description": (
                            "Optional horizon in years; defaults to "
                            "the saved horizon."
                        ),
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_portfolio_report",
            "description": (
                "Build a downloadable .xlsx report of the user's "
                "model portfolio for their saved risk tolerance, "
                "with a transaction journal to fill in. The tier is "
                "read from the saved profile; you do not choose it. "
                "Describes the same three plans as project_returns: "
                "a lump sum (principal only), a lump sum plus a "
                "monthly plan, or a monthly plan alone (principal 0). "
                "Requires a saved profile. Call this when the user "
                "asks to download, export, or save their portfolio "
                "as a file or spreadsheet."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "principal": {
                        "type": "number",
                        "minimum": 0,
                        "description": (
                            "Optional upfront amount invested now. "
                            "Pass 0 for a monthly-only plan."
                        ),
                    },
                    "monthly_contribution": {
                        "type": "number",
                        "minimum": 0,
                        "description": (
                            "Optional amount added every month, on "
                            "top of the upfront amount. Omit or pass "
                            "0 for a pure lump sum."
                        ),
                    },
                    "contribution_months": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 600,
                        "description": (
                            "How many months the monthly "
                            "contribution is paid. Defaults to the "
                            "saved horizon. Only used when "
                            "monthly_contribution is set."
                        ),
                    },
                },
                "required": [],
            },
        },
    },
]


def _dispatch(name: str, arguments: dict, profile):
    """Run one tool call and return (result, updated_profile).

    Args:
        name: The tool name requested by the model.
        arguments: Parsed JSON arguments for the call.
        profile: The current saved profile dict, or None.

    Returns:
        A (result, profile) tuple. result is a JSON-serializable
        dict fed back to the model. profile is returned so a
        successful save can update the tier the later tools read.

    Raises:
        UnknownToolError: the name is not a registered tool.
    """
    if name == "save_investor_profile":
        try:
            result = save_investor_profile(**arguments)
        except Exception as exc:  # pydantic/ValueError -> recover
            return {"error": f"Invalid profile: {exc}"}, profile
        return result, result["profile"]

    if name == "get_model_portfolio":
        if profile is None:
            return (
                {
                    "error": (
                        "No investor profile saved yet. Call "
                        "save_investor_profile first."
                    )
                },
                profile,
            )
        return get_model_portfolio(profile["risk_tolerance"]), profile

    if name == "project_returns":
        if profile is None:
            return (
                {
                    "error": (
                        "No investor profile saved yet. Call "
                        "save_investor_profile first."
                    )
                },
                profile,
            )
        if profile["goal"] == "short_term":
            return (
                {
                    "skipped": (
                        "Projections are not shown for short-term "
                        "goals; this money should stay low-risk and "
                        "liquid."
                    )
                },
                profile,
            )
        monthly = arguments.get("monthly_contribution") or 0.0
        # A monthly-only plan is legitimate, so an explicit
        # principal of 0 must survive; only a missing principal
        # falls back to the illustrative default, and only when
        # there is no plan to carry the projection on its own.
        principal = arguments.get("principal")
        if principal is None:
            principal = 0.0 if monthly > 0 else DEFAULT_PRINCIPAL
        years = arguments.get("years", profile["horizon_years"])
        try:
            result = compute_projection(
                profile["risk_tolerance"],
                principal,
                years,
                monthly_contribution=monthly,
            )
        except ValueError as exc:
            return {"error": f"Invalid projection input: {exc}"}, profile
        return result, profile

    if name == "generate_portfolio_report":
        if profile is None:
            return (
                {
                    "error": (
                        "No investor profile saved yet. Call "
                        "save_investor_profile first."
                    )
                },
                profile,
            )
        tier = profile["risk_tolerance"]
        detailed = get_model_portfolio(tier)["detailed"]
        monthly = arguments.get("monthly_contribution") or 0.0
        principal = arguments.get("principal")
        if principal is None:
            principal = 0.0 if monthly > 0 else DEFAULT_PRINCIPAL
        # The sheet defaults to contributing for the saved horizon,
        # matching project_returns, so the export and the band
        # describe the same plan unless the model says otherwise.
        months = arguments.get("contribution_months")
        if months is None:
            months = profile["horizon_years"] * 12
        try:
            result = generate_portfolio_report(
                detailed,
                principal,
                tier,
                monthly_contribution=monthly,
                contribution_months=months,
            )
        except Exception as exc:  # openpyxl/value errors -> recover
            return (
                {"error": f"Could not build report: {exc}"},
                profile,
            )
        return result, profile

    raise UnknownToolError(f"Unregistered tool: {name!r}")


def _assistant_message(message) -> dict:
    """Rebuild the assistant turn (with tool_calls) for the convo."""
    return {
        "role": "assistant",
        "content": message.content or "",
        "tool_calls": [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.function.name,
                    "arguments": call.function.arguments,
                },
            }
            for call in message.tool_calls
        ],
    }


def _tool_message(call_id: str, result: dict) -> dict:
    """Build the tool result turn the model reads next.

    Underscore-prefixed keys are UI-only and never sent to the
    model: they hold data the model neither needs nor can consume
    (e.g. generate_portfolio_report puts the .xlsx bytes under
    "_download" for the app's download button). The model reads the
    public summary; the app reads the private keys from tool_results.
    """
    public = {
        key: value
        for key, value in result.items()
        if not key.startswith("_")
    }
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "content": json.dumps(public),
    }


def run_tool_conversation(
    messages: list[dict],
    profile=None,
    model: str = DEFAULT_MODEL,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    max_iterations: int = MAX_ITERATIONS,
    on_profile_saved=None,
) -> dict:
    """Drive one tool-calling turn to a final text answer.

    The model may call zero or more tools before answering. Each
    tool result is fed back and the loop continues until the model
    replies without a tool call.

    Args:
        messages: OpenAI-format conversation so far (system + user
            turns, and any earlier history).
        profile: The saved profile dict, or None if not onboarded.
        model: OpenRouter model ID.
        max_tokens: Hard cap per model call.
        max_iterations: Safety bound on tool rounds.
        on_profile_saved: Optional callback invoked with the saved
            profile dict when save_investor_profile succeeds, so the
            app can persist it to session_state.

    Returns:
        A dict with the final "text", the "profile" in force at the
        end (possibly updated by a save), and "tool_results": an
        ordered list of {"name", "result"} for the app to render
        (e.g. the Portfolio Lab reads the allocation/projection
        result directly).

    Raises:
        UnknownToolError: the model requested an unregistered tool.
        ToolLoopError: max_iterations was exceeded.
        LLMTruncatedError / LLMCallError: from the guarded LLM call.
    """
    convo = list(messages)
    current_profile = profile
    tool_results = []

    for _ in range(max_iterations):
        message = chat_completion_with_tools(
            convo, TOOL_SCHEMAS, model, max_tokens
        )
        calls = getattr(message, "tool_calls", None)
        if not calls:
            return {
                "text": message.content or "",
                "profile": current_profile,
                "tool_results": tool_results,
            }

        convo.append(_assistant_message(message))
        for call in calls:
            try:
                arguments = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError as exc:
                result = {"error": f"Invalid JSON arguments: {exc}"}
            else:
                result, current_profile = _dispatch(
                    call.function.name, arguments, current_profile
                )
                if (
                    call.function.name == "save_investor_profile"
                    and "profile" in result
                    and on_profile_saved is not None
                ):
                    on_profile_saved(result["profile"])

            tool_results.append(
                {"name": call.function.name, "result": result}
            )
            convo.append(_tool_message(call.id, result))

    raise ToolLoopError(
        f"Tool loop exceeded max_iterations={max_iterations}."
    )
