"""Investor profile tool (Tool 1) for Portfolio Coach.

The onboarding wizard collects six structured signals and hands them
to this module. It validates every field against a fixed vocabulary,
derives risk_tolerance deterministically, and returns a clean profile
dict.

Design notes:
- risk_tolerance is DERIVED, never taken from the LLM (D4). Same
  signals in => same risk out, so the app stays reproducible (D3).
- Validation is a whitelist. Every string field is a Literal enum, so
  any value outside the fixed vocabulary is rejected before it can be
  serialized into a prompt (Sprint 1 finding #3, structural fix).
  "other" is a terminal enum value for goal and region, not free
  text; any "Other" note the user types is display-only and never
  reaches a prompt.
- No Streamlit import at module load. The validation/derivation core
  is pure and unit-testable; the session_state write lives in a thin
  adapter (store_profile) that imports streamlit lazily.
"""

from typing import Literal, Optional, TypedDict

from pydantic import BaseModel, Field

# Fixed vocabularies. Kept as tuples so they can be reused in tests,
# in the wizard, and in the retriever region check. The Literal types
# below MUST stay in sync; a consistency test asserts that.
GOALS = ("retirement", "house", "wealth_growth", "short_term", "other")
REGIONS = ("EU", "US", "Asia", "other")
EXPERIENCE_LEVELS = ("beginner", "intermediate", "advanced")
REACTIONS = ("sell_all", "sell_half", "trim", "hold", "buy_more")
DRAWDOWN_TOLERANCES = ("le_10", "le_20", "le_35", "ge_50")
RISK_TOLERANCES = ("conservative", "moderate", "aggressive")

# Regions with actual knowledge-base coverage. "other" is not here:
# it has no KB, so retrieval runs unfiltered and the app shows a
# reference-only disclaimer instead of silently mapping the user to a
# region we do have.
KB_REGIONS = ("EU", "US", "Asia")

# Below SHORT_HORIZON_MAX years: short money, hard-capped conservative.
# Above MEDIUM_HORIZON_MAX years: adds one capacity point.
SHORT_HORIZON_MAX = 3
MEDIUM_HORIZON_MAX = 7

# Appetite points for the additive band. Two behavioral questions feed
# it: reaction (what would you DO) and drawdown tolerance (how much
# could you STAND). sell_all is absent on purpose: it is a hard cap in
# derive_risk_tolerance, not a score, because revealed panic should
# override horizon rather than be averaged with it (D4).
REACTION_POINTS = {
    "sell_half": 0,
    "trim": 1,
    "hold": 2,
    "buy_more": 3,
}
DRAWDOWN_POINTS = {
    "le_10": 0,
    "le_20": 1,
    "le_35": 2,
    "ge_50": 3,
}

# Shown prominently in chat when region has no KB coverage. Generic on
# purpose: it never echoes the user's free-text region into output.
REGION_DISCLAIMER = (
    "Heads up: this coach only has knowledge-base coverage for the "
    "EU, US, and Asia. The guidance below is drawn from those "
    "frameworks and is for general reference only. Local rules on "
    "taxes, available products, and regulation may differ "
    "substantially, so please verify with a professional in your "
    "own market."
)


class Profile(TypedDict):
    """The stored investor profile.

    The two behavioral inputs are NOT here: they are signals consumed
    to derive risk_tolerance, not stored fields.
    """

    goal: str
    horizon_years: int
    risk_tolerance: str
    region: str
    experience_level: str


class InvestorProfileInput(BaseModel):
    """Arguments passed to save_investor_profile.

    The Literal types make this the sanitization boundary: pydantic
    rejects any value outside the fixed vocabulary, so no free text
    from the conversation reaches the stored profile or the prompt.
    horizon_years is a bounded int for the same reason.
    """

    goal: Literal[
        "retirement", "house", "wealth_growth", "short_term", "other"
    ]
    horizon_years: int = Field(ge=1, le=100)
    region: Literal["EU", "US", "Asia", "other"]
    experience_level: Literal["beginner", "intermediate", "advanced"]
    reaction: Literal[
        "sell_all", "sell_half", "trim", "hold", "buy_more"
    ]
    drawdown_tolerance: Literal["le_10", "le_20", "le_35", "ge_50"]


def derive_risk_tolerance(
    goal: str,
    horizon_years: int,
    reaction: str,
    drawdown_tolerance: str,
) -> str:
    """Derive risk_tolerance from goal, horizon, and behavior.

    Three hard caps come first, each a case where one signal should
    dominate absolutely:
    1. reaction == sell_all: revealed panic overrides horizon,
       otherwise the drawdown question loses its predictive value
       (D4).
    2. goal == short_term: money with a near-term purpose stays low
       risk regardless of appetite.
    3. horizon < SHORT_HORIZON_MAX: money needed within a few years
       should not sit in volatile assets (standard planning advice).

    goal == other has no cap: it falls through to the additive band,
    so an unusual goal is scored on horizon and behavior alone.

    Additive band: appetite (two behavioral answers, 0..6) plus a
    capacity point for a long horizon (0..1); total 0..7.
    """
    if reaction == "sell_all":
        return "conservative"
    if goal == "short_term":
        return "conservative"
    if horizon_years < SHORT_HORIZON_MAX:
        return "conservative"

    appetite = REACTION_POINTS[reaction] + DRAWDOWN_POINTS[
        drawdown_tolerance
    ]
    capacity = 1 if horizon_years > MEDIUM_HORIZON_MAX else 0
    total = appetite + capacity  # 0..7
    if total <= 2:
        return "conservative"
    if total <= 4:
        return "moderate"
    return "aggressive"


def build_profile(data: InvestorProfileInput) -> Profile:
    """Assemble the stored profile from validated input.

    Assumes data already passed pydantic validation. Derives
    risk_tolerance and drops the two behavioral signals, which are
    inputs, not stored fields.
    """
    risk = derive_risk_tolerance(
        data.goal,
        data.horizon_years,
        data.reaction,
        data.drawdown_tolerance,
    )
    return Profile(
        goal=data.goal,
        horizon_years=data.horizon_years,
        risk_tolerance=risk,
        region=data.region,
        experience_level=data.experience_level,
    )


def save_investor_profile(
    goal: str,
    horizon_years: int,
    region: str,
    experience_level: str,
    reaction: str,
    drawdown_tolerance: str,
) -> dict:
    """Tool 1 core: validate signals, return a saved profile.

    Raises pydantic ValidationError on any out-of-vocabulary value or
    out-of-range horizon; the caller surfaces that as an error rather
    than storing a bad profile (loud failure, D6 spirit). This
    function does NOT touch st.session_state; store_profile does, so
    that this core stays pure and unit-testable.

    Returns a dict the LLM can read to phrase its confirmation, e.g.
    "based on your answers I've set you up as a moderate investor".
    """
    data = InvestorProfileInput(
        goal=goal,
        horizon_years=horizon_years,
        region=region,
        experience_level=experience_level,
        reaction=reaction,
        drawdown_tolerance=drawdown_tolerance,
    )
    profile = build_profile(data)
    return {"status": "saved", "profile": profile}


def retrieval_region(region: str) -> Optional[str]:
    """Region to use for KB metadata filtering, or None.

    "other" has no KB coverage, so it maps to None, meaning the
    retriever should run without a region filter (global results).
    The retriever must accept None as "no region filter"; today it
    raises on an unknown region (D21), so this is the contract that
    branch needs to honor.
    """
    return region if region in KB_REGIONS else None


def region_disclaimer(region: str) -> Optional[str]:
    """Return a reference-only disclaimer, or None if KB-covered."""
    if region in KB_REGIONS:
        return None
    return REGION_DISCLAIMER


def store_profile(profile: Profile) -> None:
    """Write the profile into Streamlit server-side session state.

    Kept separate so the validation/derivation core has no Streamlit
    dependency. session_state is server-side, which is itself the
    structural fix for the Sprint 1 client-side tamper finding (D1).
    Called by the app/agent layer after save_investor_profile
    returns, e.g. store_profile(result["profile"]).
    """
    import streamlit as st

    st.session_state["profile"] = profile
