"""Onboarding wizard for Portfolio Coach (Tool 1 UI).

A button-triggered, structured questionnaire that collects the six
onboarding signals, then hands a structured payload to a completion
callback. The callback is where the app routes the payload through
the agent, so the LLM can normalize any "Other" free text and call
the save_investor_profile tool. A direct-save default is provided so
this panel is usable before the agent layer exists.

Modes:
- Fresh onboarding (edit=False): all fields at their defaults.
- Edit (edit=True): the four stored fields are pre-filled from the
  saved profile so the user tweaks rather than re-enters. The two
  behavioral answers are not stored (see tools.profile.Profile), so
  they are answered again; within a session the radios still hold
  the user's
  previous pick. Pre-fill runs once per edit (onb_prefilled guard)
  so in-progress changes are not overwritten on rerun.

Design:
- Multiple-choice first. Every field maps to a fixed vocabulary, so
  the stored profile is enum-only (whitelist sanitization). "Other"
  is a terminal option; its free text is display-only and is never
  sent to a prompt as an instruction.
- Single reactive page (not st.form) so the conditional "Other" text
  boxes and the region disclaimer appear the instant they apply.
- All widget keys live under the "onb_" namespace.

UI copy is English to match the EU-investor persona and the
English-only KB; localize by editing the *_OPTIONS labels/captions.
"""

import streamlit as st

from tools.profile import (
    region_disclaimer,
    save_investor_profile,
    store_profile,
)
from ui.logo import render_hero

# Each option is (enum_value, label, caption). Captions render under
# the choice via st.radio(captions=...).
GOAL_OPTIONS = [
    ("retirement", "Retirement",
     "A long-term nest egg, decades away."),
    ("house", "House down payment",
     "Saving toward buying a home."),
    ("wealth_growth", "Grow my wealth",
     "Build capital with no fixed target date."),
    ("short_term", "A short-term goal",
     "Money for the next few years, e.g. seed money, "
     "a wedding, or a car."),
    ("other", "Other",
     "Something else, tell us briefly below."),
]

REGION_OPTIONS = [
    ("EU", "Europe (EU / UCITS)",
     "EU-domiciled ETFs and UCITS rules."),
    ("US", "United States",
     "US-domiciled products and rules."),
    ("Asia", "Asia-Pacific",
     "Asia-Pacific markets."),
    ("other", "Somewhere else",
     "Any other region, reference-only guidance."),
]

EXPERIENCE_OPTIONS = [
    ("beginner", "Beginner",
     "New to investing."),
    ("intermediate", "Intermediate",
     "Comfortable with ETFs and some experience."),
    ("advanced", "Advanced",
     "Experienced across several asset classes."),
]

REACTION_OPTIONS = [
    ("sell_all", "Sell most or all of it",
     "Stop the losses."),
    ("sell_half", "Sell about half",
     "Cut the risk meaningfully."),
    ("trim", "Trim a little, mostly hold",
     "Shed maybe a quarter, keep the rest."),
    ("hold", "Hold everything and wait",
     "Ride it out unchanged."),
    ("buy_more", "Buy more",
     "Add while prices are down."),
]

DRAWDOWN_OPTIONS = [
    ("le_10", "Up to about 10%",
     "A larger drop would keep me up at night."),
    ("le_20", "Up to about 20%",
     "Uncomfortable beyond that."),
    ("le_35", "Up to about 35%",
     "I can stomach a deep drop."),
    ("ge_50", "50% or more",
     "Temporary drops don't rattle me."),
]

# Value-holding widget keys, cleared by reset_onboarding_state().
_WIZARD_WIDGET_KEYS = (
    "onb_goal",
    "onb_goal_other",
    "onb_horizon",
    "onb_region",
    "onb_region_other",
    "onb_experience",
    "onb_reaction",
    "onb_drawdown",
)


def _radio(label, options, key, help_text=None):
    """Render a captioned radio and return the selected enum value."""
    values = [v for v, _, _ in options]
    labels = {v: lab for v, lab, _ in options}
    captions = [cap for _, _, cap in options]
    return st.radio(
        label,
        values,
        format_func=lambda v: labels[v],
        captions=captions,
        key=key,
        help=help_text,
    )


def _prefill(profile):
    """Seed the four stored fields into their widget keys.

    Called once when entering edit mode. The two behavioral answers
    are not stored, so they are not seeded here.
    """
    st.session_state["onb_goal"] = profile["goal"]
    st.session_state["onb_horizon"] = profile["horizon_years"]
    st.session_state["onb_region"] = profile["region"]
    st.session_state["onb_experience"] = profile["experience_level"]


def start_edit():
    """Enter edit mode: keep the profile, trigger a fresh pre-fill."""
    st.session_state["onb_edit"] = True
    st.session_state.pop("onb_prefilled", None)


def cancel_edit():
    """Leave edit mode without changing the saved profile."""
    for key in ("onb_edit", "onb_prefilled"):
        st.session_state.pop(key, None)


def reset_onboarding_state():
    """Clear the profile, all wizard widget state, and flags.

    Used by "Start over" so the wizard reopens at its defaults
    rather than the last selections.
    """
    keys = list(_WIZARD_WIDGET_KEYS) + [
        "profile",
        "onb_edit",
        "onb_prefilled",
        "skip_onboarding",
    ]
    for key in keys:
        st.session_state.pop(key, None)


def _default_on_complete(payload):
    """Save directly, bypassing the agent (pre-agent fallback).

    The production wiring should instead pass payload to the agent so
    the LLM normalizes any goal "Other" note and calls the
    save_investor_profile tool. Here we call the tool core directly;
    goal "other" relies on horizon, so no normalization is required
    for a correct save.
    """
    result = save_investor_profile(
        goal=payload["goal"],
        horizon_years=payload["horizon_years"],
        region=payload["region"],
        experience_level=payload["experience_level"],
        reaction=payload["reaction"],
        drawdown_tolerance=payload["drawdown_tolerance"],
    )
    store_profile(result["profile"])
    return result["profile"]


def render_onboarding(on_complete=None, edit=False):
    """Render the onboarding wizard.

    Args:
        on_complete: Called with the payload when the user confirms.
            Payload keys: goal, goal_other_text, horizon_years,
            region, region_other_text, experience_level, reaction,
            drawdown_tolerance. The *_other_text values are
            display-only. Defaults to a direct save when None.
        edit: When True, pre-fill the four stored fields from the
            saved profile (once per edit) and relabel the panel.
    """
    if on_complete is None:
        on_complete = _default_on_complete

    if edit and not st.session_state.get("onb_prefilled"):
        profile = st.session_state.get("profile")
        if profile:
            _prefill(profile)
        st.session_state["onb_prefilled"] = True

    if not edit:
        render_hero()
    # st.header, not the section band. The band marks one section
    # inside a long scroll; this is the title of the whole page,
    # and a page cannot be a section of itself.
    st.header(
        "Edit your profile"
        if edit
        else "Let's set up your portfolio first"
    )
    st.caption(
        "Six quick questions, about five minutes. Your answers set "
        "the risk behaviour everything else is built from, so the "
        "coach never has to guess how much risk you can live with."
    )

    st.markdown("**1. What is this money for?**")
    goal = _radio("Goal", GOAL_OPTIONS, "onb_goal")
    goal_other = None
    if goal == "other":
        goal_other = st.text_input(
            "Briefly, what's the goal?", key="onb_goal_other"
        )

    st.markdown("**2. When will you need it?**")
    st.session_state.setdefault("onb_horizon", 10)
    horizon = st.number_input(
        "Horizon (years)",
        min_value=1,
        max_value=100,
        step=1,
        key="onb_horizon",
        help="Under 3 years is treated as short money.",
    )

    st.markdown("**3. Where are you investing from?**")
    region = _radio("Region", REGION_OPTIONS, "onb_region")
    region_other = None
    if region == "other":
        region_other = st.text_input(
            "Which region?", key="onb_region_other"
        )
        disclaimer = region_disclaimer(region)
        if disclaimer:
            st.warning(disclaimer)

    st.markdown("**4. How would you describe your experience?**")
    experience = _radio(
        "Experience", EXPERIENCE_OPTIONS, "onb_experience"
    )

    st.markdown(
        "**5. Your portfolio falls 30% in a month "
        "(a 2008- or COVID-style crash). What would you do?**"
    )
    reaction = _radio("Reaction", REACTION_OPTIONS, "onb_reaction")

    st.markdown(
        "**6. What is the largest temporary drop you could hold "
        "through without selling?**")
    drawdown = _radio(
        "Drawdown tolerance", DRAWDOWN_OPTIONS, "onb_drawdown"
    )

    st.divider()
    if goal == "other" and not (goal_other and goal_other.strip()):
        st.info("Add a short note for your goal to continue.")
        return
    if region == "other" and not (region_other and region_other.strip()):
        st.info("Add your region to continue.")
        return

    save_label = "Save changes" if edit else "Save my profile"
    if st.button(save_label, type="primary", key="onb_save"):
        payload = {
            "goal": goal,
            "goal_other_text": goal_other,
            "horizon_years": int(horizon),
            "region": region,
            "region_other_text": region_other,
            "experience_level": experience,
            "reaction": reaction,
            "drawdown_tolerance": drawdown,
        }
        try:
            on_complete(payload)
        except Exception as exc:  # loud failure, D6 spirit
            st.error(f"Could not save the profile: {exc}")
            return
        if not edit:
            st.session_state["just_onboarded"] = True
        cancel_edit()  # clear edit flags so the gate returns to chat
        st.rerun()
