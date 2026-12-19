"""Streamlit entry point for Portfolio Coach.

An onboarding wizard collects the investor profile, then a chat UI
wired to the RAG retriever (rag/retriever.py) and the tool-calling
layer (core/tool_calling.py) answers questions. Each user turn
retrieves KB context, then answers on one of two paths:

  * grounded: the best hit is close enough (retriever's `grounded`
    flag). The chunk text is passed to the model inside an XML tag
    and the answer shows its sources.
  * not grounded: no strong KB match. The model answers from
    general knowledge, says so, and offers an alternative -- an
    honest response to the KB's thin spots, not a flat refusal.

On both paths the turn runs through run_tool_conversation(), so the
model can call the deterministic tools (model portfolio, projection,
.xlsx report) before it answers. The KB explains concepts; the tools
produce this user's numbers. The tier the tools use comes from the
saved profile, never from the model (D34). The turn is blocking:
the model may need a tool round trip before it has any words, so
there is nothing to stream until the end, and a status line covers
the wait instead. ui/tool_render.py draws whatever the tools
returned, and the results are stored on the assistant message so a
rerun redraws the same charts.

Region and query translation: retrieval no longer takes the
question as-is. rag/query_structuring.py reads the region the
question ASKS ABOUT and adds it to the profile's own region, so an
Asia-based investor asking about UCITS reaches the EU sources
without losing the Asian ones (D43). rag/decomposition.py then
gives each half of a compound question its own search, because a
widened filter only makes a source eligible -- similarity still
hands every slot to the closer topic unless the parts are searched
separately (D44). Both layers only ever ADD: the profile region and
the original question's chunks are never dropped, the grounded
verdict is always the original question's (D21), and any failure in
either layer falls back to plain single-query retrieval. The
profile's "other" region has no KB coverage, so it retrieves
unfiltered (all regions plus global) and the app shows a prominent
reference-only notice. Without a profile (skip path) a temporary
sidebar selector supplies the region and doubles as a routing demo:
switch region, watch the sources change.

Error display follows a two-audience rule (D13, "5 minutes, no
guilt"): users see a short friendly notice; the raw message stays
in a collapsed expander for support.

The retrieved context is per-turn and is NOT stored in history:
only user and assistant text persists across turns; each turn's
system prompt is rebuilt fresh.
"""

import time

import streamlit as st

from core.llm import LLMCallError, LLMTruncatedError
from core.tool_calling import (
    ToolLoopError,
    UnknownToolError,
    run_tool_conversation,
)
from prompts.system import build_system_prompt
from core.answer_format import format_answer
from rag.decomposition import retrieve_decomposed
from rag.query_structuring import search_regions
from rag.retriever import PROFILE_REGIONS
from tools.profile import region_disclaimer, retrieval_region
from ui.onboarding import (
    cancel_edit,
    render_onboarding,
    reset_onboarding_state,
    start_edit,
)
from ui.portfolio_lab import render_portfolio_lab
from ui.styles import inject_styles, theme
from ui.tool_render import render_tool_results

# User-facing error texts. Keys map to the failure kinds below.
ERROR_GUIDE = {
    "kb_unavailable": (
        "The knowledge base could not be opened, so I can't look "
        "anything up right now. This usually means the KB has not "
        "been built yet. The technical details are below."
    ),
    "truncated": (
        "The answer was cut off before it could finish. "
        "Nothing is wrong on your side — please try again, "
        "ideally with a shorter or more specific question."
    ),
    "llm_failed": (
        "The AI service returned an unexpected result. "
        "Please try sending your message again."
    ),
    "tool_loop": (
        "I kept looking things up without settling on an answer, "
        "so I stopped rather than spin. Please try asking again, "
        "ideally one question at a time."
    ),
    "tool_bug": (
        "I tried to use a tool that isn't available. This is a bug "
        "on our side, not something you did. The technical details "
        "below will help us fix it."
    ),
    "unexpected": (
        "Something went wrong while contacting the AI service. "
        "You don't need to do anything — just try again. "
        "If this keeps happening, copy the technical details "
        "below and include them when reporting the problem."
    ),
}


def show_error(kind: str, technical_detail: str) -> str:
    """Render a friendly error notice with collapsed technical detail.

    Args:
        kind: Key into ERROR_GUIDE selecting the user-facing text.
        technical_detail: Raw exception text, kept verbatim for
            debugging and support reports.

    Returns:
        The short user-facing text, suitable for conversation history.
    """
    friendly = ERROR_GUIDE[kind]
    st.error(friendly)
    with st.expander("Technical details (for support reports)"):
        st.code(technical_detail)
    return f"[error] {friendly}"


def format_context(chunks) -> str:
    """Join retrieved chunks into the text block for the prompt.

    Each chunk is prefixed with its source_id so the model can tell
    passages apart. The XML wrapper is added later by
    build_system_prompt(); this returns the inner text only.

    Args:
        chunks: Retrieved LangChain Documents (best match first).

    Returns:
        The concatenated context text.
    """
    parts = []
    for doc in chunks:
        source_id = doc.metadata.get("source_id", "unknown")
        parts.append(f"[{source_id}] {doc.page_content}")
    return "\n\n".join(parts)


def format_sources(chunks) -> str:
    """Build a markdown source list from retrieved chunks.

    One line per distinct source (deduplicated by source_id, first
    appearance kept), with a link when a URL is present and the page
    number for PDF hits.

    Args:
        chunks: Retrieved LangChain Documents.

    Returns:
        A markdown string, or "" when there is nothing to cite.
    """
    lines = []
    seen = set()
    for doc in chunks:
        meta = doc.metadata
        source_id = meta.get("source_id", "unknown")
        if source_id in seen:
            continue
        seen.add(source_id)

        title = meta.get("title", source_id)
        url = meta.get("url")
        page = meta.get("page")

        label = f"**{title}** ({source_id})"
        if url:
            label = f"**[{title}]({url})** ({source_id})"
        if page is not None:
            label += f", p.{page}"
        lines.append(f"- {label}")

    if not lines:
        return ""
    return "**Sources**\n" + "\n".join(lines)


def render_message(message: dict, index: int) -> None:
    """Render one stored chat message: text, tools, then sources.

    Tool visuals sit between the model's words and the citations:
    the model says what the numbers mean, the charts show them, and
    the KB sources close the turn.

    Args:
        message: A dict with role, content, and (assistant turns
            only) optional sources markdown and tool_results.
        index: Position in the history, used to build widget keys
            that stay stable across reruns but unique per message.
    """
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        render_tool_results(message.get("tool_results"), index)
        sources = message.get("sources")
        if sources:
            st.caption(sources)


# Three-dot typing indicator. Streamlit has no built-in one, so a
# small CSS keyframe animation is injected. Shown briefly when the
# assistant first appears (BOT_THINK_SECONDS) so the reply has the
# natural beat a real chat app has between the user's message and
# the bot starting -- the rerun split alone is too fast to see.
BOT_THINK_SECONDS = 0.3
TYPING_INDICATOR_HTML = """
<div class="pc-typing"><span></span><span></span><span></span></div>
"""

# Pulsing "searching" label shown while the KB search and the
# model's first-token latency run. The whole line fades in and out
# so the wait reads as active rather than frozen.
SEARCHING_HTML = """
<div class="pc-searching">Searching the knowledge base…</div>
"""

# Theme values, READ rather than repeated. .streamlit/config.toml
# stays the one place a colour is chosen; a hex literal here would
# drift the first time either side moved, and nobody would notice
# until the cards stopped matching the buttons.
ACCENT = theme("primaryColor")
CARD_BG = theme("secondaryBackgroundColor")
CARD_BORDER = theme("borderColor")
CARD_RADIUS = theme("baseRadius")
VIOLET_TINT = theme("violetBackgroundColor")
GOLD = "#F59F00"

# The two views, named once. The sidebar nav and the hub cards
# both render these, so they cannot drift apart.
NAV_LAB = "Portfolio Lab"
NAV_CHAT = "Chat with AI-Coach"

# Example questions for the empty chat. These are lifted from
# rag/inspect_retrieval.py, and that is the point: each one is a
# fixed probe with an "expect" note, so each has been run against
# the real KB and is known to retrieve something. An invented
# example is a question nobody checked, and the one time it has to
# work is the first thing a new user types.
CHAT_EXAMPLES = (
    "Is dollar cost averaging better than investing a lump sum?",
    "What is the difference between physical gold and paper gold?",
    "How are UCITS ETFs taxed for a European investor?",
    "How much of my portfolio should a single stock be?",
)


# The guide is a filled panel with no border. A border would fence
# it off from the rest of the page; the tint alone is enough to say
# "this is the app talking, not a message you sent". The example
# buttons go white against it so they still read as things to
# press.
#
# The avatars are recoloured HERE, by testid, and not by moving
# redColor / orangeColor in the theme. Those two slots are what
# st.error and st.warning are built from: repainting the palette to
# fix an avatar would quietly restyle every failure message in the
# app.
CHAT_CSS = f"""
<style>
.st-key-chat_guide {{
  background: {VIOLET_TINT};
  border-radius: {CARD_RADIUS};
  padding: 1.5rem 1.75rem 1rem;
}}
.st-key-chat_guide button {{
  background: #FFFFFF;
  border-color: {CARD_BORDER};
}}
[data-testid="stChatMessageAvatarUser"] {{
  background-color: {GOLD};
  color: #FFFFFF;
}}
[data-testid="stChatMessageAvatarAssistant"] {{
  background-color: {ACCENT};
  color: #FFFFFF;
}}
</style>
"""


def render_chat_guide() -> None:
    """Show what the chat can do, until the first question.

    Shown only on an empty conversation. A coach that opens on a
    blank box asks the user to guess both what it knows and how to
    phrase it; the examples answer the first and demonstrate the
    second. It disappears once there is history, so it costs a
    returning user nothing.

    The panel is keyed so CHAT_CSS can fill it; st.container's own
    border is off, because the fill does the work.
    """
    with st.container(key="chat_guide", border=False):
        st.markdown(
            f"### Welcome to {NAV_CHAT}\n\n"
            "Your RAG-powered AI Coach is here to guide you through "
            "investing in a clear and friendly way.\n\n"
            "**Ask a question and explore ideas:**"
        )
        for row_start in (0, 2):
            for column, example in zip(
                st.columns(2), CHAT_EXAMPLES[row_start:row_start + 2]
            ):
                if column.button(
                    example,
                    key=f"ex_{row_start}_{example[:12]}",
                    use_container_width=True,
                ):
                    st.session_state.messages.append(
                        {"role": "user", "content": example}
                    )
                    st.rerun()
        st.markdown(
            "**Or explore your portfolio right here, at your own "
            "pace:**\n\n"
            "Ask for a portfolio view or a projection, and your AI "
            "Coach will use the same reliable tools as the "
            f"{NAV_LAB} to create clear charts for you. If you'd like, "
            "it can also generate an .xlsx report directly in the chat."
        )


# First-run hub cards. st.container(key=...) puts an st-key-<key>
# class on the wrapper, which is the only supported hook for
# styling a whole container -- without it a card would have to be
# hand-built in raw HTML and could not hold a real Streamlit
# button.
#
# The Lab card is filled and the chat card is not. That is a
# recommendation, not decoration: the Lab is deterministic Python,
# so it is the honest first stop for someone who has just told us
# their risk answers.
HUB_CSS = f"""
<style>
.st-key-card_lab, .st-key-card_chat {{
  border-radius: {CARD_RADIUS};
  padding: 1.25rem 1.25rem 0.9rem;
  height: 100%;
}}
.st-key-card_lab {{
  background: {ACCENT};
  border: 1px solid {ACCENT};
}}
.st-key-card_lab .pc-card-desc,
.st-key-card_lab .pc-card-title {{ color: #FFFFFF; }}
.st-key-card_lab button {{
  background: #FFFFFF;
  border-color: #FFFFFF;
  color: {ACCENT};
}}
.st-key-card_chat {{
  background: {CARD_BG};
  border: 1px solid {CARD_BORDER};
}}
.pc-card-desc {{
  font-size: 0.88rem;
  line-height: 1.5;
  margin: 0;
  opacity: 0.9;
}}
.pc-card-title {{
  font-size: 1.5rem;
  font-weight: 600;
  margin: 0.75rem 0 1.1rem;
}}
</style>
"""

# Content width. Streamlit ships two layouts and neither fits.
# "centered" caps the main column at 736px, too narrow for the Lab's
# four-column table and for two hub cards side by side. "wide"
# removes the cap, and the donut ends up floating in an empty
# 1500px field. So the layout is wide and the cap is set here.
# One number, tuned by eye: raise it for roomier cards, lower it
# for shorter chat lines.
CONTENT_MAX_WIDTH = "860px"

# Both selectors on purpose. The testid is Streamlit's stable
# contract; the class is the long-standing one. Each has moved
# across releases at some point, and together they cost nothing.
#
# stBottomBlockContainer is the third: the chat input is not inside
# the main block, it is pinned to the bottom of the window in a
# container of its own, so capping the main column left the input
# running the full width of the screen under a 860px conversation.
CONTENT_WIDTH_CSS = f"""
<style>
[data-testid="stMainBlockContainer"],
[data-testid="stBottomBlockContainer"],
.block-container {{
  max-width: {CONTENT_MAX_WIDTH};
}}
</style>
"""

# Shown once the KB search is done and the turn is with the model.
# The turn is blocking (the model may run tools before it produces
# any words), so the label reuses the same pulse to say the wait is
# still active rather than stuck.
WORKING_HTML = """
<div class="pc-searching">Working on your answer…</div>
"""


st.set_page_config(page_title="Portfolio Coach", layout="wide")
st.markdown(CONTENT_WIDTH_CSS, unsafe_allow_html=True)
inject_styles()
st.title("Portfolio Coach")
st.caption("RAG-grounded chat. Ask about ETFs, allocation, risk.")

# Onboarding gate (journey, section 3): profile first, then chat.
# The wizard shows when no profile exists yet (and onboarding was
# not skipped), OR when the user chose to edit an existing profile.
# A skip path keeps the app demoable, falling back to the temporary
# sidebar region selector below.
editing = bool(st.session_state.get("onb_edit"))
show_wizard = editing or (
    "profile" not in st.session_state
    and not st.session_state.get("skip_onboarding")
)
if show_wizard:
    with st.sidebar:
        if editing:
            st.subheader("Editing profile")
            st.caption("Update your answers, then save.")
            if st.button("Cancel", key="onb_cancel"):
                cancel_edit()
                st.rerun()
        else:
            st.subheader("New here?")
            st.caption(
                "Set up a quick profile, or skip straight to asking."
            )
            if st.button("Skip and just ask →", key="onb_skip"):
                st.session_state["skip_onboarding"] = True
                st.rerun()
    render_onboarding(edit=editing)
    st.stop()

# Resolve the active region. With a profile, region comes from it
# (tool 1 replaces the temporary selector, section 9 "Next up" #1).
# Without one (skip path), the temporary selector supplies it.
profile = st.session_state.get("profile")
if profile:
    with st.sidebar:
        st.subheader("Your profile")
        st.markdown(
            f"- Goal: **{profile['goal']}**\n"
            f"- Horizon: **{profile['horizon_years']}y**\n"
            f"- Risk: **{profile['risk_tolerance']}**\n"
            f"- Region: **{profile['region']}**\n"
            f"- Experience: **{profile['experience_level']}**"
        )
        edit_col, reset_col = st.columns(2)
        if edit_col.button(
            "Edit profile",
            key="onb_edit_btn",
            use_container_width=True,
        ):
            start_edit()
            st.rerun()
        if reset_col.button(
            "Start over",
            key="onb_startover_btn",
            use_container_width=True,
        ):
            reset_onboarding_state()
            st.rerun()
    region_value = profile["region"]
else:
    with st.sidebar:
        st.subheader("Investor context (temporary)")
        region_value = st.selectbox(
            "Region",
            PROFILE_REGIONS,
            help=(
                "Placeholder for the profile set during onboarding. "
                "Drives which region-specific KB sources are searched."
            ),
        )
        if st.button("Set up a profile instead", key="onb_start"):
            st.session_state.pop("skip_onboarding", None)
            st.rerun()

def go_to(view: str) -> None:
    """Switch view and leave the first-run hub for good."""
    st.session_state["view"] = view
    st.session_state.pop("just_onboarded", None)
    st.rerun()


# View routing: chat (default) or the Portfolio Lab. The Lab
# needs a saved profile, so its nav appears only when one
# exists. It calls the pure tools directly (D10) -- no LLM
# round-trip for slider tweaks.
st.session_state.setdefault("view", "chat")
if profile:
    with st.sidebar:
        st.subheader("View")
        # Stacked, not side by side. The names match the hub cards
        # (one thing, one name) and they do not fit two-up in a
        # sidebar -- "Portfolio Lab" was already wrapping mid-name.
        #
        # The view you are IN is the filled one. type="primary" is
        # Streamlit's own accent fill, so it is the same violet the
        # hub card uses, from the same config, with no CSS. Filling
        # both would spend the accent on nothing: a nav's first job
        # is to answer "where am I", and two identical buttons do
        # not answer it.
        # On the hub nothing has been chosen yet -- "view" is still
        # its default -- so filling the Chat button would highlight
        # a page the user never picked. The hub's filled card
        # recommends the Lab; the nav says the same thing.
        here = st.session_state["view"]
        if st.session_state.get("just_onboarded"):
            here = "lab"
        if st.button(
            NAV_LAB,
            key="nav_lab",
            use_container_width=True,
            type="primary" if here == "lab" else "secondary",
        ):
            go_to("lab")
        if st.button(
            NAV_CHAT,
            key="nav_chat",
            use_container_width=True,
            type="primary" if here == "chat" else "secondary",
        ):
            go_to("chat")

# First-time choice right after onboarding. Same names as the
# sidebar nav (one thing, one name). just_onboarded is READ here
# (not popped) and cleared only when a choice is made, so the
# button click's rerun re-enters this block and the click counts.
if st.session_state.get("just_onboarded"):
    st.success("Your profile has been successfully saved.")
    st.markdown(HUB_CSS, unsafe_allow_html=True)
    lab_col, chat_col = st.columns(2)
    with lab_col:
        with st.container(key="card_lab", border=True):
            st.markdown(
                '<p class="pc-card-desc">View and adjust your '
                "portfolio, and see how it lines up with your "
                "financial goals. Every number is computed here, "
                'not written by a model.</p>'
                f'<div class="pc-card-title">{NAV_LAB}</div>',
                unsafe_allow_html=True,
            )
            if st.button(
                "Open the Lab",
                key="post_onb_lab",
                use_container_width=True,
            ):
                go_to("lab")
    with chat_col:
        with st.container(key="card_chat", border=True):
            st.markdown(
                '<p class="pc-card-desc">Ask about funds, '
                "allocation and risk. Answers are grounded in a "
                "curated knowledge base and cite their sources. "
                'The coach can pull up your portfolio too.</p>'
                f'<div class="pc-card-title">{NAV_CHAT}</div>',
                unsafe_allow_html=True,
            )
            if st.button(
                "Start a chat",
                key="post_onb_chat",
                use_container_width=True,
            ):
                go_to("chat")
    st.stop()

if st.session_state["view"] == "lab":
    render_portfolio_lab()
    st.stop()

# A region with no KB coverage ("other") gets a prominent,
# persistent reference-only notice and retrieves without a region
# filter. retrieval_region() maps "other" -> None, which
# search_regions() passes straight through to retrieve().
region_notice = region_disclaimer(region_value)
if region_notice:
    st.warning(region_notice)
profile_region = retrieval_region(region_value)

# Conversation state holds only user/assistant turns. The system
# prompt is rebuilt each turn (grounded vs not), so it is never
# stored here.
if "messages" not in st.session_state:
    st.session_state.messages = []

st.markdown(CHAT_CSS, unsafe_allow_html=True)

# The guide gets a placeholder of its own, and the placeholder is
# created on EVERY run whether or not the guide goes in it. Without
# one, answering the first question left the guide's tail on screen,
# greyed, for the whole turn: the script blocks on the model, so
# Streamlit paints what the new run has produced so far and leaves
# the rest of the previous run below it until the run ends. A slot
# that renders empty clears that content in the first millisecond,
# long before the model is asked anything.
guide_slot = st.empty()
if not st.session_state.messages:
    with guide_slot.container():
        render_chat_guide()

for position, stored in enumerate(st.session_state.messages):
    render_message(stored, position)

if user_input := st.chat_input("Ask your Portfolio Coach..."):
    # Cycle 1: record the user turn and rerun so it paints on its
    # own before the assistant starts. This is what gives the
    # natural gap real chat apps have between send and reply --
    # without the rerun, user and assistant render in one pass and
    # appear simultaneously.
    st.session_state.messages.append(
        {"role": "user", "content": user_input}
    )
    st.rerun()

# Cycle 2: if the last turn is an unanswered user message, answer
# it. This runs AFTER the history loop above has painted, so the
# user message is already on screen when the assistant begins.
messages = st.session_state.messages
if messages and messages[-1]["role"] == "user":
    query = messages[-1]["content"]
    answered = False
    with st.chat_message("assistant"):
        sources_md = ""
        tool_results = []
        # A status line that stays visible through the KB search
        # and the whole tool-calling round trip. The turn is
        # blocking (the model may call tools before it has any
        # words), so this is the only progress the user sees --
        # it is cleared by the rerun below.
        status = st.empty()
        try:
            # Brief typing indicator so the bot's arrival has a
            # visible beat before work begins, then switch to the
            # search status. The user turn is already committed
            # (cycle 1), so this pause never blocks their input.
            status.markdown(
                TYPING_INDICATOR_HTML, unsafe_allow_html=True
            )
            time.sleep(BOT_THINK_SECONDS)
            status.markdown(
                SEARCHING_HTML, unsafe_allow_html=True
            )
            # Query structuring (D43) then decomposition (D44):
            # search_regions() widens the filter to cover both the
            # investor's region and the one the question asks
            # about, and retrieve_decomposed() gives each half of
            # a compound question its own search. The grounded
            # verdict still comes from the original question (D21)
            # and every failure falls back to plain retrieval.
            regions = search_regions(query, profile_region)
            result = retrieve_decomposed(query, regions)

            # C policy: ground the answer when the best hit is
            # close enough, otherwise answer generally with an
            # alternative. Context is None on the ungrounded path.
            context_text = (
                format_context(result.chunks)
                if result.grounded
                else None
            )
            system_prompt = build_system_prompt(
                context_text, with_tools=True
            )

            # Assemble this turn's request: fresh system prompt +
            # stored history (text only, no past sources, context,
            # or tool results -- each turn's numbers are recomputed
            # by the tools, never remembered from a past answer).
            api_messages = [
                {"role": "system", "content": system_prompt}
            ]
            for stored in messages:
                api_messages.append(
                    {
                        "role": stored["role"],
                        "content": stored["content"],
                    }
                )

            status.markdown(WORKING_HTML, unsafe_allow_html=True)

            # Hand the turn to the tool-calling layer: the model
            # answers directly or calls tools first (D34 -- the
            # tier comes from the profile, never from the model).
            # on_profile_saved persists a profile the model saves
            # mid-chat, so the skip path can onboard by talking.
            def save_profile_to_session(saved):
                """Persist a model-saved profile to the session."""
                st.session_state["profile"] = saved

            turn = run_tool_conversation(
                api_messages,
                profile=profile,
                on_profile_saved=save_profile_to_session,
            )
            # Structured output (D48): the tool loop keeps its
            # free-text answer, then the schema reshapes it and
            # Python renders the markdown, so the bullets are a
            # for-loop rather than a choice the model remakes
            # every run (D47). Returns the original text
            # untouched on any failure, including a formatter
            # that dropped one of the context's figures.
            answer = format_answer(turn["text"])
            tool_results = turn["tool_results"]

            if result.grounded:
                sources_md = format_sources(result.chunks)
            answered = True

        except RuntimeError as e:
            status.empty()
            answer = show_error("kb_unavailable", str(e))
        except LLMTruncatedError as e:
            status.empty()
            answer = show_error("truncated", str(e))
        except ToolLoopError as e:
            status.empty()
            answer = show_error("tool_loop", str(e))
        except UnknownToolError as e:
            status.empty()
            answer = show_error("tool_bug", str(e))
        except LLMCallError as e:
            status.empty()
            answer = show_error("llm_failed", str(e))
        except Exception as e:
            status.empty()
            answer = show_error("unexpected", str(e))

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": sources_md,
            "tool_results": tool_results,
        }
    )
    # On success nothing was drawn above except the status line:
    # the answer is rendered by the rerun, through the same history
    # path every later rerun uses. That keeps one render path for
    # charts and download buttons (whose widget keys must stay
    # stable across reruns) instead of a live copy plus a history
    # copy of the same turn. On error we do NOT rerun: the live
    # st.error + expander cannot be replayed by render_message.
    if answered:
        st.rerun()
