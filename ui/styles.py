"""Shared visual rules for the Streamlit views.

Three views draw the same section band: onboarding, the Portfolio
Lab, and the chat guide. One copy each is how two of them end up a
shade apart six months from now, so they live here.

Nothing in this module imports a view, so any view can import it.
Colour is not chosen here either -- it is read from
.streamlit/config.toml, which stays the single place a colour is
picked.
"""

import streamlit as st


def theme(key):
    """Read a theme value, or name the file that is missing it.

    st.get_option returns None for a key the config never set, and
    None inside an f-string CSS rule renders as `background: None`.
    That is invalid, so the browser silently drops that one
    declaration and keeps the rest of the block. The result is a
    panel with its border and no fill, which looks like a design
    choice rather than a missing file, and nothing anywhere says
    otherwise.

    Args:
        key: A theme option name, without the "theme." prefix.

    Returns:
        The configured value.

    Raises:
        RuntimeError: If the option is unset.
    """
    value = st.get_option(f"theme.{key}")
    if value is None:
        raise RuntimeError(
            f"theme.{key} is not set. The UI reads its colours from "
            ".streamlit/config.toml and does not invent them. The "
            "file is missing, or older than this code."
        )
    return value


def inject_styles():
    """Inject the rules shared by every view. Once per rerun.

    The rules, and why each exists:

    .pc-section    st.subheader renders as bare text, and a view is
                   one long scroll, so nothing marked where a
                   section ended and the next began. A grey band on
                   white was still too close to white to read as a
                   divider, so the accent border does the
                   separating and the fill only holds the title.
    stMetric       Centres the value. NOT enough on its own: the
                   label is a flex row (it carries the help icon),
                   and text-align does not move a flex child, which
                   is why the labels stayed left while the numbers
                   centred. justify-content is what moves them.
    .pc-typing,    The two chat waiting states. These live here,
    .pc-searching  and not beside the HTML that uses them, because
                   that HTML is swapped through a single st.empty()
                   placeholder: writing the next state REPLACES the
                   previous element, and a <style> block shipped
                   inside it goes out with it. "Working on your
                   answer" borrowed .pc-searching from the element
                   it had just overwritten, so it wore the class
                   with no rule behind it and sat there frozen. A
                   rule on the page cannot be swapped away.
    """
    st.markdown(
        f"""
<style>
.pc-section {{
  background: {theme("secondaryBackgroundColor")};
  border: 2px solid {theme("primaryColor")};
  border-radius: {theme("baseRadius")};
  padding: 0.6rem 0.9rem;
  margin: 2rem 0 0.75rem;
  font-size: 1.15rem;
  font-weight: 600;
}}
[data-testid="stMetric"] {{ text-align: center; }}
[data-testid="stMetricLabel"] {{ justify-content: center; }}
[data-testid="stMetricValue"] {{ justify-content: center; }}
.pc-typing span {{
  display: inline-block;
  width: 7px;
  height: 7px;
  margin-right: 4px;
  border-radius: 50%;
  background: currentColor;
  opacity: 0.35;
  animation: pc-blink 1.2s infinite both;
}}
.pc-typing span:nth-child(2) {{ animation-delay: 0.2s; }}
.pc-typing span:nth-child(3) {{ animation-delay: 0.4s; }}
@keyframes pc-blink {{
  0%, 80%, 100% {{ opacity: 0.25; }}
  40% {{ opacity: 0.9; }}
}}
.pc-searching {{
  animation: pc-pulse 1.4s ease-in-out infinite;
  font-style: italic;
}}
@keyframes pc-pulse {{
  0%, 100% {{ opacity: 0.4; }}
  50% {{ opacity: 1; }}
}}
</style>
""",
        unsafe_allow_html=True,
    )


def section(title):
    """Start a section with a filled header band.

    Args:
        title: The heading text.
    """
    st.markdown(
        f'<div class="pc-section">{title}</div>',
        unsafe_allow_html=True,
    )
