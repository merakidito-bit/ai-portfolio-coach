"""The Portfolio Coach mark, drawn from its equation.

There is no image file here. The mark is a superellipse --
|x|^n + |y|^n = 1 -- and the exponent is the whole shape: at n=2 it
is a circle, at n=1 a diamond, and below 1 the sides pull inward
until four arms are left. _EXPONENT is 0.72.

The curve is generated ONCE and then re-used _RINGS times through
SVG <use>, each copy a little larger, a little further rotated, and
nudged off centre. The nudge is what makes it: without it the
copies nest evenly like a contour map, and with it they crowd to
one side and the stack reads as motion.

Kept apart from ui/styles.py because that module is rules for
Streamlit's own widgets and this is a drawing. They share only the
theme reader, so the mark cannot end up a different violet from the
buttons.
"""

import math

import streamlit as st

from ui.styles import theme

# n < 1 is what bends the sides inward. 0.72 leaves the arms full
# rather than needle-thin; nearer 0.5 and it reads as a cross.
_EXPONENT = 0.72

# Points per curve. 64 is where the arm tips stop looking faceted.
_STEPS = 64

# Copies of the curve. Below ~14 the stack reads as rings; above
# ~30 the strokes merge into a solid mass.
_RINGS = 22

_TAGLINE = ("Ask.", "Adjust.", "Project.")


def _superellipse_path(exponent=_EXPONENT, steps=_STEPS):
    """One closed superellipse of radius 1, as an SVG path.

    Args:
        exponent: The n in |x|^n + |y|^n = 1.
        steps: Points around the curve.

    Returns:
        An SVG path "d" string, centred on the origin.
    """
    points = []
    for index in range(steps):
        angle = 2 * math.pi * index / steps
        cos_t, sin_t = math.cos(angle), math.sin(angle)
        x = math.copysign(abs(cos_t) ** (2 / exponent), cos_t)
        y = math.copysign(abs(sin_t) ** (2 / exponent), sin_t)
        points.append(f"{x:.4f} {y:.4f}")
    return "M" + "L".join(points) + "Z"


_PATH = _superellipse_path()


# Layout, in viewBox units. MAX_SCALE is the curve's radius at the
# arm tips, so the outermost copy reaches exactly that far from its
# centre in every direction: the mark spans CX +/- MAX_SCALE and
# CY +/- MAX_SCALE, and both have to stay inside the box. The first
# version put CY at 118 with MAX_SCALE 118 and sheared the top arm
# off against y=0.
_BOX_W, _BOX_H = 720, 280
_CX_FROM, _CX_TO = 500, 520
_CY_FROM, _CY_TO = 150, 130
_MAX_SCALE = 108


def _rings():
    """The <use> copies: growing, turning, drifting."""
    out = []
    for index in range(_RINGS):
        step = index / (_RINGS - 1)
        # Non-linear so the inner curves stay tight and the outer
        # ones open out, which is what gives the stack depth.
        scale = 18 + (_MAX_SCALE - 18) * (step ** 1.15)
        cx = _CX_FROM + (_CX_TO - _CX_FROM) * step
        cy = _CY_FROM + (_CY_TO - _CY_FROM) * step
        out.append(
            f'<use href="#pc-mark" transform="translate({cx:.1f} '
            f'{cy:.1f}) rotate({-34 * step:.1f}) '
            f'scale({scale:.1f})" '
            f'stroke-opacity="{0.18 + 0.52 * (step ** 2.2):.2f}"/>'
        )
    return "".join(out)


def render_hero():
    """Draw the mark and the tagline. Onboarding only.

    Called before the wizard, and only for a first-time visitor:
    someone editing a saved profile came to change one answer, not
    to be introduced to the product again.
    """
    accent = theme("primaryColor")
    ink = theme("textColor")
    lines = "".join(
        f'<text x="44" y="{110 + 55 * i}" font-size="40" '
        f'font-weight="600" fill="{ink}" '
        'font-family="inherit">'
        f"{word[:-1]}"
        f'<tspan fill="{accent}">.</tspan>'
        "</text>"
        for i, word in enumerate(_TAGLINE)
    )
    # vector-effect sits on the PATH, not on the <g>. It is not an
    # inherited property, so on the group it does nothing and every
    # copy scales its 1px stroke by its own transform -- at
    # scale(108) that is a 108px line, and 22 of them fill the
    # shape in solid. The mark is strokes, so this attribute is the
    # difference between a drawing and a blob.
    st.markdown(
        f'<svg width="100%" viewBox="0 0 {_BOX_W} {_BOX_H}" '
        'role="img" xmlns="http://www.w3.org/2000/svg">'
        "<title>Portfolio Coach</title>"
        f'<defs><path id="pc-mark" d="{_PATH}" fill="none" '
        f'stroke="{accent}" stroke-width="1" '
        'vector-effect="non-scaling-stroke"/></defs>'
        f"{_rings()}{lines}</svg>",
        unsafe_allow_html=True,
    )
