"""Return projection (Tool 3) for Portfolio Coach.

Deterministic 3-scenario compound projection keyed on the derived
risk_tolerance tier (D5, D10: pure function + thin wrapper). The LLM
does not invent projections; it calls compute_projection() and
presents the returned band. Same tier + inputs in => same band out
(D3).

Two-layer design (D29): allocation.py owns the WEIGHTS via
projection_weights() (equity_core / equity_satellite / bonds_long /
bonds_short / cash); this module owns the NUMBERS (capital-market
assumptions per class) and the band math. Neither authors the
other's data, so they cannot drift. CMA is validated at import
against the projection classes, so a missing or extra class fails
on load, not at runtime (D6 spirit).

Method (kept deliberately simple, D5):
- Portfolio expected return = weighted sum of class returns.
- Portfolio volatility = weighted AVERAGE of class volatilities. No
  diversification benefit is assumed, so the band is intentionally
  wide. This overstates volatility slightly, which is the
  conservative direction for an educational projection and avoids
  claiming a correlation structure the app cannot defend. Not Monte
  Carlo.
- Three annual rates: expected, expected +/- 0.5 * volatility.
- Each rate is applied to an upfront amount plus an optional stream
  of monthly contributions.

Contributions (D41). One model covers the three plans a retail
investor actually has: lump sum only (monthly_contribution = 0),
lump sum plus a monthly plan, and monthly only (principal = 0). The
convention matches the mainstream ETF savings-plan calculators
(iShares, Invesco, Vanguard): the upfront amount goes in at the
start, contributions are paid at the END of each month, and they run
for the whole horizon unless contribution_months stops them early.
End-of-month contributions earn one month less than start-of-month
ones would -- the conservative direction, matching the volatility
choice above.

Two honesty rules the contribution model must not break:
- Contributions raise the final value because they add CAPITAL, not
  because monthly investing earns a better rate. The same three
  rates apply to every euro. total_contributed and growth are
  returned separately so the UI can show what the investor paid in
  versus what the market added; a bigger end value with no growth
  split would read as a better return, which would be false.
- A constant-rate band cannot show DCA's real benefit (spreading
  entry prices narrows the spread of outcomes). This band says
  "what if the annual rate were exactly r every year", so it must
  never be read as DCA reducing risk.

The returned dict carries the assumptions and their citation so the
UI can display them next to the chart, which D5 requires: a
projection band must never appear without its assumptions.

region does not affect the numbers (asset-class CMAs are
region-agnostic in this educational model), matching allocation.py.

This module is a plain function. It becomes a callable tool when the
tool-calling layer (core/tool_calling.py) registers it with the LLM
as project_returns; that layer is LLM function calling, not an
autonomous agent (D31).
"""

from tools.allocation import PROJECTION_CLASS, projection_weights

# The authored CMA table: long-run nominal (before-inflation)
# capital-market assumptions per projection class, region-agnostic
# and educational. This is the ONLY place the projection numbers
# live (allocation.py owns the weights). Confirmed values; retune
# here and record the change. cash is modeled as a low-yield global
# cash reserve, not a specific savings/money-market product.
CMA = {
    "equity_core": {"return": 0.070, "volatility": 0.150},
    "equity_satellite": {"return": 0.070, "volatility": 0.200},
    "bonds_long": {"return": 0.040, "volatility": 0.080},
    "bonds_short": {"return": 0.030, "volatility": 0.025},
    "cash": {"return": 0.0075, "volatility": 0.0025},
}

# Short per-class notes for the UI (shown beside the chart). Kept
# apart from CMA so the CMA validator can require exactly the
# numeric keys; merged into the returned view only.
CLASS_NOTES = {
    "equity_core": (
        "Broad global market ETFs; the market's return and risk."
    ),
    "equity_satellite": (
        "Sector, thematic, or single-stock tilt. Same expected "
        "return as the broad market, but higher volatility: "
        "concentration adds idiosyncratic risk, which is not "
        "rewarded with extra expected return. Generally suited to "
        "advanced investors; keep it small at intermediate "
        "experience, and core-only is reasonable for beginners."
    ),
    "bonds_long": (
        "Long / intermediate-term nominal bonds; higher duration "
        "risk."
    ),
    "bonds_short": "Short-term nominal bonds; low duration.",
    "cash": (
        "Typical retail bank deposit yield, well below policy or "
        "T-bill rates; most retail savers hold cash in low-interest "
        "accounts rather than money-market instruments."
    ),
}

# Half a standard deviation on each side of the expected return
# defines the band edges (D5). One knob, named so a reviewer can
# see the band is a fixed simplification, not a fitted number.
BAND_SIGMA = 0.5

# Rounding for the returned dict. Money to cents; rates kept at six
# decimals so the reported rate reproduces the reported values
# exactly (series is built from the rounded rates).
MONEY_DP = 2
RATE_DP = 6

# Assumptions shown next to the chart (D5). Plain language, because
# the reader is the investor, not a quant.
ASSUMPTIONS = (
    "Educational projection, not a forecast or a guarantee.",
    "Returns are nominal (before inflation).",
    "The upfront amount is invested at the start; any monthly "
    "contribution is paid at the end of each month and runs for the "
    "whole horizon unless you stop it earlier.",
    "Contributions grow the end value by adding money, not by "
    "earning a better return: the same rates apply to every euro. "
    "Compare the end value with what you paid in.",
    "Bands are the expected annual return plus or minus half the "
    "portfolio volatility, compounded — a simplified band, not a "
    "Monte Carlo simulation.",
    "Because every year uses the same rate, the band does not show "
    "the way spreading purchases over time narrows the range of "
    "real-world outcomes.",
    "Portfolio volatility is a weighted average of the asset-class "
    "volatilities; no diversification benefit is assumed, so the "
    "band is intentionally wide.",
)

# Citation basis for the CMA numbers (D5 requires the assumptions be
# attributable). Long-run averages, region-agnostic, educational.
SOURCES = (
    "Long-run nominal capital-market assumptions "
    "(educational, region-agnostic long-run averages).",
)


def _projection_classes() -> tuple:
    """The projection classes, in allocation.py's canonical order.

    Derived from allocation.PROJECTION_CLASS so this module never
    hard-codes a second copy of the class list that could drift.
    """
    order = []
    for cls in PROJECTION_CLASS.values():
        if cls not in order:
            order.append(cls)
    return tuple(order)


PROJECTION_CLASSES = _projection_classes()


def _validate_cma() -> None:
    """Fail at import if the CMA table is inconsistent.

    Checks the CMA and the per-class notes cover exactly the
    projection classes, that each CMA row has just return and
    volatility, and that volatility is non-negative. A bad edit then
    fails on load rather than producing a broken projection (D6
    spirit, single source of truth).
    """
    if set(CMA) != set(PROJECTION_CLASSES):
        raise ValueError(
            f"CMA classes {tuple(CMA)} do not match projection "
            f"classes {PROJECTION_CLASSES}."
        )
    if set(CLASS_NOTES) != set(PROJECTION_CLASSES):
        raise ValueError(
            f"CLASS_NOTES {tuple(CLASS_NOTES)} do not match "
            f"projection classes {PROJECTION_CLASSES}."
        )
    for cls, row in CMA.items():
        if set(row) != {"return", "volatility"}:
            raise ValueError(
                f"CMA row {cls!r} keys {tuple(row)} must be exactly "
                f"'return' and 'volatility'."
            )
        if row["volatility"] < 0:
            raise ValueError(
                f"CMA row {cls!r} volatility is negative."
            )


def _blend(weights: dict) -> tuple:
    """Weighted portfolio return and volatility for a weight map.

    Args:
        weights: projection class -> integer weight (0..100),
            summing to 100 (as returned by projection_weights).

    Returns:
        (expected_return, volatility). volatility is a plain
        weighted average of class volatilities: no diversification
        benefit, so the band stays deliberately wide (D5).
    """
    ret = 0.0
    vol = 0.0
    for cls, pct in weights.items():
        weight = pct / 100.0
        ret += weight * CMA[cls]["return"]
        vol += weight * CMA[cls]["volatility"]
    return ret, vol


def _annual_rates(ret: float, vol: float) -> dict:
    """The three scenario annual rates (pessimistic..optimistic)."""
    edge = BAND_SIGMA * vol
    return {
        "pessimistic": round(ret - edge, RATE_DP),
        "expected": round(ret, RATE_DP),
        "optimistic": round(ret + edge, RATE_DP),
    }


def _monthly_rate(annual_rate: float) -> float:
    """The monthly rate that compounds to annual_rate over a year.

    Args:
        annual_rate: Scenario annual rate (may be negative).

    Returns:
        (1 + annual_rate) ** (1/12) - 1.

    Raises:
        ValueError: if annual_rate <= -1, which would wipe out more
            than the whole balance in a year and has no real
            twelfth root. Unreachable with the authored CMA; guarded
            so a future retune fails loudly instead of returning a
            complex number.
    """
    if annual_rate <= -1:
        raise ValueError(
            f"annual rate {annual_rate!r} must be greater than -1."
        )
    return (1.0 + annual_rate) ** (1.0 / 12.0) - 1.0


def _future_value(
    principal: float,
    monthly: float,
    annual_rate: float,
    months: int,
    contribution_months: int,
) -> float:
    """Value after `months` months of an upfront sum plus a plan.

    Upfront money compounds for the full period. Contributions are
    end-of-month, so the payment made in month t earns nothing that
    month; they stop after contribution_months, and whatever they
    accumulated keeps compounding for the rest of the horizon. That
    single expression covers lump-sum-only, lump-plus-plan,
    monthly-only, and stopped plans without branching per plan type.

    Args:
        principal: Upfront amount (>= 0).
        monthly: Contribution per month (>= 0).
        annual_rate: Scenario annual rate.
        months: Months elapsed.
        contribution_months: Months the plan pays for.

    Returns:
        The unrounded projected value.
    """
    rate = _monthly_rate(annual_rate)
    value = principal * (1.0 + rate) ** months

    paid = min(months, contribution_months)
    if monthly <= 0 or paid <= 0:
        return value

    if abs(rate) < 1e-12:
        # A zero rate makes the annuity formula divide by zero; the
        # contributions simply sit there.
        accrued = monthly * paid
    else:
        accrued = monthly * (((1.0 + rate) ** paid - 1.0) / rate)
    # Contributions may have stopped before the horizon ended; the
    # pot they built keeps compounding for the months that remain.
    accrued *= (1.0 + rate) ** (months - paid)
    return value + accrued


def _require_projection_weights(weights: dict) -> None:
    """Validate a custom weight map before projecting.

    Raises:
        ValueError: if the classes are not exactly the projection
            classes, a weight is negative, or the weights do not sum
            to 100 (within a tiny float tolerance).
    """
    if set(weights) != set(PROJECTION_CLASSES):
        raise ValueError(
            f"weights classes {tuple(weights)} must be "
            f"{PROJECTION_CLASSES}."
        )
    for cls, weight in weights.items():
        if weight < 0:
            raise ValueError(f"weight for {cls!r} is negative.")
    total = sum(weights.values())
    if abs(total - 100) > 1e-6:
        raise ValueError(f"weights must sum to 100, got {total}.")


def compute_projection_from_weights(
    weights: dict,
    principal: float = 10000.0,
    years: int = 10,
    label: str = "custom",
    monthly_contribution: float = 0.0,
    contribution_months: int | None = None,
) -> dict:
    """Projection band for an explicit projection-class weight map.

    This is the core the Portfolio Lab uses when the user tunes
    their own allocation; the tier-based compute_projection
    delegates here. weights maps the projection classes (equities,
    bonds_long, bonds_short, cash) to values summing to 100.

    The projection depends only on these four classes. The equity
    core/satellite split is deliberately invisible here: both roll
    into the single blended equities class, because we do not claim
    a different forward return for single stocks than for the market
    (that would be indefensible). Tilting core vs satellite changes
    the allocation view and its risk caveat, not the band.

    Args:
        weights: Projection class -> weight (sums to 100).
        principal: Upfront amount (>= 0). May be 0 for a
            contributions-only plan.
        years: Whole-year horizon (>= 1).
        label: Echoed as risk_tolerance in the result; the tier
            wrapper passes the tier name, the Lab passes "custom".
        monthly_contribution: Paid at the end of each month (>= 0).
            0 means a pure lump sum.
        contribution_months: How many months the plan pays for.
            None (the default) runs it for the whole horizon, which
            is what the mainstream ETF savings-plan calculators do;
            a smaller number stops it early and lets the balance
            keep compounding.

    Returns:
        The same dict shape as compute_projection: the band series
        plus total_contributed (what the investor pays in) and
        growth per scenario (final value minus contributions), so
        added capital is never mistaken for return.

    Raises:
        ValueError: on a negative principal or contribution, an
            empty plan (nothing invested at all), years < 1, a
            contribution_months outside the horizon, or an invalid
            weight map.
    """
    if principal < 0:
        raise ValueError(
            f"principal must not be negative, got {principal!r}."
        )
    if monthly_contribution < 0:
        raise ValueError(
            "monthly_contribution must not be negative, got "
            f"{monthly_contribution!r}."
        )
    if years < 1:
        raise ValueError(f"years must be >= 1, got {years!r}.")

    horizon_months = years * 12
    if contribution_months is None:
        contribution_months = horizon_months
    if not 0 <= contribution_months <= horizon_months:
        raise ValueError(
            f"contribution_months must be between 0 and "
            f"{horizon_months}, got {contribution_months!r}."
        )

    paid_in = principal + monthly_contribution * contribution_months
    if paid_in <= 0:
        raise ValueError(
            "nothing would be invested: set a principal, a monthly "
            "contribution, or both."
        )
    _require_projection_weights(weights)

    ret, vol = _blend(weights)
    rates = _annual_rates(ret, vol)

    series = []
    for year in range(years + 1):
        row = {"year": year}
        for scenario, rate in rates.items():
            row[scenario] = round(
                _future_value(
                    principal,
                    monthly_contribution,
                    rate,
                    year * 12,
                    contribution_months,
                ),
                MONEY_DP,
            )
        series.append(row)
    final_values = {
        scenario: series[-1][scenario] for scenario in rates
    }
    total_contributed = round(paid_in, MONEY_DP)
    growth = {
        scenario: round(value - total_contributed, MONEY_DP)
        for scenario, value in final_values.items()
    }

    return {
        "risk_tolerance": label,
        "principal": round(principal, MONEY_DP),
        "years": years,
        "monthly_contribution": round(monthly_contribution, MONEY_DP),
        "contribution_months": contribution_months,
        "total_contributed": total_contributed,
        "weights": dict(weights),
        "portfolio": {
            "expected_return": rates["expected"],
            "volatility": round(vol, RATE_DP),
        },
        "annual_rates": rates,
        "final_values": final_values,
        "growth": growth,
        "series": series,
        "cma": {
            cls: {
                "return": CMA[cls]["return"],
                "volatility": CMA[cls]["volatility"],
                "note": CLASS_NOTES[cls],
            }
            for cls in PROJECTION_CLASSES
        },
        "assumptions": list(ASSUMPTIONS),
        "sources": list(SOURCES),
    }


def compute_projection(
    risk_tolerance: str,
    principal: float = 10000.0,
    years: int = 10,
    monthly_contribution: float = 0.0,
    contribution_months: int | None = None,
) -> dict:
    """Tier-based projection: derive tier weights, then project.

    Thin wrapper over compute_projection_from_weights. The tool
    layer calls this (tier read from the saved profile, D3/D4); the
    Lab calls compute_projection_from_weights directly when the user
    edits the allocation.

    Raises:
        ValueError: on an unknown tier (from projection_weights), an
            invalid amount or plan, or years < 1.
    """
    weights = projection_weights(risk_tolerance)
    return compute_projection_from_weights(
        weights,
        principal,
        years,
        label=risk_tolerance,
        monthly_contribution=monthly_contribution,
        contribution_months=contribution_months,
    )


_validate_cma()
