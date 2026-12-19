"""Model portfolio lookup (Tool 2) for Portfolio Coach.

Deterministic asset-allocation lookup keyed on the derived
risk_tolerance tier (D10: pure function + thin wrapper). The LLM
does not invent percentages; it calls get_model_portfolio() and
presents the returned table. Same signals in => same allocation out
(D3).

Taxonomy (Bogleheads asset-allocation framing, Schwab model
portfolios):
- Three top-level buckets are what the coach shows: equities,
  bonds, cash. These are DERIVED from the detailed table, never
  authored twice, so the two views can never drift.
- The detailed table is the single authored source: equity_core,
  equity_satellite, bonds_long, bonds_short, cash. equity_satellite
  is sector/thematic/single-stock tilt, kept separate from core so
  its risk caveat stays visible.
- A projection view keeps every sub-bucket as its own class (D29
  revised). equity_core and equity_satellite stay separate so the
  satellite tilt can carry a higher-volatility assumption (same
  expected return as the market, since idiosyncratic risk is not
  rewarded); bonds stay split by duration. Tool 3 attaches the
  capital-market assumptions (expected return / volatility) to
  these classes; this module only fixes the structure, not the
  numbers.

Alternatives (reits, gold, silver, broad commodities, crypto) are
NOT treated as equities. They are modeled as optional alternative
diversifiers and excluded from the default educational allocation;
a later opt-in sleeve can add them.

region does not affect the percentages (asset-class weights are
region-agnostic). It is used only when mapping buckets to example
instruments (UCITS vs US ETFs), which is a later concern.

This module is a plain function. It becomes a callable tool when the
tool-calling layer (core/tool_calling.py) registers it with the LLM;
that layer is LLM function calling, not an autonomous agent.
"""

from tools.profile import RISK_TOLERANCES

# The authored table: detailed sub-bucket weights per risk tier.
# Each row MUST sum to 100 (enforced at import by _validate_table).
# Top-level and projection views are derived from this, so this is
# the only place percentages live. Confirmed values (DECISIONS
# 5.2); retune here and record the change.
MODEL_PORTFOLIOS = {
    "conservative": {
        "equity_core": 30,
        "equity_satellite": 0,
        "bonds_long": 20,
        "bonds_short": 40,
        "cash": 10,
    },
    "moderate": {
        "equity_core": 50,
        "equity_satellite": 10,
        "bonds_long": 20,
        "bonds_short": 15,
        "cash": 5,
    },
    "aggressive": {
        "equity_core": 65,
        "equity_satellite": 20,
        "bonds_long": 10,
        "bonds_short": 5,
        "cash": 0,
    },
}

# Canonical sub-bucket order for stable display.
SUBBUCKETS = (
    "equity_core",
    "equity_satellite",
    "bonds_long",
    "bonds_short",
    "cash",
)

# Top-level bucket each sub-bucket rolls up into (the coach view).
SUBBUCKET_PARENT = {
    "equity_core": "equities",
    "equity_satellite": "equities",
    "bonds_long": "bonds",
    "bonds_short": "bonds",
    "cash": "cash",
}
TOP_LEVEL = ("equities", "bonds", "cash")

# Projection view (layer 2): each sub-bucket is its own projection
# class. equity_core and equity_satellite are kept SEPARATE (D29
# revised) so satellite can carry a higher-volatility assumption:
# tilting core vs satellite then moves the projection band. Bonds
# stay split by duration; cash as-is. Tool 3 attaches the
# capital-market assumptions to these classes.
PROJECTION_CLASS = {
    "equity_core": "equity_core",
    "equity_satellite": "equity_satellite",
    "bonds_long": "bonds_long",
    "bonds_short": "bonds_short",
    "cash": "cash",
}

# Alternatives are excluded from the default educational model, but
# the coach still explains them. ALTERNATIVES_INFO holds the
# structured, source-grounded description each one gets (Bogleheads
# asset allocation; Schwab model portfolios). Percentages never use
# these; example_vehicles names product *types*, never tickers, to
# avoid turning education into a product recommendation.
ALTERNATIVES = ("gold_silver", "broad_commodities", "reits", "crypto")
ALTERNATIVES_POLICY = "excluded_by_default"

ALTERNATIVES_INFO = {
    "gold_silver": {
        "label": "Gold / Silver",
        "classification": "Precious metals",
        "what_it_is": (
            "Physical stores of value; not ownership in a company "
            "and not a bond claim."
        ),
        "why_separate": (
            "No shareholder claim on earnings and no contractual "
            "interest, so neither equity nor bond."
        ),
        "role": "Possible diversifier or inflation/stress hedge.",
        "cautions": (
            "No cash flow, valuation is hard to anchor, long "
            "stretches of high volatility."
        ),
        "example_vehicles": "Physically backed precious-metal ETFs.",
    },
    "broad_commodities": {
        "label": "Broad commodities",
        "classification": "Commodities",
        "what_it_is": (
            "A diversified basket of raw materials: energy, "
            "metals, agriculture."
        ),
        "why_separate": (
            "Behaves differently from stocks and bonds; usually a "
            "separate real-asset sleeve."
        ),
        "role": "Diversification and some inflation sensitivity.",
        "cautions": (
            "High volatility and roll-cost/structure complexity "
            "that is hard to interpret long term."
        ),
        "example_vehicles": "Broad commodity index ETFs.",
    },
    "reits": {
        "label": "REITs",
        "classification": "Real estate",
        "what_it_is": (
            "Listed vehicles that own or finance income-producing "
            "property."
        ),
        "why_separate": (
            "Legally often equity, but shown apart because real "
            "estate has distinct income and behavior."
        ),
        "role": "Property exposure, income, some diversification.",
        "cautions": (
            "Can correlate strongly with equities; users may "
            "overestimate the diversification benefit."
        ),
        "example_vehicles": "Listed REIT ETFs.",
    },
    "crypto": {
        "label": "Crypto",
        "classification": "Speculative / digital asset",
        "what_it_is": (
            "Blockchain-based assets that are not earnings or bond "
            "cash-flow claims."
        ),
        "why_separate": (
            "Does not fit the stock/bond/cash framework; handled "
            "as a separate speculative sleeve."
        ),
        "role": "At most a small, high-risk satellite for some.",
        "cautions": (
            "Very high volatility, no clear forward-return basis, "
            "custody and regulatory risk."
        ),
        "example_vehicles": "Spot crypto ETPs or direct custody.",
    },
}

# Short note the coach appends when listing alternatives.
ALTERNATIVES_NOTE = (
    "Alternative assets are shown for education and classification "
    "only. They are excluded from the default model portfolio "
    "because their role, risk, and forward-return assumptions are "
    "less stable than the core stock / bond / cash building blocks."
)

# Citation basis for the model (all present in the KB).
SOURCES = (
    "Bogleheads — Asset Allocation",
    "Bogleheads — Three-Fund Portfolio",
    "Schwab — Model Portfolios",
)


def _collapse(detailed: dict, mapping: dict, buckets) -> dict:
    """Sum detailed weights into buckets via a sub-bucket mapping.

    Args:
        detailed: Sub-bucket -> weight.
        mapping: Sub-bucket -> target bucket name.
        buckets: Ordered target bucket names (kept in output order).

    Returns:
        Target bucket -> summed weight, for every bucket in buckets.
    """
    out = {bucket: 0 for bucket in buckets}
    for sub, weight in detailed.items():
        out[mapping[sub]] += weight
    return out


def top_level_from_detailed(detailed: dict) -> dict:
    """Roll the detailed table up to equities / bonds / cash."""
    return _collapse(detailed, SUBBUCKET_PARENT, TOP_LEVEL)


def projection_weights_from_detailed(detailed: dict) -> dict:
    """Collapse to the projection classes used by Tool 3."""
    classes = []
    for cls in PROJECTION_CLASS.values():
        if cls not in classes:
            classes.append(cls)
    return _collapse(detailed, PROJECTION_CLASS, classes)


def _require_tier(risk_tolerance: str) -> dict:
    """Return the detailed row for a tier, or fail loudly.

    Raises:
        ValueError: if risk_tolerance is not a known tier. A bad
            tier would otherwise silently yield no allocation.
    """
    try:
        return MODEL_PORTFOLIOS[risk_tolerance]
    except KeyError:
        raise ValueError(
            f"Unknown risk_tolerance {risk_tolerance!r}; expected "
            f"one of {tuple(MODEL_PORTFOLIOS)}."
        )


def get_model_portfolio(risk_tolerance: str) -> dict:
    """Tool 2 core: the model allocation for a risk tier.

    Args:
        risk_tolerance: A derived tier (tools.profile.RISK_TOLERANCES).

    Returns:
        A dict the coach presents and the Portfolio Lab visualizes:
        top_level (the shown 3-bucket split), detailed (the
        sub-bucket breakdown, in SUBBUCKETS order), the alternatives
        policy, and the citation sources. Percentages are integers
        summing to 100.

    Raises:
        ValueError: on an unknown tier (loud failure, D6 spirit).
    """
    detailed_row = _require_tier(risk_tolerance)
    detailed = {sub: detailed_row[sub] for sub in SUBBUCKETS}
    return {
        "risk_tolerance": risk_tolerance,
        "top_level": top_level_from_detailed(detailed),
        "detailed": detailed,
        "alternatives_policy": ALTERNATIVES_POLICY,
        "sources": list(SOURCES),
    }


def projection_weights(risk_tolerance: str) -> dict:
    """Projection-class weights for a tier (consumed by Tool 3).

    Raises:
        ValueError: on an unknown tier.
    """
    detailed_row = _require_tier(risk_tolerance)
    return projection_weights_from_detailed(detailed_row)


def _validate_table() -> None:
    """Fail at import if the authored table is inconsistent.

    Checks every tier uses exactly the known sub-buckets and sums to
    100. This makes a bad edit fail loudly on load rather than serve
    a broken allocation (D6 spirit, single source of truth).
    """
    if set(MODEL_PORTFOLIOS) != set(RISK_TOLERANCES):
        raise ValueError(
            "MODEL_PORTFOLIOS tiers "
            f"{tuple(MODEL_PORTFOLIOS)} do not match "
            f"RISK_TOLERANCES {RISK_TOLERANCES}."
        )
    for tier, detailed in MODEL_PORTFOLIOS.items():
        if set(detailed) != set(SUBBUCKETS):
            raise ValueError(
                f"Tier {tier!r} sub-buckets {tuple(detailed)} "
                f"do not match SUBBUCKETS {SUBBUCKETS}."
            )
        total = sum(detailed.values())
        if total != 100:
            raise ValueError(
                f"Tier {tier!r} weights sum to {total}, not 100."
            )


_validate_table()
