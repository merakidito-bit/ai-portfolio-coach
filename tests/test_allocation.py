"""Tests for tools/allocation.py (Tool 2).

Covers what the review will care about:
1. Every tier sums to 100 and uses exactly the known sub-buckets.
2. The top-level view is DERIVED correctly and matches the agreed
   30/60/10, 60/35/5, 85/15/0 collapse (single source of truth).
3. The projection view blends equities but keeps bonds split.
4. Tiers stay in sync with tools.profile.RISK_TOLERANCES.
5. Unknown tiers fail loudly.
"""

import pytest

from tools.profile import RISK_TOLERANCES
from tools.allocation import (
    MODEL_PORTFOLIOS,
    SUBBUCKETS,
    get_model_portfolio,
    projection_weights,
    top_level_from_detailed,
)

EXPECTED_TOP_LEVEL = {
    "conservative": {"equities": 30, "bonds": 60, "cash": 10},
    "moderate": {"equities": 60, "bonds": 35, "cash": 5},
    "aggressive": {"equities": 85, "bonds": 15, "cash": 0},
}


def test_tiers_match_profile_risk_tolerances():
    assert set(MODEL_PORTFOLIOS) == set(RISK_TOLERANCES)


@pytest.mark.parametrize("tier", list(MODEL_PORTFOLIOS))
def test_detailed_uses_known_subbuckets(tier):
    assert set(MODEL_PORTFOLIOS[tier]) == set(SUBBUCKETS)


@pytest.mark.parametrize("tier", list(MODEL_PORTFOLIOS))
def test_detailed_sums_to_100(tier):
    assert sum(MODEL_PORTFOLIOS[tier].values()) == 100


@pytest.mark.parametrize("tier,expected", EXPECTED_TOP_LEVEL.items())
def test_top_level_collapse(tier, expected):
    result = get_model_portfolio(tier)
    assert result["top_level"] == expected
    assert sum(result["top_level"].values()) == 100


def test_top_level_from_detailed_direct():
    detailed = MODEL_PORTFOLIOS["moderate"]
    assert top_level_from_detailed(detailed) == {
        "equities": 60,
        "bonds": 35,
        "cash": 5,
    }


def test_projection_keeps_subbuckets_separate():
    weights = projection_weights("moderate")
    # Core and satellite stay separate (D29 revised) so
    # satellite's higher volatility can move the band.
    assert weights["equity_core"] == 50
    assert weights["equity_satellite"] == 10
    assert weights["bonds_long"] == 20
    assert weights["bonds_short"] == 15
    assert weights["cash"] == 5
    assert sum(weights.values()) == 100


def test_get_model_portfolio_shape():
    result = get_model_portfolio("aggressive")
    assert result["risk_tolerance"] == "aggressive"
    assert list(result["detailed"].keys()) == list(SUBBUCKETS)
    assert result["alternatives_policy"] == "excluded_by_default"
    assert result["sources"]  # non-empty citation list


def test_detailed_order_is_canonical():
    result = get_model_portfolio("conservative")
    assert list(result["detailed"].keys()) == list(SUBBUCKETS)


@pytest.mark.parametrize("bad", ["balanced", "AGGRESSIVE", "", "other"])
def test_unknown_tier_raises(bad):
    with pytest.raises(ValueError):
        get_model_portfolio(bad)
    with pytest.raises(ValueError):
        projection_weights(bad)


# --- alternatives info ----------------------------------------------

_REQUIRED_ALT_FIELDS = {
    "label",
    "classification",
    "what_it_is",
    "why_separate",
    "role",
    "cautions",
    "example_vehicles",
}


def test_alternatives_info_keys_match_tuple():
    from tools.allocation import ALTERNATIVES, ALTERNATIVES_INFO

    assert set(ALTERNATIVES_INFO) == set(ALTERNATIVES)


@pytest.mark.parametrize(
    "alt",
    ["gold_silver", "broad_commodities", "reits", "crypto"],
)
def test_alternatives_info_has_all_fields(alt):
    from tools.allocation import ALTERNATIVES_INFO

    info = ALTERNATIVES_INFO[alt]
    assert set(info) == _REQUIRED_ALT_FIELDS
    assert all(str(v).strip() for v in info.values())


def test_alternatives_never_enter_allocation():
    from tools.allocation import ALTERNATIVES, SUBBUCKETS

    # No alternative leaks into the priced sub-buckets.
    assert not (set(ALTERNATIVES) & set(SUBBUCKETS))
