"""Tests for tools.projection (Tool 3, D5/D29)."""

import pytest

from tools.allocation import projection_weights
from tools.projection import (
    BAND_SIGMA,
    CMA,
    PROJECTION_CLASSES,
    compute_projection,
)

TIERS = ("conservative", "moderate", "aggressive")


def test_cma_covers_exactly_projection_classes():
    assert set(CMA) == set(PROJECTION_CLASSES)


def test_scenarios_are_ordered_for_every_tier():
    for tier in TIERS:
        rates = compute_projection(tier)["annual_rates"]
        assert rates["pessimistic"] < rates["expected"]
        assert rates["expected"] < rates["optimistic"]


def test_expected_return_matches_weighted_cma():
    result = compute_projection("moderate")
    weights = projection_weights("moderate")
    expected = sum(
        weights[c] / 100 * CMA[c]["return"] for c in weights
    )
    got = result["portfolio"]["expected_return"]
    assert got == pytest.approx(expected, abs=1e-6)


def test_volatility_is_weighted_average():
    result = compute_projection("moderate")
    weights = projection_weights("moderate")
    expected = sum(
        weights[c] / 100 * CMA[c]["volatility"] for c in weights
    )
    got = result["portfolio"]["volatility"]
    assert got == pytest.approx(expected, abs=1e-6)


def test_band_edges_are_half_a_sigma():
    result = compute_projection("aggressive")
    rates = result["annual_rates"]
    vol = result["portfolio"]["volatility"]
    edge = BAND_SIGMA * vol
    assert rates["optimistic"] - rates["expected"] == pytest.approx(
        edge, abs=1e-6
    )
    assert rates["expected"] - rates["pessimistic"] == pytest.approx(
        edge, abs=1e-6
    )


def test_year_zero_equals_principal():
    result = compute_projection("aggressive", principal=5000, years=8)
    first = result["series"][0]
    assert first["year"] == 0
    for scenario in ("pessimistic", "expected", "optimistic"):
        assert first[scenario] == pytest.approx(5000, abs=0.01)


def test_final_value_reproduces_reported_rate():
    result = compute_projection("moderate", principal=10000, years=10)
    rate = result["annual_rates"]["expected"]
    expected = round(10000 * (1 + rate) ** 10, 2)
    assert result["final_values"]["expected"] == pytest.approx(
        expected, abs=0.01
    )


def test_series_length_is_years_plus_one():
    assert len(compute_projection("moderate", years=15)["series"]) == 16


def test_final_values_match_series_tail():
    result = compute_projection("conservative", years=12)
    tail = result["series"][-1]
    for scenario in ("pessimistic", "expected", "optimistic"):
        assert result["final_values"][scenario] == tail[scenario]


def test_expected_rate_increases_with_risk():
    def rate(tier):
        return compute_projection(tier)["annual_rates"]["expected"]

    assert rate("conservative") < rate("moderate")
    assert rate("moderate") < rate("aggressive")


def test_band_width_increases_with_risk():
    def width(tier):
        r = compute_projection(tier)["annual_rates"]
        return r["optimistic"] - r["pessimistic"]

    assert width("conservative") < width("moderate")
    assert width("moderate") < width("aggressive")


def test_weights_sum_to_100():
    assert sum(compute_projection("moderate")["weights"].values()) == 100


def test_assumptions_and_sources_present():
    result = compute_projection("moderate")
    assert result["assumptions"]
    assert result["sources"]
    for cls in PROJECTION_CLASSES:
        assert result["cma"][cls]["note"]


def test_unknown_tier_raises():
    with pytest.raises(ValueError):
        compute_projection("reckless")


def test_non_positive_principal_raises():
    # A zero principal is only an error when nothing else is paid
    # in; with a monthly plan it is a valid "start from nothing".
    with pytest.raises(ValueError):
        compute_projection("moderate", principal=0)
    with pytest.raises(ValueError):
        compute_projection("moderate", principal=-100)


# Contributions (D41). One model, three plans: lump sum only,
# lump sum plus a monthly plan, and monthly only.


def _reference_value(principal, monthly, annual, years, paid=None):
    """Independent closed-form check of the published convention.

    Deliberately written out rather than imported: it is the
    mainstream ETF savings-plan formula (upfront compounds for the
    full term; end-of-month contributions form an ordinary annuity,
    which then compounds for any months after the plan stops).
    """
    months = years * 12
    paid = months if paid is None else paid
    rate = (1 + annual) ** (1 / 12) - 1
    lump = principal * (1 + rate) ** months
    annuity = monthly * (((1 + rate) ** paid - 1) / rate)
    return lump + annuity * (1 + rate) ** (months - paid)


def test_lump_sum_still_matches_annual_compounding():
    # Monthly compounding of an upfront sum must reproduce the
    # plain annual formula exactly, or every existing projection
    # would silently shift.
    result = compute_projection("moderate", principal=10000, years=10)
    rate = result["annual_rates"]["expected"]
    assert result["final_values"]["expected"] == pytest.approx(
        10000 * (1 + rate) ** 10, abs=0.01
    )


def test_lump_sum_only_contributes_the_principal():
    result = compute_projection("moderate", principal=10000, years=10)
    assert result["monthly_contribution"] == 0
    assert result["total_contributed"] == 10000


def test_monthly_only_plan_is_allowed():
    result = compute_projection(
        "moderate", principal=0, years=10, monthly_contribution=500
    )
    assert result["total_contributed"] == 500 * 120
    rate = result["annual_rates"]["expected"]
    assert result["final_values"]["expected"] == pytest.approx(
        _reference_value(0, 500, rate, 10), abs=0.01
    )


def test_lump_plus_monthly_matches_the_reference_formula():
    result = compute_projection(
        "moderate",
        principal=100000,
        years=15,
        monthly_contribution=2000,
    )
    for scenario, rate in result["annual_rates"].items():
        assert result["final_values"][scenario] == pytest.approx(
            _reference_value(100000, 2000, rate, 15), abs=0.01
        )


def test_total_contributed_counts_principal_plus_payments():
    result = compute_projection(
        "moderate",
        principal=100000,
        years=15,
        monthly_contribution=2000,
    )
    assert result["total_contributed"] == 100000 + 2000 * 180


def test_growth_separates_market_gain_from_paid_in_capital():
    # The honesty check: growth must be the end value minus what
    # the investor paid in, so added capital is never read as
    # return -- including when it is negative.
    result = compute_projection(
        "moderate",
        principal=100000,
        years=15,
        monthly_contribution=2000,
    )
    paid_in = result["total_contributed"]
    for scenario, final in result["final_values"].items():
        assert result["growth"][scenario] == pytest.approx(
            final - paid_in, abs=0.01
        )
    assert result["growth"]["pessimistic"] < 0


def test_contributions_do_not_change_the_rates():
    # Contributions add capital, not return: same tier, same band
    # rates, whatever the plan.
    lump = compute_projection("moderate", principal=10000, years=10)
    plan = compute_projection(
        "moderate",
        principal=10000,
        years=10,
        monthly_contribution=500,
    )
    assert plan["annual_rates"] == lump["annual_rates"]
    assert plan["portfolio"] == lump["portfolio"]


def test_year_zero_is_the_principal_before_any_payment():
    # Contributions are end-of-month, so none has landed at t=0.
    result = compute_projection(
        "moderate", principal=5000, years=8, monthly_contribution=300
    )
    for scenario in result["annual_rates"]:
        assert result["series"][0][scenario] == 5000


def test_contributions_run_the_whole_horizon_by_default():
    result = compute_projection(
        "moderate", principal=1000, years=10, monthly_contribution=100
    )
    assert result["contribution_months"] == 120


def test_stopping_contributions_early_keeps_compounding():
    stopped = compute_projection(
        "moderate",
        principal=10000,
        years=10,
        monthly_contribution=1000,
        contribution_months=60,
    )
    assert stopped["total_contributed"] == 10000 + 1000 * 60
    rate = stopped["annual_rates"]["expected"]
    assert stopped["final_values"]["expected"] == pytest.approx(
        _reference_value(10000, 1000, rate, 10, paid=60), abs=0.01
    )


def test_stopped_plan_beats_the_same_money_left_unpaid():
    # Paying 60 months then holding must beat paying nothing at
    # all, and must trail paying for the full 120 months.
    common = {"principal": 10000, "years": 10}
    none_paid = compute_projection("moderate", **common)
    stopped = compute_projection(
        "moderate",
        monthly_contribution=1000,
        contribution_months=60,
        **common,
    )
    full = compute_projection(
        "moderate", monthly_contribution=1000, **common
    )
    assert (
        none_paid["final_values"]["expected"]
        < stopped["final_values"]["expected"]
        < full["final_values"]["expected"]
    )


def test_negative_monthly_contribution_raises():
    with pytest.raises(ValueError):
        compute_projection("moderate", monthly_contribution=-50)


def test_empty_plan_raises():
    with pytest.raises(ValueError):
        compute_projection(
            "moderate", principal=0, monthly_contribution=0
        )


def test_contribution_months_beyond_horizon_raises():
    with pytest.raises(ValueError):
        compute_projection(
            "moderate",
            years=10,
            monthly_contribution=100,
            contribution_months=121,
        )
    with pytest.raises(ValueError):
        compute_projection(
            "moderate",
            years=10,
            monthly_contribution=100,
            contribution_months=-1,
        )


def test_years_below_one_raises():
    with pytest.raises(ValueError):
        compute_projection("moderate", years=0)


# --- custom-weight projection (Portfolio Lab enabler) ------------

from tools.allocation import projection_weights_from_detailed
from tools.projection import compute_projection_from_weights


def test_from_weights_matches_tier_path():
    weights = projection_weights("moderate")
    a = compute_projection_from_weights(weights, 10000, 10)
    b = compute_projection("moderate", 10000, 10)
    assert a["annual_rates"] == b["annual_rates"]
    assert a["final_values"] == b["final_values"]


def test_tilt_toward_equities_raises_return_and_vol():
    base = projection_weights("moderate")
    tilted = dict(base)
    tilted["equity_core"] += 10
    tilted["bonds_short"] -= 10
    base_p = compute_projection_from_weights(base)["portfolio"]
    tilt_p = compute_projection_from_weights(tilted)["portfolio"]
    assert tilt_p["expected_return"] > base_p["expected_return"]
    assert tilt_p["volatility"] > base_p["volatility"]


def test_satellite_tilt_widens_band_same_expected():
    core_heavy = {
        "equity_core": 60,
        "equity_satellite": 0,
        "bonds_long": 20,
        "bonds_short": 15,
        "cash": 5,
    }
    sat_heavy = {
        "equity_core": 20,
        "equity_satellite": 40,
        "bonds_long": 20,
        "bonds_short": 15,
        "cash": 5,
    }
    wa = projection_weights_from_detailed(core_heavy)
    wb = projection_weights_from_detailed(sat_heavy)
    pa = compute_projection_from_weights(wa)["portfolio"]
    pb = compute_projection_from_weights(wb)["portfolio"]
    # Satellite shares the market's expected return...
    assert pa["expected_return"] == pb["expected_return"]
    # ...but concentration makes the mix more volatile.
    assert pb["volatility"] > pa["volatility"]


def test_bad_weight_map_rejected():
    with pytest.raises(ValueError):
        compute_projection_from_weights({"equities": 100})
    with pytest.raises(ValueError):
        compute_projection_from_weights(
            {
                "equity_core": 40,
                "equity_satellite": 10,
                "bonds_long": 20,
                "bonds_short": 15,
                "cash": 5,
            }
        )  # sums to 90
    with pytest.raises(ValueError):
        compute_projection_from_weights(
            {
                "equity_core": 60,
                "equity_satellite": 60,
                "bonds_long": 0,
                "bonds_short": 0,
                "cash": -20,
            }
        )  # negative
