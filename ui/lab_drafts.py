"""Pure helpers for the Portfolio Lab (no Streamlit).

Builds the custom sub-bucket allocation from the two editable shares
and manages saved drafts, all without a Streamlit runtime so it is
unit-testable. A draft captures a full custom allocation (five
sub-buckets) plus the amount and horizon, so comparisons are
meaningful (single engine, D10).
"""

from tools.allocation import projection_weights_from_detailed
from tools.projection import compute_projection_from_weights

# Cap on saved drafts kept for comparison. Small on purpose so the
# list stays glanceable ("5 minutes, no guilt"); the oldest is
# dropped when a new one pushes past the cap.
MAX_DRAFTS = 5


def build_custom_detailed(base_detailed, satellite_share, long_share):
    """Apply the two editable shares to a tier's default allocation.

    The top-level totals (equities, bonds, cash) are preserved; only
    the within-bucket splits change. satellite_share is the percent
    of the equities total held as satellite; long_share is the
    percent of the bonds total held as long-duration bonds.

    Args:
        base_detailed: The tier's five-sub-bucket allocation.
        satellite_share: 0..100, satellite % of the equities total.
        long_share: 0..100, long-duration % of the bonds total.

    Returns:
        A five-sub-bucket dict (floats) summing to 100.
    """
    equities = (
        base_detailed["equity_core"] + base_detailed["equity_satellite"]
    )
    bonds = base_detailed["bonds_long"] + base_detailed["bonds_short"]
    cash = base_detailed["cash"]
    satellite = equities * satellite_share / 100
    long_bonds = bonds * long_share / 100
    return {
        "equity_core": equities - satellite,
        "equity_satellite": satellite,
        "bonds_long": long_bonds,
        "bonds_short": bonds - long_bonds,
        "cash": cash,
    }


def make_draft(label, detailed, principal, years):
    """Build a draft record from a custom allocation and inputs."""
    return {
        "label": label,
        "detailed": dict(detailed),
        "principal": principal,
        "years": years,
    }


def _same(a, b):
    """True if two drafts share allocation, amount, and horizon."""
    return (
        a["detailed"] == b["detailed"]
        and a["principal"] == b["principal"]
        and a["years"] == b["years"]
    )


def add_draft(drafts, draft, max_drafts=MAX_DRAFTS):
    """Return drafts + draft, deduped, capped to max_drafts (FIFO)."""
    if any(_same(existing, draft) for existing in drafts):
        return list(drafts)
    combined = list(drafts) + [draft]
    if len(combined) > max_drafts:
        combined = combined[-max_drafts:]
    return combined


def remove_draft(drafts, index):
    """Return drafts with the item at index removed (if valid)."""
    if 0 <= index < len(drafts):
        return [d for i, d in enumerate(drafts) if i != index]
    return list(drafts)


def draft_comparison(drafts):
    """Recompute each draft's final band for a compare table.

    Recomputes through the projection engine so the table always
    matches the live chart (single engine, D10).
    """
    rows = []
    for draft in drafts:
        weights = projection_weights_from_detailed(draft["detailed"])
        result = compute_projection_from_weights(
            weights, draft["principal"], draft["years"]
        )
        final = result["final_values"]
        rows.append(
            {
                "label": draft["label"],
                "principal": draft["principal"],
                "years": draft["years"],
                "pessimistic": final["pessimistic"],
                "expected": final["expected"],
                "optimistic": final["optimistic"],
            }
        )
    return rows
