"""Tests for tools/report.py (Tool 4, xlsx export).

The numeric rows are tested directly through portfolio_rows (no
spreadsheet needed); the workbook structure (sheets, headers, TOTAL
row, dropdowns) is tested by building the bytes and reopening them
with openpyxl. The tool-facing summary/handoff is tested through
generate_portfolio_report.
"""

from datetime import date
from io import BytesIO

import pytest
from openpyxl import load_workbook
from openpyxl.chart import PieChart

from tools.allocation import SUBBUCKETS, get_model_portfolio
from tools.projection import compute_projection
from tools.report import (
    ASSET_CLASS_LABELS,
    EXAMPLE_NOTE,
    JOURNAL_LAST_ROW,
    JOURNAL_SHEET,
    PORTFOLIO_ASSET_CLASSES,
    PORTFOLIO_SHEET,
    build_portfolio_workbook,
    generate_portfolio_report,
    portfolio_rows,
    report_filename,
)

MODERATE = get_model_portfolio("moderate")["detailed"]

# A fractional (Lab-edited) allocation summing to 100.
CUSTOM = {
    "equity_core": 33.3,
    "equity_satellite": 26.7,
    "bonds_long": 20.0,
    "bonds_short": 15.0,
    "cash": 5.0,
}


def _open(workbook_bytes):
    """Reopen built bytes as an openpyxl workbook."""
    return load_workbook(BytesIO(workbook_bytes))


def test_portfolio_rows_has_one_row_per_class_plus_total():
    rows = portfolio_rows(MODERATE, 10000.0)
    assert len(rows) == len(SUBBUCKETS) + 1
    assert rows[-1]["asset_class"] == "TOTAL"


def test_portfolio_rows_labels_follow_subbucket_order():
    rows = portfolio_rows(MODERATE, 10000.0)
    labels = [row["asset_class"] for row in rows[:-1]]
    assert labels == [ASSET_CLASS_LABELS[sub] for sub in SUBBUCKETS]


def test_portfolio_rows_allocation_sums_to_100():
    rows = portfolio_rows(MODERATE, 10000.0)
    body = sum(row["allocation_pct"] for row in rows[:-1])
    assert body == pytest.approx(100.0)
    assert rows[-1]["allocation_pct"] == 100.0


def test_portfolio_rows_planned_amounts_reconcile():
    amount = 10000.0
    rows = portfolio_rows(MODERATE, amount)
    for row in rows[:-1]:
        expected = amount * row["allocation_pct"] / 100.0
        assert row["total_planned"] == pytest.approx(expected)
    # TOTAL target is the exact amount, not the sum of rounded rows.
    assert rows[-1]["total_planned"] == amount


def test_portfolio_rows_tracking_columns_ship_empty():
    rows = portfolio_rows(MODERATE, 10000.0)
    for row in rows[:-1]:
        assert row["invested_so_far"] == 0.0
        assert row["remaining"] == row["total_planned"]
        assert row["notes"] == ""


# The plan (D41): lump sum, lump sum plus a monthly plan, or a
# monthly plan alone -- from the arguments alone, no branching.


def test_lump_sum_rows_carry_no_plan_columns():
    rows = portfolio_rows(MODERATE, 10000.0)
    for row in rows:
        assert "monthly_contribution" not in row
        assert "initial_amount" not in row
    assert rows[-1]["notes"] == "lump sum"


def test_plan_rows_split_upfront_and_monthly_by_weight():
    rows = portfolio_rows(MODERATE, 100000.0, 2000.0, 180)
    core = rows[0]
    assert core["asset_class"] == ASSET_CLASS_LABELS["equity_core"]
    # equity_core is 50% of the moderate model portfolio.
    assert core["initial_amount"] == pytest.approx(50000.0)
    assert core["monthly_contribution"] == pytest.approx(1000.0)
    assert core["total_planned"] == pytest.approx(
        50000.0 + 1000.0 * 180
    )


def test_plan_total_row_reconciles_to_the_inputs():
    rows = portfolio_rows(MODERATE, 100000.0, 2000.0, 180)
    total = rows[-1]
    assert total["initial_amount"] == 100000.0
    assert total["monthly_contribution"] == 2000.0
    assert total["total_planned"] == 100000.0 + 2000.0 * 180


def test_monthly_only_plan_has_zero_upfront():
    rows = portfolio_rows(MODERATE, 0.0, 1000.0, 12)
    total = rows[-1]
    assert total["initial_amount"] == 0.0
    assert total["total_planned"] == 12000.0
    assert "1,000.00/month for 12 months" in total["notes"]


def test_plan_note_spells_out_the_whole_plan():
    rows = portfolio_rows(MODERATE, 100000.0, 2000.0, 180)
    note = rows[-1]["notes"]
    assert "100,000.00 upfront" in note
    assert "2,000.00/month for 180 months" in note


def test_zero_monthly_is_treated_as_a_lump_sum():
    # A plan with no payment is just a lump sum, however it is
    # spelled: no plan columns, and the months are ignored.
    rows = portfolio_rows(MODERATE, 10000.0, 0.0, 12)
    assert rows[-1]["total_planned"] == 10000.0
    assert "monthly_contribution" not in rows[-1]


def test_zero_months_is_treated_as_a_lump_sum():
    rows = portfolio_rows(MODERATE, 10000.0, 500.0, 0)
    assert rows[-1]["total_planned"] == 10000.0
    assert "monthly_contribution" not in rows[-1]


def test_export_total_matches_the_projection_contributions():
    # The sheet and the band must describe the same plan: the
    # Portfolio TOTAL is what the projection calls
    # total_contributed.
    rows = portfolio_rows(MODERATE, 100000.0, 2000.0, 180)
    projection = compute_projection(
        "moderate",
        principal=100000.0,
        years=15,
        monthly_contribution=2000.0,
    )
    assert rows[-1]["total_planned"] == pytest.approx(
        projection["total_contributed"]
    )


def test_portfolio_rows_fractional_allocation_total_exact():
    amount = 9999.0
    rows = portfolio_rows(CUSTOM, amount)
    assert rows[-1]["total_planned"] == amount
    assert rows[-1]["allocation_pct"] == 100.0


def test_report_filename_format():
    name = report_filename("moderate", on_date=date(2026, 7, 13))
    assert name == "portfolio_moderate_2026-07-13.xlsx"


def test_build_workbook_returns_two_named_sheets():
    workbook = _open(build_portfolio_workbook(MODERATE, 10000.0, "moderate"))
    assert workbook.sheetnames == [PORTFOLIO_SHEET, JOURNAL_SHEET]


def test_portfolio_sheet_omits_plan_columns_for_lump_sum():
    workbook = _open(build_portfolio_workbook(MODERATE, 10000.0, "moderate"))
    headers = [c.value for c in workbook[PORTFOLIO_SHEET][1]]
    assert "monthly_contribution" not in headers


def test_portfolio_sheet_includes_plan_columns_for_a_plan():
    workbook = _open(
        build_portfolio_workbook(
            MODERATE, 10000.0, "moderate", 500.0, 6
        )
    )
    headers = [c.value for c in workbook[PORTFOLIO_SHEET][1]]
    assert "monthly_contribution" in headers


def test_portfolio_sheet_total_row_reconciles():
    sheet = _open(
        build_portfolio_workbook(MODERATE, 10000.0, "moderate")
    )[PORTFOLIO_SHEET]
    total = [c.value for c in sheet[sheet.max_row]]
    assert total[0] == "TOTAL"
    assert total[1] == 100
    assert total[2] == 10000


def test_portfolio_sheet_has_allocation_pie_chart():
    sheet = _open(
        build_portfolio_workbook(MODERATE, 10000.0, "moderate")
    )[PORTFOLIO_SHEET]
    assert len(sheet._charts) == 1
    assert isinstance(sheet._charts[0], PieChart)


def test_pie_chart_labels_show_name_and_percent():
    chart = _open(
        build_portfolio_workbook(MODERATE, 10000.0, "moderate")
    )[PORTFOLIO_SHEET]._charts[0]
    labels = chart.dataLabels
    assert labels is not None
    assert labels.showCatName is True
    assert labels.showPercent is True
    assert labels.showLeaderLines is True
    # Each slice names itself, so the redundant legend is dropped.
    assert chart.legend is None


def test_portfolio_remaining_is_a_live_formula():
    # Without DCA: target C, invested D, remaining E.
    sheet = _open(
        build_portfolio_workbook(MODERATE, 10000.0, "moderate")
    )[PORTFOLIO_SHEET]
    assert sheet["E2"].value == "=C2-D2"


def test_portfolio_remaining_formula_tracks_plan_columns():
    # The plan columns (initial C, monthly D) push total_planned to
    # E, invested_so_far to F and remaining to G, and the formula
    # must follow them rather than stay on the lump-sum columns.
    sheet = _open(
        build_portfolio_workbook(
            MODERATE, 10000.0, "moderate", 500.0, 12
        )
    )[PORTFOLIO_SHEET]
    assert sheet["G2"].value == "=E2-F2"


def test_journal_total_amount_is_a_guarded_formula():
    sheet = _open(
        build_portfolio_workbook(MODERATE, 10000.0, "moderate")
    )[JOURNAL_SHEET]
    formula = sheet["G2"].value
    assert formula.startswith("=IF(")
    assert "E2*F2" in formula


def test_journal_pnl_columns_stay_manual():
    # realized_pnl (I) and pnl_pct (J) must never be formulas.
    sheet = _open(
        build_portfolio_workbook(MODERATE, 10000.0, "moderate")
    )[JOURNAL_SHEET]
    for cell in ("I2", "J2", "I4", "J4"):
        value = sheet[cell].value
        assert value is None or not str(value).startswith("=")


def test_journal_sheet_ships_two_example_rows():
    sheet = _open(
        build_portfolio_workbook(MODERATE, 10000.0, "moderate")
    )[JOURNAL_SHEET]
    assert sheet["B2"].value == "BUY"
    assert sheet["B3"].value == "SELL"


def test_journal_example_rows_marked_and_styled():
    sheet = _open(
        build_portfolio_workbook(MODERATE, 10000.0, "moderate")
    )[JOURNAL_SHEET]
    # note column (K) flags both rows as examples...
    assert sheet["K2"].value == EXAMPLE_NOTE
    assert sheet["K3"].value == EXAMPLE_NOTE
    # ...and they are visually set apart (grey italic).
    assert sheet["A2"].font.italic
    assert sheet["A3"].font.italic


def test_journal_dropdowns_present_and_scoped():
    sheet = _open(
        build_portfolio_workbook(MODERATE, 10000.0, "moderate")
    )[JOURNAL_SHEET]
    validations = sheet.data_validations.dataValidation
    assert len(validations) == 3
    ranges = {str(dv.sqref) for dv in validations}
    assert f"B2:B{JOURNAL_LAST_ROW}" in ranges
    assert f"C2:C{JOURNAL_LAST_ROW}" in ranges
    assert f"H2:H{JOURNAL_LAST_ROW}" in ranges


def test_journal_asset_dropdown_lists_portfolio_classes():
    sheet = _open(
        build_portfolio_workbook(MODERATE, 10000.0, "moderate")
    )[JOURNAL_SHEET]
    asset_dv = next(
        dv
        for dv in sheet.data_validations.dataValidation
        if str(dv.sqref).startswith("C")
    )
    for label in PORTFOLIO_ASSET_CLASSES:
        assert label in asset_dv.formula1


def test_generate_report_summary_excludes_bytes():
    result = generate_portfolio_report(MODERATE, 10000.0, "moderate")
    assert result["status"] == "ready"
    assert "bytes" not in result["summary"]
    assert result["summary"]["asset_classes"] == list(
        PORTFOLIO_ASSET_CLASSES
    )


def test_generate_report_download_carries_bytes_and_name():
    result = generate_portfolio_report(MODERATE, 5000.0, "conservative")
    download = result["_download"]
    assert download["filename"].startswith("portfolio_conservative_")
    assert isinstance(download["bytes"], bytes)
    # The bytes are a real, reopenable workbook.
    assert _open(download["bytes"]).sheetnames == [
        PORTFOLIO_SHEET,
        JOURNAL_SHEET,
    ]
