"""Portfolio report export (Tool 4) for Portfolio Coach.

Builds a two-sheet .xlsx workbook the user downloads and fills in
over time (D11/D12). Like the other tools
this is a pure builder (D10): it takes an allocation, an upfront
amount, a tier, and an optional monthly plan, and returns the
workbook as bytes. The Portfolio Lab calls it with the user's live
edited allocation; the tool-calling layer calls it with the saved
tier's recommended allocation (the model cannot see the Lab, D34).
One builder, two entry paths, so the numbers can never disagree.

The plan arguments mirror the projection's contribution model (D41)
so the sheet and the band always describe the same plan: a lump sum,
a lump sum plus a monthly contribution, or a monthly contribution
alone. The allocation splits the upfront money and each monthly
payment the same way.

Two sheets:
- Portfolio: one row per asset class plus a TOTAL row. Amounts are
  computed in Python (never Excel formulas, which break when the
  user inserts or deletes rows). invested_so_far ships as 0 and
  remaining as the full total_planned: the user's own tracking
  space. The plan columns appear only when there is a monthly
  contribution, so a lump-sum sheet is not padded with zeros.
- Journal: a transaction log with dropdown-validated action,
  asset_class, and reason columns (openpyxl DataValidation on rows
  2..JOURNAL_LAST_ROW), seeded with two worked example rows. P&L is
  manual entry only, because the correct cost-basis method varies by
  jurisdiction and an auto-calculation would silently mislead.

The asset_class vocabulary is shared by both sheets: the Journal
dropdown lists exactly the Portfolio sheet's asset classes, so a
logged transaction can always be tied back to a target row.
"""

from datetime import date
from io import BytesIO

from openpyxl import Workbook
from openpyxl.chart import PieChart, Reference
from openpyxl.chart.label import DataLabelList
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from tools.allocation import SUBBUCKETS

# Sheet names, kept as constants so a rename touches one place. The
# journal name is spelled out ("invest_journal") so the tab reads
# clearly on its own.
PORTFOLIO_SHEET = "Portfolio"
JOURNAL_SHEET = "invest_journal"

# Note text stamped on the shipped example rows so the user can tell
# them apart from their own entries at a glance (they are also shown
# in grey italic). English to match the rest of the app; swap here
# to localize.
EXAMPLE_NOTE = "Example — delete before use"

# Friendly, display-facing asset-class labels, keyed by the internal
# sub-bucket names. This is the single place the export vocabulary is
# authored; both sheets and the dropdown derive from it, so they
# cannot drift. Swap the values to change what the user sees.
ASSET_CLASS_LABELS = {
    "equity_core": "Equity core",
    "equity_satellite": "Equity satellite",
    "bonds_long": "Bonds long",
    "bonds_short": "Bonds short",
    "cash": "Cash",
}

# The asset classes, in the canonical sub-bucket order (SUBBUCKETS).
PORTFOLIO_ASSET_CLASSES = tuple(
    ASSET_CLASS_LABELS[sub] for sub in SUBBUCKETS
)

# Journal enumerations shown as Excel dropdowns.
JOURNAL_ACTIONS = ("BUY", "SELL")
JOURNAL_REASONS = (
    "PLAN",
    "DIP_BUY",
    "REBALANCE",
    "TAKE_PROFIT",
    "STOP_LOSS",
    "OTHER",
)

# Rows 2..JOURNAL_LAST_ROW get the dropdown validations, so the user
# has room to log transactions without re-applying validation.
JOURNAL_LAST_ROW = 500

# Excel number formats.
_PCT_FMT = "0.0"
_MONEY_FMT = "#,##0.00"
_DATE_FMT = "yyyy-mm-dd"

# Portfolio sheet columns. total_planned is the anchor: the capital
# the investor plans to put in. A pure lump sum needs nothing else,
# so initial_amount and monthly_contribution are inserted only when
# there IS a monthly plan -- otherwise they would restate
# total_planned and pad the sheet with a column of zeros.
_PORTFOLIO_BASE_HEADERS = (
    "asset_class",
    "allocation_pct",
    "total_planned",
    "invested_so_far",
    "remaining",
    "notes",
)

# Inserted after allocation_pct when a monthly plan is present.
_PLAN_HEADERS = ("initial_amount", "monthly_contribution")

_JOURNAL_HEADERS = (
    "date",
    "action",
    "asset_class",
    "ticker",
    "quantity",
    "price",
    "total_amount",
    "reason",
    "realized_pnl",
    "pnl_pct",
    "note",
)


def report_filename(tier: str, on_date: date | None = None) -> str:
    """Return the download filename, e.g. portfolio_moderate_....xlsx.

    Args:
        tier: The risk tier or "custom" label the sheet represents.
        on_date: Date stamp for the filename; defaults to today.

    Returns:
        A filename of the form portfolio_{tier}_{YYYY-MM-DD}.xlsx.
    """
    stamp = (on_date or date.today()).isoformat()
    return f"portfolio_{tier}_{stamp}.xlsx"


def plan_note(
    principal: float,
    monthly_contribution: float,
    contribution_months: int,
) -> str:
    """One-line description of the plan, for the TOTAL row's note.

    The sheet has no column for the contribution length (it is the
    same for every asset class), so the plan is spelled out once
    where the totals are read.
    """
    if monthly_contribution <= 0:
        return "lump sum"
    months = f"{contribution_months} months"
    if principal <= 0:
        return f"{monthly_contribution:,.2f}/month for {months}"
    return (
        f"{principal:,.2f} upfront + "
        f"{monthly_contribution:,.2f}/month for {months}"
    )


def portfolio_rows(
    detailed: dict,
    principal: float,
    monthly_contribution: float = 0.0,
    contribution_months: int = 0,
) -> list[dict]:
    """Compute the Portfolio sheet rows (pure, no Excel).

    One row per asset class plus a TOTAL row. Amounts are derived in
    Python so the sheet ships with correct static values. Split out
    from the workbook builder so the numbers can be unit-tested
    without opening a spreadsheet.

    The same three plans the projection models (D41) are expressed
    by the arguments alone, with no per-plan branching: a lump sum
    (monthly_contribution = 0), a lump sum plus a monthly plan, and
    a monthly plan alone (principal = 0). The allocation splits the
    upfront money and each monthly payment the same way.

    Args:
        detailed: Sub-bucket -> weight (percent points), the five
            SUBBUCKETS summing to about 100. Floats are allowed
            (the Lab produces fractional splits).
        principal: Upfront amount the weights apply to.
        monthly_contribution: Amount paid every month; 0 for a pure
            lump sum.
        contribution_months: How many months are paid. Ignored when
            monthly_contribution is 0.

    Returns:
        An ordered list of row dicts, ending with the TOTAL row.
        The TOTAL's allocation_pct is 100 and its amounts are the
        exact inputs (not the sum of the rounded rows), so every
        money column reconciles.
    """
    has_plan = monthly_contribution > 0 and contribution_months >= 1
    months = contribution_months if has_plan else 0
    monthly = monthly_contribution if has_plan else 0.0
    total_amount = principal + monthly * months

    rows = []
    for sub in SUBBUCKETS:
        pct = float(detailed.get(sub, 0))
        share = pct / 100.0
        planned = total_amount * share
        row = {
            "asset_class": ASSET_CLASS_LABELS[sub],
            "allocation_pct": round(pct, 1),
            "total_planned": round(planned, 2),
            "invested_so_far": 0.0,
            "remaining": round(planned, 2),
            "notes": "",
        }
        if has_plan:
            row["initial_amount"] = round(principal * share, 2)
            row["monthly_contribution"] = round(monthly * share, 2)
        rows.append(row)

    total = {
        "asset_class": "TOTAL",
        "allocation_pct": 100.0,
        "total_planned": round(total_amount, 2),
        "invested_so_far": 0.0,
        "remaining": round(total_amount, 2),
        "notes": plan_note(principal, monthly, months),
    }
    if has_plan:
        total["initial_amount"] = round(principal, 2)
        total["monthly_contribution"] = round(monthly, 2)
    rows.append(total)
    return rows


def _portfolio_headers(has_plan: bool) -> list[str]:
    """Header order, inserting the plan columns when there is one."""
    headers = list(_PORTFOLIO_BASE_HEADERS)
    if has_plan:
        at = headers.index("allocation_pct") + 1
        headers[at:at] = list(_PLAN_HEADERS)
    return headers


def _style_header(cell) -> None:
    """Bold a header cell (shared by both sheets)."""
    cell.font = Font(bold=True)
    cell.alignment = Alignment(vertical="center")


def _add_allocation_pie(sheet, headers, n_assets) -> None:
    """Add a native pie chart of the target allocation (D37).

    References the allocation_pct column over the asset rows only
    (the TOTAL row is excluded) with the asset_class names as slice
    labels, so editing an allocation updates the chart. Anchored
    below the table so it never overlaps the data.
    """
    col_idx = {name: i for i, name in enumerate(headers, start=1)}
    last_asset_row = 1 + n_assets  # header is row 1; assets follow
    chart = PieChart()
    chart.title = "Target allocation"
    chart.height = 7.5
    chart.width = 12
    data = Reference(
        sheet,
        min_col=col_idx["allocation_pct"],
        min_row=1,
        max_row=last_asset_row,
    )
    labels = Reference(
        sheet,
        min_col=col_idx["asset_class"],
        min_row=2,
        max_row=last_asset_row,
    )
    chart.add_data(data, titles_from_data=True)
    chart.set_categories(labels)

    # Slice labels: asset name + share, placed by Excel's best fit
    # (inside where they fit, outside with a leader line otherwise).
    # The legend is dropped since each slice now names itself.
    label_cfg = DataLabelList()
    label_cfg.showCatName = True
    label_cfg.showPercent = True
    label_cfg.showVal = False
    label_cfg.showSerName = False
    label_cfg.showLegendKey = False
    label_cfg.showBubbleSize = False
    label_cfg.dLblPos = "bestFit"
    label_cfg.showLeaderLines = True
    chart.dataLabels = label_cfg
    chart.legend = None

    total_row = 2 + n_assets  # the TOTAL row, just below the assets
    sheet.add_chart(chart, f"A{total_row + 2}")


def _build_portfolio_sheet(
    sheet, detailed, principal, monthly_contribution, months
) -> None:
    """Write the Portfolio sheet: header, rows, a pie chart, formats.

    remaining is a live formula (total_planned minus invested_so_far)
    so the sheet becomes a tracker: as the user fills in what they
    have invested, remaining updates. invested_so_far stays the
    user's own input; realized P&L is never auto-computed (cost-basis
    method is jurisdiction-specific, D12). A pie chart of the target
    allocation is added below the table (D37).
    """
    has_plan = monthly_contribution > 0 and months >= 1
    headers = _portfolio_headers(has_plan)
    money_cols = {
        "total_planned",
        "initial_amount",
        "monthly_contribution",
        "invested_so_far",
        "remaining",
    }
    letter_of = {
        name: get_column_letter(i)
        for i, name in enumerate(headers, start=1)
    }
    target_col = letter_of["total_planned"]
    invested_col = letter_of["invested_so_far"]

    for col, name in enumerate(headers, start=1):
        _style_header(sheet.cell(row=1, column=col, value=name))

    rows = portfolio_rows(
        detailed, principal, monthly_contribution, months
    )
    for r, row in enumerate(rows, start=2):
        for c, name in enumerate(headers, start=1):
            if name == "remaining":
                value = f"={target_col}{r}-{invested_col}{r}"
            else:
                value = row.get(name, "")
            cell = sheet.cell(row=r, column=c, value=value)
            if name == "allocation_pct":
                cell.number_format = _PCT_FMT
            elif name in money_cols:
                cell.number_format = _MONEY_FMT
        if rows[r - 2]["asset_class"] == "TOTAL":
            for c in range(1, len(headers) + 1):
                sheet.cell(row=r, column=c).font = Font(bold=True)

    _add_allocation_pie(sheet, headers, len(SUBBUCKETS))

    sheet.freeze_panes = "A2"
    widths = {
        "asset_class": 18,
        "allocation_pct": 14,
        "initial_amount": 15,
        "monthly_contribution": 20,
        "total_planned": 15,
        "invested_so_far": 16,
        "remaining": 14,
        "notes": 44,
    }
    for col, name in enumerate(headers, start=1):
        sheet.column_dimensions[
            sheet.cell(row=1, column=col).column_letter
        ].width = widths.get(name, 14)


def _list_validation(values) -> DataValidation:
    """A closed dropdown validation from a short value list."""
    formula = '"' + ",".join(values) + '"'
    validation = DataValidation(
        type="list", formula1=formula, allow_blank=True
    )
    validation.error = "Pick a value from the list."
    validation.errorTitle = "Invalid entry"
    validation.prompt = "Choose one of the listed values."
    return validation


def _example_journal_rows() -> list[list]:
    """Two worked example rows (one BUY, one SELL).

    total_amount is a static number, not quantity*price, because the
    sheet deliberately ships without embedded formulas. realized_pnl
    and pnl_pct are filled only on the SELL row, and only as manual
    illustrations.
    """
    core = ASSET_CLASS_LABELS["equity_core"]
    satellite = ASSET_CLASS_LABELS["equity_satellite"]
    return [
        [
            date(2026, 7, 8),
            "BUY",
            core,
            "VWCE",
            4,
            125.50,
            502.00,
            "PLAN",
            None,
            None,
            EXAMPLE_NOTE,
        ],
        [
            date(2026, 11, 20),
            "SELL",
            satellite,
            "NVDA",
            2,
            480.00,
            960.00,
            "TAKE_PROFIT",
            160.00,
            20.0,
            EXAMPLE_NOTE,
        ],
    ]


def _build_journal_sheet(sheet) -> None:
    """Write the Journal sheet: header, examples, dropdowns, formats."""
    for col, name in enumerate(_JOURNAL_HEADERS, start=1):
        _style_header(sheet.cell(row=1, column=col, value=name))

    example_rows = _example_journal_rows()
    example_font = Font(italic=True, color="808080")
    for r, row in enumerate(example_rows, start=2):
        for c, value in enumerate(row, start=1):
            cell = sheet.cell(row=r, column=c, value=value)
            cell.font = example_font

    # Column letters by header name, for formats and validations.
    col_of = {
        name: sheet.cell(row=1, column=i).column_letter
        for i, name in enumerate(_JOURNAL_HEADERS, start=1)
    }
    qty_col = col_of["quantity"]
    price_col = col_of["price"]
    total_col = col_of["total_amount"]
    for r in range(2, JOURNAL_LAST_ROW + 1):
        sheet[f"{col_of['date']}{r}"].number_format = _DATE_FMT
        for name in ("total_amount", "price", "realized_pnl"):
            sheet[f"{col_of[name]}{r}"].number_format = _MONEY_FMT
        # Live line total: quantity * price, blank until both are
        # entered (so empty rows do not show a distracting 0). This
        # overrides the example rows' static totals with the same
        # value. realized P&L stays manual on purpose (D12).
        sheet[f"{total_col}{r}"] = (
            f'=IF(OR({qty_col}{r}="",{price_col}{r}=""),'
            f'"",{qty_col}{r}*{price_col}{r})'
        )

    action_dv = _list_validation(JOURNAL_ACTIONS)
    asset_dv = _list_validation(PORTFOLIO_ASSET_CLASSES)
    reason_dv = _list_validation(JOURNAL_REASONS)
    sheet.add_data_validation(action_dv)
    sheet.add_data_validation(asset_dv)
    sheet.add_data_validation(reason_dv)

    def _range(name: str) -> str:
        letter = col_of[name]
        return f"{letter}2:{letter}{JOURNAL_LAST_ROW}"

    action_dv.add(_range("action"))
    asset_dv.add(_range("asset_class"))
    reason_dv.add(_range("reason"))

    sheet.freeze_panes = "A2"
    widths = {
        "date": 12,
        "action": 9,
        "asset_class": 18,
        "ticker": 10,
        "quantity": 10,
        "price": 12,
        "total_amount": 14,
        "reason": 14,
        "realized_pnl": 14,
        "pnl_pct": 10,
        "note": 24,
    }
    for name, letter in col_of.items():
        sheet.column_dimensions[letter].width = widths.get(name, 12)


def build_portfolio_workbook(
    detailed: dict,
    principal: float,
    tier: str,
    monthly_contribution: float = 0.0,
    contribution_months: int = 0,
) -> bytes:
    """Build the two-sheet portfolio workbook and return it as bytes.

    Args:
        detailed: Sub-bucket -> weight (percent points), summing to
            about 100. From the Lab (edited) or a model portfolio.
        principal: Upfront amount the weights apply to.
        tier: Risk tier or "custom", used only for context here (the
            filename is built separately by report_filename).
        monthly_contribution: Amount paid every month; 0 for a pure
            lump sum. When set, the Portfolio sheet gains the
            initial_amount and monthly_contribution columns.
        contribution_months: How many months are paid.

    Returns:
        The .xlsx file contents as bytes, ready for a download button
        or an in-memory handoff to the app.
    """
    workbook = Workbook()
    portfolio = workbook.active
    portfolio.title = PORTFOLIO_SHEET
    _build_portfolio_sheet(
        portfolio,
        detailed,
        principal,
        monthly_contribution,
        contribution_months,
    )

    journal = workbook.create_sheet(JOURNAL_SHEET)
    _build_journal_sheet(journal)

    buffer = BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()


def generate_portfolio_report(
    detailed: dict,
    principal: float,
    tier: str,
    monthly_contribution: float = 0.0,
    contribution_months: int = 0,
) -> dict:
    """Tool 4 core: build the workbook and a model-facing summary.

    Returns both a short summary the LLM can describe to the user and
    the raw file bytes for the app to serve. The bytes live under the
    "_download" key: the tool-calling layer strips underscore-prefixed
    keys before sending the result back to the model (bytes are not
    JSON, and the model does not need them), while the app reads
    "_download" to render the download button.

    Args:
        detailed: Sub-bucket -> weight (percent points).
        principal: Upfront amount.
        tier: Risk tier or "custom" (drives the filename).
        monthly_contribution: Amount paid every month; 0 for a pure
            lump sum.
        contribution_months: How many months are paid.

    Returns:
        A dict with "status", a "summary" the model can read, and a
        private "_download" carrying the filename and bytes.
    """
    workbook_bytes = build_portfolio_workbook(
        detailed,
        principal,
        tier,
        monthly_contribution,
        contribution_months,
    )
    filename = report_filename(tier)
    has_plan = monthly_contribution > 0 and contribution_months >= 1
    months = contribution_months if has_plan else 0
    monthly = monthly_contribution if has_plan else 0.0
    summary = {
        "tier": tier,
        "principal": round(float(principal), 2),
        "monthly_contribution": round(monthly, 2),
        "contribution_months": months,
        "total_planned": round(principal + monthly * months, 2),
        "asset_classes": list(PORTFOLIO_ASSET_CLASSES),
        "sheets": [PORTFOLIO_SHEET, JOURNAL_SHEET],
    }
    return {
        "status": "ready",
        "summary": summary,
        "_download": {
            "filename": filename,
            "bytes": workbook_bytes,
        },
    }
