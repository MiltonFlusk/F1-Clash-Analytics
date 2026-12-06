from pathlib import Path
import re
import pandas as pd

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill, Border, Side, Alignment
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "extracted"

NUMERIC_FILE = DATA / "final_numeric_extraction.csv"
REVIEW_FILE = DATA / "final_numeric_review.csv"
DRIVER_FILE = DATA / "driver_name_candidates.csv"

OUTPUT_FILE = ROOT / "F1_Clash_Analytics_Final.xlsx"


# ============================================================
# 2. LOAD SOURCE DATA
# ============================================================

for file in [NUMERIC_FILE, REVIEW_FILE, DRIVER_FILE]:
    if not file.exists():
        raise FileNotFoundError(f"Missing source file: {file}")

numeric = pd.read_csv(NUMERIC_FILE)
review = pd.read_csv(REVIEW_FILE)
drivers = pd.read_csv(DRIVER_FILE)


def screenshot_id(value):
    matches = re.findall(r"(\d{6})", str(value))
    if not matches:
        raise ValueError(f"Cannot identify screenshot: {value}")
    return matches[-1]


numeric["screenshot_id"] = numeric["screenshot"].apply(screenshot_id)
review["screenshot_id"] = review["screenshot"].apply(screenshot_id)
drivers["screenshot_id"] = drivers["screenshot"].apply(screenshot_id)


# ============================================================
# 3. VALIDATE SOURCE DATA
# ============================================================

if len(numeric) != 640:
    raise ValueError(f"Expected 640 numeric records, found {len(numeric)}")

if len(review) != 160:
    raise ValueError(f"Expected 160 review records, found {len(review)}")

if len(drivers) != 32:
    raise ValueError(f"Expected 32 driver records, found {len(drivers)}")

if review.duplicated(["screenshot_id", "attribute"]).any():
    raise ValueError("Duplicate screenshot/attribute records detected.")

if drivers["screenshot_id"].duplicated().any():
    raise ValueError("Duplicate driver recognition records detected.")

if review["reconciliation_status"].ne("RECONCILED").any():
    raise ValueError("Some attribute records are not reconciled.")

rating_columns = [
    "left_calculated_selected_rating",
    "right_calculated_selected_rating"
]

if review[rating_columns].isna().any().any():
    raise ValueError("Missing reconstructed ratings detected.")

if set(review["screenshot_id"]) != set(drivers["screenshot_id"]):
    raise ValueError("Screenshot IDs do not match between review and driver files.")


# ============================================================
# 4. DRIVER RECOGNITION LOOKUP
# ============================================================

driver_lookup = drivers.set_index("screenshot_id").to_dict("index")


# ============================================================
# 5. BUILD RAW COMPARISONS
# ============================================================

raw_records = []

for _, row in review.iterrows():

    sid = row["screenshot_id"]
    driver = driver_lookup[sid]

    for side in ["left", "right"]:

        comparison_name = driver.get(f"{side}_driver_clean")
        comparison_status = driver.get(f"{side}_driver_status")

        comparison_rating = row[f"{side}_rating"]
        difference = row[f"{side}_difference"]
        selected_rating = row[f"{side}_calculated_selected_rating"]

        raw_records.append({
            "Screenshot ID": sid,
            "Selected Driver": driver["selected_driver"],
            "Selected Driver Status": driver["selected_status"],
            "Comparison Side": side.title(),
            "Comparison Driver": comparison_name,
            "Comparison Driver Status": comparison_status,
            "Attribute": row["attribute"],
            "Comparison Driver Rating": comparison_rating,
            "Signed Difference": difference,
            "Reconstructed Selected Rating": selected_rating,
            "Reconciliation Status": row["reconciliation_status"]
        })

raw_df = pd.DataFrame(raw_records)


# ============================================================
# 6. BUILD DRIVER RATINGS
# ============================================================

rating_records = []

for _, row in review.iterrows():

    sid = row["screenshot_id"]
    driver = driver_lookup[sid]

    left_rating = row["left_calculated_selected_rating"]
    right_rating = row["right_calculated_selected_rating"]

    rating_records.append({
        "Screenshot ID": sid,
        "Selected Driver": driver["selected_driver"],
        "Driver Recognition Status": driver["selected_status"],
        "Attribute": row["attribute"],
        "Left Reconstructed Rating": left_rating,
        "Right Reconstructed Rating": right_rating,
        "Final Rating": left_rating,
        "Difference Between Calculations": left_rating - right_rating,
        "Reconciliation Status": row["reconciliation_status"]
    })

ratings_df = pd.DataFrame(rating_records)


# ============================================================
# 7. BUILD DATA QUALITY
# ============================================================

quality_records = []

for _, row in review.iterrows():

    sid = row["screenshot_id"]
    driver = driver_lookup[sid]

    for side in ["left", "right"]:

        quality_records.append({
            "Screenshot ID": sid,
            "Selected Driver": driver["selected_driver"],
            "Driver Recognition Status": driver["selected_status"],
            "Attribute": row["attribute"],
            "Comparison Side": side.title(),
            "Comparison Driver": driver.get(f"{side}_driver_clean"),
            "Comparison Driver Status": driver.get(f"{side}_driver_status"),
            "Comparison Rating": row[f"{side}_rating"],
            "Signed Difference": row[f"{side}_difference"],
            "Reconstructed Rating": row[f"{side}_calculated_selected_rating"],
            "Reconciliation Status": row["reconciliation_status"],
            "Calculation Check": "PASS"
            if abs(
                row["left_calculated_selected_rating"]
                - row["right_calculated_selected_rating"]
            ) < 0.000001
            else "FAIL"
        })

quality_df = pd.DataFrame(quality_records)


# ============================================================
# 8. BUILD DRIVER SUMMARY
# ============================================================

WEIGHTS = {
    "Qualifying": 5,
    "Overtaking": 4,
    "Race Start": 3,
    "Defending": 2,
    "Tyre Management": 1
}

summary_records = []

for driver_name, group in ratings_df.groupby("Selected Driver"):

    record = {
        "Driver": driver_name,
        "Screenshots Observed": group["Screenshot ID"].nunique(),
        "Observations": len(group),
        "Recognition Statuses": ", ".join(
            sorted(group["Driver Recognition Status"].dropna().unique())
        )
    }

    weighted_values = []

    for attribute, weight in WEIGHTS.items():

        values = group.loc[
            group["Attribute"] == attribute, "Final Rating"
        ].dropna()

        average = values.mean() if len(values) else None

        record[f"{attribute} Average"] = average
        record[f"{attribute} Observations"] = len(values)

        if average is not None:
            weighted_values.append((average, weight))

    if len(weighted_values) == 5:
        record["Weighted Overall Average"] = sum(
            value * weight for value, weight in weighted_values
        ) / sum(weight for _, weight in weighted_values)
    else:
        record["Weighted Overall Average"] = None

    summary_records.append(record)

summary_df = pd.DataFrame(summary_records)

summary_df = summary_df.sort_values(
    "Weighted Overall Average",
    ascending=False,
    na_position="last"
)


# ============================================================
# 9. CREATE EXCEL WORKBOOK
# ============================================================

wb = Workbook()

readme = wb.active
readme.title = "Read Me"

sheets = {
    "Raw Comparisons": raw_df,
    "Driver Ratings": ratings_df,
    "Data Quality": quality_df,
    "Driver Summary": summary_df
}


# ============================================================
# 10. READ ME SHEET
# ============================================================

readme_content = [
    ["F1 CLASH ANALYTICS"],
    ["Final analytical workbook"],
    [""],
    ["PROJECT OVERVIEW"],
    ["This workbook contains reconstructed driver ratings from 32 F1 Clash screenshots."],
    [""],
    ["SOURCE DATA"],
    ["Numeric extraction: final_numeric_extraction.csv"],
    ["Reconciliation review: final_numeric_review.csv"],
    ["Driver recognition: driver_name_candidates.csv"],
    [""],
    ["RATING RECONSTRUCTION"],
    ["Selected Driver Rating = Comparison Driver Rating + Signed Difference"],
    ["Both comparison sides independently reconstruct the selected driver's rating."],
    ["All 160 screenshot/attribute combinations passed reconciliation."],
    [""],
    ["WEIGHTED OVERALL FORMULA"],
    ["(5 × Qualifying + 4 × Overtaking + 3 × Race Start + 2 × Defending + Tyre Management) / 15"],
    [""],
    ["ATTRIBUTE WEIGHTS"],
    ["Qualifying", 5],
    ["Overtaking", 4],
    ["Race Start", 3],
    ["Defending", 2],
    ["Tyre Management", 1],
    [""],
    ["IMPORTANT DATA NOTES"],
    ["Driver recognition statuses are preserved from the source data."],
    ["ROSTER_INFERENCE_REVIEW means the name was inferred from the roster and is not user-confirmed."],
    ["Repeated driver observations are retained in the source sheets."],
    ["Driver Summary averages repeated observations; it is not a replacement for the underlying records."],
    ["Original screenshots and CSV source files are not modified."]
]

for row in readme_content:
    readme.append(row)


# ============================================================
# 11. ADD DATA SHEETS
# ============================================================

for sheet_name, dataframe in sheets.items():

    ws = wb.create_sheet(sheet_name)

    ws.append(list(dataframe.columns))

    for record in dataframe.itertuples(index=False, name=None):
        ws.append([
            None if pd.isna(value) else value
            for value in record
        ])


# ============================================================
# 12. FORMATTING
# ============================================================

navy = "17365D"
blue = "1F4E78"
white = "FFFFFF"
light_blue = "D9EAF7"
green = "E2F0D9"

thin_grey = Side(style="thin", color="D9E1F2")

for ws in wb.worksheets:

    ws.freeze_panes = "A2"
    ws.sheet_view.showGridLines = False

    if ws.title != "Read Me":

        ws.auto_filter.ref = ws.dimensions

        if ws.max_row >= 2 and ws.max_column >= 1:

            table_name = re.sub(r"[^A-Za-z0-9]", "", ws.title) + "Table"

            table = Table(
                displayName=table_name,
                ref=ws.dimensions
            )

            style = TableStyleInfo(
                name="TableStyleMedium2",
                showFirstColumn=False,
                showLastColumn=False,
                showRowStripes=True,
                showColumnStripes=False
            )

            table.tableStyleInfo = style
            ws.add_table(table)

    for cell in ws[1]:

        cell.fill = PatternFill("solid", fgColor=navy)
        cell.font = Font(color=white, bold=True)
        cell.alignment = Alignment(
            horizontal="center",
            vertical="center",
            wrap_text=True
        )

    ws.row_dimensions[1].height = 30

    for row in ws.iter_rows(min_row=2):

        for cell in row:
            cell.border = Border(bottom=thin_grey)
            cell.alignment = Alignment(vertical="center")

    for column_cells in ws.columns:

        column_letter = get_column_letter(column_cells[0].column)

        max_length = max(
            len(str(cell.value)) if cell.value is not None else 0
            for cell in column_cells
        )

        ws.column_dimensions[column_letter].width = min(
            max(max_length + 3, 14),
            42
        )

    ws.sheet_properties.pageSetUpPr.fitToPage = True


# Read Me formatting

readme.merge_cells("A1:B1")
readme["A1"].font = Font(size=20, bold=True, color=white)
readme["A1"].fill = PatternFill("solid", fgColor=navy)
readme["A1"].alignment = Alignment(vertical="center")

readme.merge_cells("A2:B2")
readme["A2"].font = Font(size=12, italic=True, color=blue)

for row in range(1, readme.max_row + 1):

    label = readme.cell(row, 1).value

    if label in [
        "PROJECT OVERVIEW",
        "SOURCE DATA",
        "RATING RECONSTRUCTION",
        "WEIGHTED OVERALL FORMULA",
        "ATTRIBUTE WEIGHTS",
        "IMPORTANT DATA NOTES"
    ]:

        readme.cell(row, 1).font = Font(bold=True, color=blue)

readme.column_dimensions["A"].width = 105
readme.column_dimensions["B"].width = 18
readme.freeze_panes = "A4"


# Conditional formatting for ratings

for sheet_name in ["Driver Ratings", "Driver Summary"]:

    ws = wb[sheet_name]

    for column in range(1, ws.max_column + 1):

        header = ws.cell(1, column).value

        if header and ("Rating" in str(header) or "Average" in str(header)):

            letter = get_column_letter(column)

            ws.conditional_formatting.add(
                f"{letter}2:{letter}{ws.max_row}",
                ColorScaleRule(
                    start_type="min",
                    start_color="F8696B",
                    mid_type="percentile",
                    mid_value=50,
                    mid_color="FFEB84",
                    end_type="max",
                    end_color="63BE7B"
                )
            )


# ============================================================
# 13. SAVE AND VERIFY
# ============================================================

wb.save(OUTPUT_FILE)

check = load_workbook(OUTPUT_FILE, read_only=True)

print("\nWORKBOOK CREATED SUCCESSFULLY")
print("Location:", OUTPUT_FILE)
print("\nWorksheets:")

for ws in check.worksheets:
    print(f"{ws.title}: {ws.max_row - 1} data rows")

print("\nValidation:")
print("Screenshots:", review["screenshot_id"].nunique())
print("Selected drivers:", drivers["selected_driver"].nunique())
print("Raw comparisons:", len(raw_df))
print("Driver ratings:", len(ratings_df))
print("Data quality records:", len(quality_df))
print("Driver summary records:", len(summary_df))

check.close()

print("\nAll source files were preserved.")