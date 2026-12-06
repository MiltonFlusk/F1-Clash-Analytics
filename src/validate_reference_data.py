from pathlib import Path
import pandas as pd


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]

OUTPUT_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "extracted"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "reference_validation.csv"


# --------------------------------------------------
# 2. REFERENCE DATA
# --------------------------------------------------

SELECTED_DRIVER = "Arvid Lindblad"

REFERENCE_RATINGS = {
    "Overtaking": 36,
    "Defending": 39,
    "Qualifying": 30,
    "Race Start": 29,
    "Tyre Management": 34,
}

DATA = [
    ["Overtaking", "Left", "P. Gasly", 24, 12],
    ["Overtaking", "Right", "V. Bottas", 30, 6],

    ["Defending", "Left", "P. Gasly", 29, 10],
    ["Defending", "Right", "V. Bottas", 32, 7],

    ["Qualifying", "Left", "P. Gasly", 38, -8],
    ["Qualifying", "Right", "V. Bottas", 36, -6],

    ["Race Start", "Left", "P. Gasly", 19, 10],
    ["Race Start", "Right", "V. Bottas", 34, -5],

    ["Tyre Management", "Left", "P. Gasly", 33, 1],
    ["Tyre Management", "Right", "V. Bottas", 39, -5],
]

COLUMNS = [
    "attribute",
    "comparison_side",
    "comparison_driver",
    "comparison_rating",
    "difference",
]

df = pd.DataFrame(DATA, columns=COLUMNS)


# --------------------------------------------------
# 3. BASIC DATA VALIDATION
# --------------------------------------------------

expected_records = 10
expected_attributes = 5
expected_sides = {"Left", "Right"}

results = []

record_count_valid = len(df) == expected_records

attribute_count_valid = (
    df["attribute"].nunique() == expected_attributes
)

side_values_valid = (
    set(df["comparison_side"]) == expected_sides
)

missing_values = int(df.isna().sum().sum())

numeric_values_valid = (
    pd.api.types.is_numeric_dtype(df["comparison_rating"])
    and pd.api.types.is_numeric_dtype(df["difference"])
)


# --------------------------------------------------
# 4. RECONSTRUCT SELECTED DRIVER RATINGS
# --------------------------------------------------

for attribute, group in df.groupby("attribute", sort=False):

    left = group[group["comparison_side"] == "Left"]
    right = group[group["comparison_side"] == "Right"]

    left_rating = None
    right_rating = None

    if len(left) == 1:
        left_rating = int(
            left.iloc[0]["comparison_rating"]
            + left.iloc[0]["difference"]
        )

    if len(right) == 1:
        right_rating = int(
            right.iloc[0]["comparison_rating"]
            + right.iloc[0]["difference"]
        )

    reference_rating = REFERENCE_RATINGS[attribute]

    both_calculated = (
        left_rating is not None
        and right_rating is not None
    )

    calculations_agree = (
        both_calculated
        and left_rating == right_rating
    )

    reference_agrees = (
        calculations_agree
        and left_rating == reference_rating
    )

    if reference_agrees:
        status = "PASS"

    elif not both_calculated:
        status = "MISSING"

    else:
        status = "FAIL"

    results.append({
        "selected_driver": SELECTED_DRIVER,
        "attribute": attribute,
        "left_calculated_rating": left_rating,
        "right_calculated_rating": right_rating,
        "calculation_difference": (
            left_rating - right_rating
            if both_calculated
            else None
        ),
        "reference_rating": reference_rating,
        "calculations_agree": calculations_agree,
        "reference_agrees": reference_agrees,
        "status": status,
    })


# --------------------------------------------------
# 5. DATA QUALITY REPORT
# --------------------------------------------------

validation = pd.DataFrame(results)

validation.to_csv(OUTPUT_FILE, index=False)


# --------------------------------------------------
# 6. DISPLAY RESULTS
# --------------------------------------------------

print("\nREFERENCE DATA VALIDATION")
print("=" * 65)

print(f"Selected driver: {SELECTED_DRIVER}")
print(f"Records processed: {len(df)}")

print("\nBASIC DATA CHECKS")
print("-" * 65)

print(f"Record count valid: {record_count_valid}")
print(f"Attribute count valid: {attribute_count_valid}")
print(f"Comparison sides valid: {side_values_valid}")
print(f"Missing values: {missing_values}")
print(f"Numeric values valid: {numeric_values_valid}")

print("\nRATING RECONSTRUCTION")
print("-" * 65)

print(
    validation[
        [
            "attribute",
            "left_calculated_rating",
            "right_calculated_rating",
            "reference_rating",
            "status",
        ]
    ].to_string(index=False)
)

print("\nFINAL SUMMARY")
print("=" * 65)

print(f"Attributes validated: {len(validation)}")
print(f"Passed: {(validation['status'] == 'PASS').sum()}")
print(f"Failed: {(validation['status'] == 'FAIL').sum()}")
print(f"Missing: {(validation['status'] == 'MISSING').sum()}")

print("\nSaved validation report:")
print(OUTPUT_FILE)