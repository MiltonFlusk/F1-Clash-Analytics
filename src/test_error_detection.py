from pathlib import Path
import pandas as pd

# --------------------------------------------------
# PROJECT SETTINGS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_DIR / "data" / "processed" / "extracted"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE = OUTPUT_DIR / "error_detection_test.csv"

# --------------------------------------------------
# VERIFIED REFERENCE DATA
# --------------------------------------------------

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

REFERENCE_RATINGS = {
    "Overtaking": 36,
    "Defending": 39,
    "Qualifying": 30,
    "Race Start": 29,
    "Tyre Management": 34,
}

original_data = pd.DataFrame(DATA, columns=COLUMNS)


# --------------------------------------------------
# VALIDATION FUNCTION
# --------------------------------------------------

def validate_data(df):

    errors = []

    expected_attributes = set(REFERENCE_RATINGS)
    expected_sides = {"Left", "Right"}

    # Check missing values
    if df.isna().any().any():
        errors.append("MISSING_VALUE")

    # Check duplicate comparison records
    duplicate_rows = df.duplicated(
        subset=["attribute", "comparison_side"]
    )

    if duplicate_rows.any():
        errors.append("DUPLICATE_RECORD")

    # Check that every attribute has one left and one right record
    for attribute in expected_attributes:

        group = df[df["attribute"] == attribute]

        left = group[group["comparison_side"] == "Left"]
        right = group[group["comparison_side"] == "Right"]

        if len(left) != 1 or len(right) != 1:
            errors.append("MISSING_OR_DUPLICATE_COMPARISON")
            continue

        # Reconstruct selected driver's rating
        left_rating = (
            left.iloc[0]["comparison_rating"]
            + left.iloc[0]["difference"]
        )

        right_rating = (
            right.iloc[0]["comparison_rating"]
            + right.iloc[0]["difference"]
        )

        # Check left and right calculations agree
        if left_rating != right_rating:
            errors.append("CALCULATION_DISAGREEMENT")

        # Check against manually verified reference
        if (
            left_rating != REFERENCE_RATINGS[attribute]
            or right_rating != REFERENCE_RATINGS[attribute]
        ):
            errors.append("REFERENCE_MISMATCH")

    # Check for unexpected attributes or comparison sides
    if set(df["attribute"].dropna()) != expected_attributes:
        errors.append("UNEXPECTED_OR_MISSING_ATTRIBUTE")

    if not set(df["comparison_side"].dropna()).issubset(expected_sides):
        errors.append("INVALID_COMPARISON_SIDE")

    # Check numeric columns
    for column in ["comparison_rating", "difference"]:

        if not pd.api.types.is_numeric_dtype(df[column]):
            errors.append("INVALID_NUMERIC_TYPE")

    return sorted(set(errors))


# --------------------------------------------------
# CREATE CONTROLLED ERROR TESTS
# --------------------------------------------------

test_cases = []


def run_test(test_name, test_data, expected_error):

    detected_errors = validate_data(test_data)

    passed = expected_error in detected_errors

    test_cases.append({
        "test": test_name,
        "expected_error": expected_error,
        "detected_errors": ", ".join(detected_errors),
        "test_result": "PASS" if passed else "FAIL",
    })


# TEST 1: Incorrect OCR rating
test_data = original_data.copy()
test_data.loc[0, "comparison_rating"] = 25

run_test(
    "Incorrect OCR rating",
    test_data,
    "REFERENCE_MISMATCH",
)


# TEST 2: Missing value
test_data = original_data.copy()
test_data.loc[0, "difference"] = None

run_test(
    "Missing difference",
    test_data,
    "MISSING_VALUE",
)


# TEST 3: Incorrect positive/negative sign
test_data = original_data.copy()
test_data.loc[0, "difference"] = -12

run_test(
    "Incorrect difference sign",
    test_data,
    "CALCULATION_DISAGREEMENT",
)


# TEST 4: Duplicate comparison record
test_data = original_data.copy()
test_data = pd.concat(
    [test_data, test_data.iloc[[0]]],
    ignore_index=True,
)

run_test(
    "Duplicate comparison record",
    test_data,
    "DUPLICATE_RECORD",
)


# TEST 5: Missing comparison record
test_data = original_data.copy()
test_data = test_data.drop(index=0).reset_index(drop=True)

run_test(
    "Missing comparison record",
    test_data,
    "MISSING_OR_DUPLICATE_COMPARISON",
)


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

results = pd.DataFrame(test_cases)

results.to_csv(OUTPUT_FILE, index=False)


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

print("\nERROR DETECTION TEST")
print("=" * 70)

print(results.to_string(index=False))

print("\nFINAL SUMMARY")
print("=" * 70)

passed = (results["test_result"] == "PASS").sum()
failed = (results["test_result"] == "FAIL").sum()

print(f"Tests performed: {len(results)}")
print(f"Errors detected: {passed}")
print(f"Errors missed: {failed}")

if failed == 0:
    print("\nALL ERROR DETECTION TESTS PASSED")
else:
    print("\nSOME ERROR DETECTION TESTS FAILED")

print("\nSaved report:")
print(OUTPUT_FILE)
