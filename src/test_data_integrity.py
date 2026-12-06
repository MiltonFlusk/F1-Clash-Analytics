from pathlib import Path
import pandas as pd

# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_DIR / "data" / "processed" / "extracted"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "data_integrity_test.csv"

MIN_RATING = 0
MAX_RATING = 100

# --------------------------------------------------
# REFERENCE DATA
# --------------------------------------------------

DATA = [
    ["Overtaking", "Left", "P. Gasly", 24, 12, "Teal"],
    ["Overtaking", "Right", "V. Bottas", 30, 6, "Teal"],
    ["Defending", "Left", "P. Gasly", 29, 10, "Teal"],
    ["Defending", "Right", "V. Bottas", 32, 7, "Teal"],
    ["Qualifying", "Left", "P. Gasly", 38, -8, "Red"],
    ["Qualifying", "Right", "V. Bottas", 36, -6, "Red"],
    ["Race Start", "Left", "P. Gasly", 19, 10, "Teal"],
    ["Race Start", "Right", "V. Bottas", 34, -5, "Red"],
    ["Tyre Management", "Left", "P. Gasly", 33, 1, "Teal"],
    ["Tyre Management", "Right", "V. Bottas", 39, -5, "Red"],
]

COLUMNS = [
    "attribute",
    "comparison_side",
    "comparison_driver",
    "comparison_rating",
    "difference",
    "detected_colour",
]

original_data = pd.DataFrame(DATA, columns=COLUMNS)


# --------------------------------------------------
# VALIDATION FUNCTION
# --------------------------------------------------

def validate_integrity(df):

    errors = []

    # Check comparison ratings
    for index, row in df.iterrows():

        rating = row["comparison_rating"]

        if pd.isna(rating):
            errors.append(f"MISSING_RATING_ROW_{index}")
            continue

        if not MIN_RATING <= rating <= MAX_RATING:
            errors.append(f"RATING_OUT_OF_RANGE_ROW_{index}")

    # Check sign and colour consistency
    for index, row in df.iterrows():

        difference = row["difference"]
        colour = row["detected_colour"]

        if pd.isna(difference) or pd.isna(colour):
            errors.append(f"MISSING_SIGN_OR_COLOUR_ROW_{index}")
            continue

        if difference > 0 and colour != "Teal":
            errors.append(f"SIGN_COLOUR_MISMATCH_ROW_{index}")

        elif difference < 0 and colour != "Red":
            errors.append(f"SIGN_COLOUR_MISMATCH_ROW_{index}")

        elif difference == 0 and colour != "Neutral":
            errors.append(f"ZERO_DIFFERENCE_COLOUR_MISMATCH_ROW_{index}")

    return sorted(set(errors))


# --------------------------------------------------
# TEST 1: VALID REFERENCE DATA
# --------------------------------------------------

valid_errors = validate_integrity(original_data)

test_results = [{
    "test": "Valid reference data",
    "expected": "No errors",
    "detected": ", ".join(valid_errors) if valid_errors else "None",
    "result": "PASS" if not valid_errors else "FAIL",
}]


# --------------------------------------------------
# TEST 2: RATING OUTSIDE PERMITTED RANGE
# --------------------------------------------------

test_data = original_data.copy()
test_data.loc[0, "comparison_rating"] = 125

errors = validate_integrity(test_data)

test_results.append({
    "test": "Rating above maximum",
    "expected": "RATING_OUT_OF_RANGE",
    "detected": ", ".join(errors),
    "result": (
        "PASS"
        if any("RATING_OUT_OF_RANGE" in error for error in errors)
        else "FAIL"
    ),
})


# --------------------------------------------------
# TEST 3: NEGATIVE DIFFERENCE WITH TEAL COLOUR
# --------------------------------------------------

test_data = original_data.copy()
test_data.loc[4, "detected_colour"] = "Teal"

errors = validate_integrity(test_data)

test_results.append({
    "test": "Negative difference with teal colour",
    "expected": "SIGN_COLOUR_MISMATCH",
    "detected": ", ".join(errors),
    "result": (
        "PASS"
        if any("SIGN_COLOUR_MISMATCH" in error for error in errors)
        else "FAIL"
    ),
})


# --------------------------------------------------
# TEST 4: POSITIVE DIFFERENCE WITH RED COLOUR
# --------------------------------------------------

test_data = original_data.copy()
test_data.loc[0, "detected_colour"] = "Red"

errors = validate_integrity(test_data)

test_results.append({
    "test": "Positive difference with red colour",
    "expected": "SIGN_COLOUR_MISMATCH",
    "detected": ", ".join(errors),
    "result": (
        "PASS"
        if any("SIGN_COLOUR_MISMATCH" in error for error in errors)
        else "FAIL"
    ),
})


# --------------------------------------------------
# SAVE AND DISPLAY RESULTS
# --------------------------------------------------

results = pd.DataFrame(test_results)

results.to_csv(OUTPUT_FILE, index=False)

print("\nDATA INTEGRITY TEST")
print("=" * 75)

print(results.to_string(index=False))

passed = (results["result"] == "PASS").sum()
failed = (results["result"] == "FAIL").sum()

print("\nFINAL SUMMARY")
print("=" * 75)
print(f"Tests performed: {len(results)}")
print(f"Passed: {passed}")
print(f"Failed: {failed}")

if failed == 0:
    print("\nALL DATA INTEGRITY TESTS PASSED")
else:
    print("\nSOME DATA INTEGRITY TESTS FAILED")

print("\nSaved report:")
print(OUTPUT_FILE)
