from pathlib import Path
import pandas as pd

# --------------------------------------------------
# PROJECT SETTINGS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]

OUTPUT_DIR = PROJECT_DIR / "data" / "processed" / "extracted"

OUTPUT_FILE = OUTPUT_DIR / "weighted_rating_test.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# WEIGHTING CONFIGURATION
# --------------------------------------------------

WEIGHTS = {
    "Qualifying": 5,
    "Overtaking": 4,
    "Race Start": 3,
    "Defending": 2,
    "Tyre Management": 1,
}

TOTAL_WEIGHT = sum(WEIGHTS.values())


# --------------------------------------------------
# VERIFIED ARVID LINDBLAD REFERENCE DATA
# --------------------------------------------------

REFERENCE_DATA = {
    "Qualifying": 30,
    "Overtaking": 36,
    "Race Start": 29,
    "Defending": 39,
    "Tyre Management": 34,
}

EXPECTED_WEIGHTED_TOTAL = 493

EXPECTED_OVERALL = 493 / 15


# --------------------------------------------------
# WEIGHTED RATING CALCULATOR
# --------------------------------------------------

def calculate_weighted_rating(ratings):

    # Check for missing attributes
    missing = set(WEIGHTS) - set(ratings)

    if missing:
        raise ValueError(
            f"Missing attributes: {sorted(missing)}"
        )

    # Check for unexpected attributes
    unexpected = set(ratings) - set(WEIGHTS)

    if unexpected:
        raise ValueError(
            f"Unexpected attributes: {sorted(unexpected)}"
        )

    # Check that all ratings are numeric
    for attribute, rating in ratings.items():

        if not isinstance(rating, (int, float)):
            raise ValueError(
                f"Invalid rating for {attribute}"
            )

        if pd.isna(rating):
            raise ValueError(
                f"Missing rating for {attribute}"
            )

    # Calculate weighted total
    weighted_total = sum(
        ratings[attribute] * WEIGHTS[attribute]
        for attribute in WEIGHTS
    )

    # Calculate overall rating
    overall_rating = weighted_total / TOTAL_WEIGHT

    return weighted_total, overall_rating


# --------------------------------------------------
# VALIDATION FUNCTION
# --------------------------------------------------

def validate_weighted_total(ratings, supplied_total):

    calculated_total, overall = calculate_weighted_rating(ratings)

    if calculated_total != supplied_total:
        raise ValueError(
            f"Weighted total mismatch: "
            f"expected {calculated_total}, "
            f"received {supplied_total}"
        )

    return calculated_total, overall


# --------------------------------------------------
# TEST RESULTS
# --------------------------------------------------

test_results = []


def record_test(name, expected, actual, passed):

    test_results.append({
        "test": name,
        "expected": expected,
        "actual": actual,
        "result": "PASS" if passed else "FAIL",
    })


# --------------------------------------------------
# TEST 1: CORRECT WEIGHTED CALCULATION
# --------------------------------------------------

weighted_total, overall = calculate_weighted_rating(
    REFERENCE_DATA
)

record_test(
    "Correct weighted total",
    EXPECTED_WEIGHTED_TOTAL,
    weighted_total,
    weighted_total == EXPECTED_WEIGHTED_TOTAL,
)


# --------------------------------------------------
# TEST 2: ROUNDING
# --------------------------------------------------

rounded_overall = round(overall, 2)

record_test(
    "Correct rounded overall rating",
    32.87,
    rounded_overall,
    rounded_overall == 32.87,
)


# --------------------------------------------------
# TEST 3: MISSING ATTRIBUTE
# --------------------------------------------------

missing_data = REFERENCE_DATA.copy()

del missing_data["Defending"]

try:

    calculate_weighted_rating(missing_data)

    missing_detected = False
    missing_message = "No error detected"

except ValueError as error:

    missing_detected = "Missing attributes" in str(error)
    missing_message = str(error)


record_test(
    "Missing attribute detection",
    "Missing attributes",
    missing_message,
    missing_detected,
)


# --------------------------------------------------
# TEST 4: DUPLICATE ATTRIBUTE
# --------------------------------------------------

duplicate_data = [
    ["Qualifying", 30],
    ["Overtaking", 36],
    ["Race Start", 29],
    ["Defending", 39],
    ["Tyre Management", 34],
    ["Overtaking", 36],
]

duplicate_df = pd.DataFrame(
    duplicate_data,
    columns=["attribute", "rating"]
)

duplicate_detected = duplicate_df["attribute"].duplicated().any()

record_test(
    "Duplicate attribute detection",
    True,
    duplicate_detected,
    duplicate_detected,
)


# --------------------------------------------------
# TEST 5: INCORRECT WEIGHTED TOTAL
# --------------------------------------------------

try:

    validate_weighted_total(
        REFERENCE_DATA,
        supplied_total=500
    )

    incorrect_total_detected = False
    incorrect_total_message = "No error detected"

except ValueError as error:

    incorrect_total_detected = "Weighted total mismatch" in str(error)
    incorrect_total_message = str(error)


record_test(
    "Incorrect weighted total detection",
    "Weighted total mismatch",
    incorrect_total_message,
    incorrect_total_detected,
)


# --------------------------------------------------
# SAVE AND DISPLAY RESULTS
# --------------------------------------------------

results = pd.DataFrame(test_results)

results.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nWEIGHTED RATING VALIDATION")
print("=" * 75)

print("\nWEIGHTING CONFIGURATION")
print("-" * 75)

for attribute, weight in WEIGHTS.items():

    print(f"{attribute:<20} Weight: {weight}")

print(f"\nTotal weight: {TOTAL_WEIGHT}")

print("\nARVID LINDBLAD CALCULATION")
print("-" * 75)

print(f"Weighted total: {weighted_total}")
print(f"Overall rating: {overall}")
print(f"Displayed rating: {rounded_overall}")

print("\nTEST RESULTS")
print("-" * 75)

print(results.to_string(index=False))

passed = (results["result"] == "PASS").sum()

failed = (results["result"] == "FAIL").sum()

print("\nFINAL SUMMARY")
print("=" * 75)

print(f"Tests performed: {len(results)}")
print(f"Passed: {passed}")
print(f"Failed: {failed}")

if failed == 0:

    print("\nALL WEIGHTED RATING TESTS PASSED")

else:

    print("\nSOME WEIGHTED RATING TESTS FAILED")

print("\nSaved report:")
print(OUTPUT_FILE)