from pathlib import Path
import pandas as pd

# --------------------------------------------------
# PROJECT SETTINGS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]

OUTPUT_DIR = PROJECT_DIR / "data" / "processed" / "extracted"

OUTPUT_FILE = OUTPUT_DIR / "cross_screenshot_test.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# TEST DATA
# --------------------------------------------------

# Each record represents one extracted driver rating
# from one screenshot.

DATA = [
    ["130440", "Kimi Antonelli", "Overtaking", 42],
    ["130551", "Kimi Antonelli", "Overtaking", 42],
    ["130600", "Kimi Antonelli", "Overtaking", 47],

    ["130440", "Kimi Antonelli", "Defending", 38],
    ["130551", "Kimi Antonelli", "Defending", 38],
    ["130600", "Kimi Antonelli", "Defending", 38],

    ["130440", "Sergio Perez", "Qualifying", 35],
    ["130548", "Sergio Perez", "Qualifying", 35],

    ["130625", "Esteban Ocon", "Race Start", 31],
    ["130631", "Esteban Ocon", "Race Start", 31],

    ["130700", "Lance Stroll", "Tyre Management", 29],
    ["130716", "Lance Stroll", "Tyre Management", 29],

    ["130720", None, "Overtaking", 40],

    ["130721", "Unknown Driver", "Defending", None],
]

COLUMNS = [
    "screenshot_id",
    "driver",
    "attribute",
    "rating",
]

df = pd.DataFrame(DATA, columns=COLUMNS)


# --------------------------------------------------
# CROSS-SCREENSHOT VALIDATION
# --------------------------------------------------

def validate_consistency(data):

    results = []

    grouped = data.groupby(
        ["driver", "attribute"],
        dropna=False
    )

    for (driver, attribute), group in grouped:

        ratings = group["rating"].dropna().astype(int).tolist()

        screenshots = group["screenshot_id"].tolist()

        # Check driver identification
        driver_missing = (
            pd.isna(driver)
            or driver == "Unknown Driver"
        )

        # Check rating availability
        rating_missing = len(ratings) == 0

        majority_rating = None

        # Classify missing information
        if driver_missing and rating_missing:

            status = "MISSING_DRIVER_AND_RATING"

        elif driver_missing:

            status = "MISSING_DRIVER"

        elif rating_missing:

            status = "MISSING_RATING"

        elif len(ratings) == 1:

            status = "SINGLE_OBSERVATION"
            majority_rating = ratings[0]

        elif len(set(ratings)) == 1:

            status = "CONSISTENT"
            majority_rating = ratings[0]

        else:

            counts = pd.Series(ratings).value_counts()

            highest_count = counts.max()

            majority_values = counts[
                counts == highest_count
            ].index.tolist()

            if len(majority_values) == 1 and highest_count > 1:

                majority_rating = int(majority_values[0])

                status = "MAJORITY_AGREEMENT"

            else:

                status = "CONFLICT_REVIEW"

        results.append({
            "driver": driver,
            "attribute": attribute,
            "observations": len(group),
            "unique_ratings": len(set(ratings)),
            "ratings": str(ratings),
            "majority_rating": majority_rating,
            "status": status,
            "screenshots": ", ".join(screenshots),
        })

    return pd.DataFrame(results)

# --------------------------------------------------
# RUN VALIDATION
# --------------------------------------------------

validation = validate_consistency(df)


# --------------------------------------------------
# TEST EXPECTED RESULTS
# --------------------------------------------------

expected_results = {

    ("Kimi Antonelli", "Overtaking"): "MAJORITY_AGREEMENT",

    ("Kimi Antonelli", "Defending"): "CONSISTENT",

    ("Sergio Perez", "Qualifying"): "CONSISTENT",

    ("Esteban Ocon", "Race Start"): "CONSISTENT",

    ("Lance Stroll", "Tyre Management"): "CONSISTENT",

    ("Unknown Driver", "Defending"): "MISSING_DRIVER_AND_RATING",

    ("None", "Overtaking"): "MISSING_DRIVER",
}

test_results = []

for (driver, attribute), expected_status in expected_results.items():

    actual_driver = None if driver == "None" else driver

    match = validation[
        (validation["driver"].isna() if actual_driver is None
         else validation["driver"] == actual_driver)
        & (validation["attribute"] == attribute)
    ]

    if len(match) == 1:

        actual_status = match.iloc[0]["status"]

    else:

        actual_status = "NOT_FOUND"

    test_results.append({
        "driver": driver,
        "attribute": attribute,
        "expected_status": expected_status,
        "actual_status": actual_status,
        "result": (
            "PASS"
            if expected_status == actual_status
            else "FAIL"
        ),
    })


# --------------------------------------------------
# SAVE REPORTS
# --------------------------------------------------

validation.to_csv(
    OUTPUT_FILE,
    index=False
)

test_report = pd.DataFrame(test_results)

TEST_OUTPUT = OUTPUT_DIR / "cross_screenshot_test_results.csv"

test_report.to_csv(
    TEST_OUTPUT,
    index=False
)


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

print("\nCROSS-SCREENSHOT CONSISTENCY TEST")
print("=" * 75)

print("\nDRIVER OBSERVATIONS")
print("-" * 75)

print(
    validation[
        [
            "driver",
            "attribute",
            "ratings",
            "majority_rating",
            "status",
        ]
    ].to_string(index=False)
)

print("\nTEST RESULTS")
print("-" * 75)

print(test_report.to_string(index=False))

passed = (test_report["result"] == "PASS").sum()

failed = (test_report["result"] == "FAIL").sum()

print("\nFINAL SUMMARY")
print("=" * 75)

print(f"Tests performed: {len(test_report)}")
print(f"Passed: {passed}")
print(f"Failed: {failed}")

if failed == 0:
    print("\nALL CROSS-SCREENSHOT TESTS PASSED")
else:
    print("\nSOME CROSS-SCREENSHOT TESTS FAILED")

print("\nSaved reports:")
print(OUTPUT_FILE)
print(TEST_OUTPUT)