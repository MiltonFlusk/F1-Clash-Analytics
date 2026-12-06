
from pathlib import Path

import cv2
import pytesseract
import pandas as pd

from pytesseract import Output


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]

SCREENSHOT_DIR = PROJECT_DIR / "data" / "raw" / "screenshots"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Tesseract installation
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


# --------------------------------------------------
# 2. OCR SETTINGS
# --------------------------------------------------

ATTRIBUTES = [
    "Overtaking",
    "Defending",
    "Qualifying",
    "Race Start",
    "Tyre Management",
]

CONFIG = "--oem 3 --psm 11"


# --------------------------------------------------
# 3. FIND SCREENSHOTS
# --------------------------------------------------

images = sorted([
    file for file in SCREENSHOT_DIR.iterdir()
    if file.suffix.lower() in {".png", ".jpg", ".jpeg"}
])

if not images:
    raise FileNotFoundError(
        f"No screenshots found in {SCREENSHOT_DIR}"
    )


# --------------------------------------------------
# 4. PROCESS EACH SCREENSHOT
# --------------------------------------------------

all_results = []

for image_path in images:

    print(f"\nProcessing: {image_path.name}")

    image = cv2.imread(str(image_path))

    if image is None:
        print("Could not open image. Skipping.")
        continue

    # Keep original dimensions for accurate coordinates
    original_height, original_width = image.shape[:2]

    # Improve OCR readability
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    enlarged = cv2.resize(
        gray,
        None,
        fx=2,
        fy=2,
        interpolation=cv2.INTER_CUBIC
    )

    # OCR with word-level positions
    results = pytesseract.image_to_data(
        enlarged,
        output_type=Output.DATAFRAME,
        config=CONFIG
    )

    # Remove empty results
    results = results.dropna(subset=["text"]).copy()

    results["text"] = results["text"].astype(str).str.strip()

    results = results[
        (results["text"] != "") &
        (results["conf"] >= 0)
    ]

    # Convert coordinates back to original screenshot size
    for column in ["left", "top", "width", "height"]:
        results[column] = results[column] / 2

    results["screenshot"] = image_path.name

    results["original_width"] = original_width
    results["original_height"] = original_height

    all_results.append(results)

    print(f"Words detected: {len(results)}")


# --------------------------------------------------

# --------------------------------------------------
# 5. SAVE COMBINED OCR DATA
# --------------------------------------------------

if not all_results:
    raise ValueError("No OCR results were produced.")

combined = pd.concat(all_results, ignore_index=True)

# Create a separate folder for the new extraction
RAW_OUTPUT_DIR = OUTPUT_DIR / "raw_ocr"
RAW_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Save using a new filename
output_file = RAW_OUTPUT_DIR / "comparison_ocr_raw.csv"

combined.to_csv(output_file, index=False)

print("\nOCR extraction complete.")
print(f"Screenshots processed: {len(all_results)}")
print(f"Words detected: {len(combined)}")
print(f"Saved to: {output_file}")

print("\nExtracted text preview:")

print(
    combined[
        ["screenshot", "text", "conf", "left", "top", "width", "height"]
    ].to_string(index=False)
)
