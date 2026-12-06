from pathlib import Path
import re
import cv2
import pytesseract
import pandas as pd

# ==================================================
# PATHS
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "numeric_crops_stage3"
    / "multi_screenshot_pilot_v2"
    / "upscaled_3x"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "numeric_crops_stage3"
    / "multi_screenshot_pilot_v2"
)

OUTPUT_FILE = OUTPUT_DIR / "multi_pilot_ocr_diagnostic.csv"

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

# ==================================================
# OCR CONFIGURATION
# ==================================================

RATING_PSMS = [8, 13]
DIFFERENCE_PSMS = [7, 13]

# ==================================================
# HELPER FUNCTIONS
# ==================================================

def read_digits(image, psm):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    _, otsu = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    config = (
        f"--oem 3 --psm {psm} "
        "-c tessedit_char_whitelist=0123456789"
    )

    raw_text = pytesseract.image_to_string(
        otsu,
        config=config
    )

    digits = re.sub(r"\D", "", raw_text)

    return raw_text.strip(), digits


def detect_sign(image):

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    teal_mask = cv2.inRange(
        hsv,
        (85, 60, 60),
        (105, 255, 255)
    )

    red_low = cv2.inRange(
        hsv,
        (0, 60, 60),
        (10, 255, 255)
    )

    red_high = cv2.inRange(
        hsv,
        (170, 60, 60),
        (179, 255, 255)
    )

    red_mask = cv2.bitwise_or(red_low, red_high)

    teal_pixels = cv2.countNonZero(teal_mask)
    red_pixels = cv2.countNonZero(red_mask)

    if teal_pixels > red_pixels and teal_pixels > 0:
        return "+", teal_pixels, red_pixels

    if red_pixels > teal_pixels and red_pixels > 0:
        return "-", teal_pixels, red_pixels

    return "UNCERTAIN", teal_pixels, red_pixels


# ==================================================
# PROCESS CROPS
# ==================================================

if not INPUT_DIR.exists():
    raise FileNotFoundError(f"Input folder not found: {INPUT_DIR}")

crop_files = sorted(INPUT_DIR.glob("*.png"))

if not crop_files:
    raise FileNotFoundError("No crop images found.")

results = []

for crop_path in crop_files:

    image = cv2.imread(str(crop_path))

    if image is None:
        print(f"Could not read: {crop_path.name}")
        continue

    parts = crop_path.stem.split("__")

    if len(parts) != 3:
        print(f"Unexpected filename: {crop_path.name}")
        continue

    screenshot_id, attribute, crop_type = parts

    is_difference = "difference" in crop_type.lower()

    psms = DIFFERENCE_PSMS if is_difference else RATING_PSMS

    readings = {}

    for psm in psms:

        raw_text, digits = read_digits(image, psm)

        readings[psm] = digits

        results.append({
            "screenshot": screenshot_id,
            "attribute": attribute,
            "crop_type": crop_type,
            "crop_file": crop_path.name,
            "measurement_type": (
                "DIFFERENCE" if is_difference else "RATING"
            ),
            "psm": psm,
            "raw_ocr_text": raw_text,
            "ocr_digits": digits,
        })

    if is_difference:

        sign, teal_pixels, red_pixels = detect_sign(image)

        for row in results[-len(psms):]:
            row["detected_sign"] = sign
            row["teal_pixels"] = teal_pixels
            row["red_pixels"] = red_pixels

    else:

        for row in results[-len(psms):]:
            row["detected_sign"] = ""
            row["teal_pixels"] = ""
            row["red_pixels"] = ""

    values = list(readings.values())

    if values[0] and values[1] and values[0] == values[1]:
        agreement = "AGREE"
    elif values[0] and values[1]:
        agreement = "DISAGREE"
    elif values[0] or values[1]:
        agreement = "SINGLE_READING"
    else:
        agreement = "NO_READ"

    for row in results[-len(psms):]:
        row["ocr_agreement"] = agreement

    print(
        f"{screenshot_id} | {attribute} | "
        f"{crop_type} | {agreement}"
    )

# ==================================================
# EXPORT RESULTS
# ==================================================

df = pd.DataFrame(results)

df.to_csv(OUTPUT_FILE, index=False)

print("\n" + "=" * 65)
print("MULTI-SCREENSHOT OCR DIAGNOSTIC COMPLETE")
print("=" * 65)

print(f"Crop images processed: {len(crop_files)}")
print(f"OCR attempts recorded: {len(df)}")
print(f"Expected OCR attempts: 120")

print("\nAgreement summary:")

print(
    df.groupby("measurement_type")["ocr_agreement"]
    .value_counts()
    .to_string()
)

print("\nResults saved to:")
print(OUTPUT_FILE)