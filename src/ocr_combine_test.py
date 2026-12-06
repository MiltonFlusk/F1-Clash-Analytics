
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import pytesseract

PROJECT_DIR = Path(__file__).resolve().parents[1]

CROP_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "numeric_crop_test"
)

OUTPUT_FILE = CROP_DIR / "combined_extraction_test.csv"

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


def read_digits(image, psm):
    """Read numerical digits using Tesseract."""

    config = (
        f"--oem 3 --psm {psm} "
        "-c tessedit_char_whitelist=0123456789"
    )

    text = pytesseract.image_to_string(
        image,
        config=config
    ).strip()

    digits = "".join(
        character
        for character in text
        if character.isdigit()
    )

    return text, digits


def detect_sign(image):
    """Determine the sign from the difference text colour."""

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    coloured = (
        (saturation > 60)
        & (value > 60)
    )

    positive = (
        coloured
        & (hue >= 85)
        & (hue <= 105)
    )

    negative = (
        coloured
        & (
            (hue <= 10)
            | (hue >= 170)
        )
    )

    positive_count = int(np.count_nonzero(positive))
    negative_count = int(np.count_nonzero(negative))

    if positive_count > negative_count:
        return "+"

    if negative_count > positive_count:
        return "-"

    return None


results = []

crop_files = sorted(CROP_DIR.glob("*.png"))

for image_path in crop_files:

    image = cv2.imread(str(image_path))

    if image is None:
        continue

    filename = image_path.stem

    # Identify the attribute and measurement type.
    field = None

    for suffix in [
        "_left_rating",
        "_left_difference",
        "_right_rating",
        "_right_difference"
    ]:
        if filename.endswith(suffix):
            field = suffix[1:]
            attribute = filename[:-len(suffix)]
            break

    if field is None:
        continue

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    enlarged = cv2.resize(
        gray,
        None,
        fx=2,
        fy=2,
        interpolation=cv2.INTER_CUBIC
    )

    _, processed = cv2.threshold(
        enlarged,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Select OCR configuration by measurement type.
    if "rating" in field:
        primary_psm = 8
    else:
        primary_psm = 7

    raw_text, digits = read_digits(
        processed,
        primary_psm
    )

    method_used = f"PSM {primary_psm}"

    # Retry with PSM 8 if the primary attempt finds no digits.
    if not digits:
        fallback_text, fallback_digits = read_digits(
            processed,
            8
        )

        if fallback_digits:
            raw_text = fallback_text
            digits = fallback_digits
            method_used = "PSM 8 fallback"

    sign = None
    signed_value = None

    if "difference" in field:
        sign = detect_sign(image)

        if digits and sign:
            signed_value = int(f"{sign}{digits}")

    else:
        if digits:
            signed_value = int(digits)

    if not digits:
        status = "OCR missing"

    elif "difference" in field and not sign:
        status = "Sign uncertain"

    elif len(digits) > 2:
        status = "Review: unusual digit count"

    else:
        status = "Extracted"

    results.append({
        "attribute": attribute,
        "field": field,
        "crop": image_path.name,
        "ocr_text": raw_text,
        "digits": digits,
        "sign": sign if sign else "",
        "value": signed_value,
        "method": method_used,
        "status": status
    })


df = pd.DataFrame(results)

df.to_csv(OUTPUT_FILE, index=False)

print("\nCOMBINED EXTRACTION RESULTS")
print("=" * 65)

for _, row in df.iterrows():

    print(
        f"{row['attribute']:20} | "
        f"{row['field']:18} | "
        f"{str(row['value']):6} | "
        f"{row['status']}"
    )

print("\nSUMMARY")
print("=" * 65)

print(f"Total crops processed: {len(df)}")
print(f"Successfully extracted: {(df['status'] == 'Extracted').sum()}")
print(f"Missing OCR: {(df['status'] == 'OCR missing').sum()}")
print(f"Uncertain signs: {(df['status'] == 'Sign uncertain').sum()}")

print("\nResults saved to:")
print(OUTPUT_FILE)
