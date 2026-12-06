from pathlib import Path
import cv2
import pytesseract
import pandas as pd
import re


# ==================================================
# PROJECT SETTINGS
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

NATIVE_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "numeric_crops_stage3"
    / "native"
)

UPSCALED_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "numeric_crops_stage3"
    / "upscaled_3x"
)

OUTPUT_CSV = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "numeric_crops_stage3"
    / "numeric_extraction_pilot.csv"
)

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


# ==================================================
# VERIFIED REFERENCE DATA
# ==================================================

REFERENCE = {
    "Overtaking": {
        "left_rating": 24,
        "left_difference": 12,
        "right_rating": 30,
        "right_difference": 6,
    },

    "Defending": {
        "left_rating": 29,
        "left_difference": 10,
        "right_rating": 32,
        "right_difference": 7,
    },

    "Qualifying": {
        "left_rating": 38,
        "left_difference": -8,
        "right_rating": 36,
        "right_difference": -6,
    },

    "Race_Start": {
        "left_rating": 19,
        "left_difference": 10,
        "right_rating": 34,
        "right_difference": -5,
    },

    "Tyre_Management": {
        "left_rating": 33,
        "left_difference": 1,
        "right_rating": 39,
        "right_difference": -5,
    },
}


# ==================================================
# MANUAL VERIFICATIONS
# ==================================================

MANUAL_VERIFICATIONS = {
    ("Qualifying", "left_difference"): -8,
    ("Tyre_Management", "left_difference"): 1,
    ("Tyre_Management", "right_difference"): -5,
}


# ==================================================
# OCR SELECTION FUNCTION
# ==================================================

def select_ocr_reading(primary, secondary):

    if primary is not None and secondary is not None:

        if primary == secondary:
            return primary, "OCR_AGREEMENT"

        return None, "OCR_DISAGREEMENT"

    if primary is not None:
        return None, "SINGLE_OCR_READING"

    if secondary is not None:
        return None, "SINGLE_OCR_READING"

    return None, "NO_READ"


# ==================================================
# OCR FUNCTIONS
# ==================================================

def read_digits(image, psm):

    # Convert image to grayscale
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # Apply Otsu thresholding
    _, processed = cv2.threshold(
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
        processed,
        config=config
    )

    digits = re.sub(r"[^0-9]", "", raw_text)

    if not digits:
        return None

    try:
        return int(digits)

    except ValueError:
        return None


def detect_sign(image):

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    # Teal / positive
    teal_mask = cv2.inRange(
        hsv,
        (85, 60, 60),
        (105, 255, 255)
    )

    # Red / negative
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

    red_mask = cv2.bitwise_or(
        red_low,
        red_high
    )

    teal_pixels = cv2.countNonZero(teal_mask)
    red_pixels = cv2.countNonZero(red_mask)

    if teal_pixels == 0 and red_pixels == 0:
        return "UNKNOWN", teal_pixels, red_pixels

    if teal_pixels > red_pixels:
        return "POSITIVE", teal_pixels, red_pixels

    if red_pixels > teal_pixels:
        return "NEGATIVE", teal_pixels, red_pixels

    return "AMBIGUOUS", teal_pixels, red_pixels


# ==================================================
# MAIN EXTRACTION
# ==================================================

print("\nNUMERIC EXTRACTION PILOT")
print("=" * 65)

results = []

for attribute, values in REFERENCE.items():

    for region in [
        "left_rating",
        "left_difference",
        "right_rating",
        "right_difference",
    ]:

        filename = f"{attribute}_{region}.png"

        native_path = NATIVE_DIR / filename
        upscaled_path = UPSCALED_DIR / filename

        if not native_path.exists():
            raise FileNotFoundError(native_path)

        if not upscaled_path.exists():
            raise FileNotFoundError(upscaled_path)

        native_image = cv2.imread(str(native_path))
        upscaled_image = cv2.imread(str(upscaled_path))

        if native_image is None or upscaled_image is None:
            raise ValueError(f"Could not read {filename}")

        # ------------------------------------------
        # DRIVER RATINGS
        # ------------------------------------------

        if region.endswith("_rating"):

            primary = read_digits(
                upscaled_image,
                8
            )

            secondary = read_digits(
                upscaled_image,
                13
            )

            selected, status = select_ocr_reading(
                primary,
                secondary
            )

            expected = values[region]
            expected_signed = expected

            sign = "NOT_APPLICABLE"

            if selected is not None:

                if selected == expected:
                    status = "PASS"

                else:
                    status = "MISMATCH"

        # ------------------------------------------
        # DIFFERENCES
        # ------------------------------------------

        else:

            primary = read_digits(
                upscaled_image,
                7
            )

            secondary = read_digits(
                upscaled_image,
                13
            )

            sign, teal_pixels, red_pixels = detect_sign(
                native_image
            )

            expected_signed = values[region]
            expected = abs(expected_signed)

            selected, ocr_status = select_ocr_reading(
                primary,
                secondary
            )

            if ocr_status != "OCR_AGREEMENT":

                status = ocr_status

            elif sign == "UNKNOWN" or sign == "AMBIGUOUS":

                status = "SIGN_UNCERTAIN"

            else:

                if sign == "POSITIVE":
                    signed_value = selected

                else:
                    signed_value = -selected

                if signed_value == expected_signed:
                    status = "PASS"

                else:
                    status = "MISMATCH"

        # ------------------------------------------
        # FINAL SIGNED VALUE
        # ------------------------------------------

        # Preserve the original OCR-derived value
        if region.endswith("_rating"):

            raw_extracted = selected

        elif selected is not None and sign in [
            "POSITIVE",
            "NEGATIVE"
        ]:

            raw_extracted = (
                selected if sign == "POSITIVE"
                else -selected
            )

        else:

            raw_extracted = None

        # Check for a manually verified value
        manual_value = MANUAL_VERIFICATIONS.get(
            (attribute, region)
        )

        # Determine the final accepted value
        if manual_value is not None:

            extracted_signed = manual_value
            status = "MANUAL_VERIFIED"

        else:

            extracted_signed = raw_extracted

        # ------------------------------------------
        # STORE RESULTS
        # ------------------------------------------

        results.append({
            "attribute": attribute,
            "region": region,
            "primary_psm7_or_8": primary,
            "secondary_psm13": secondary,
            "selected_magnitude_or_rating": selected,
            "detected_sign": sign,
            "raw_extracted_value": raw_extracted,
            "manual_verified_value": manual_value,
            "extracted_value": extracted_signed,
            "expected_value": expected_signed,
            "status": status,
        })

        print(
            f"{attribute:<18} "
            f"{region:<18} "
            f"Extracted: {str(extracted_signed):<6} "
            f"Expected: {expected_signed:<5} "
            f"{status}"
        )


# ==================================================
# EXPORT
# ==================================================

df = pd.DataFrame(results)

df.to_csv(
    OUTPUT_CSV,
    index=False
)

passed = (
    df["status"] == "PASS"
).sum()

manual = (
    df["status"] == "MANUAL_VERIFIED"
).sum()

failed = (
    df["status"] == "MISMATCH"
).sum()

unread = len(df) - passed - manual

print("\n" + "=" * 65)
print("EXTRACTION PILOT COMPLETE")
print("=" * 65)

print(f"Total values: {len(df)}")
print(f"Automatically accepted: {passed}")
print(f"Manually verified: {manual}")
print(f"Failed or uncertain: {unread}")
print(f"Direct mismatches: {failed}")

print(f"\nResults saved to:\n{OUTPUT_CSV}")