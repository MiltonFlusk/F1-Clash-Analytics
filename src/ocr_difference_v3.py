from pathlib import Path
import re
import cv2
import pandas as pd
import pytesseract

# ==================================================
# CONFIGURATION
# ==================================================

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "numeric_crops_stage3"
    / "multi_screenshot_pilot_v3"
    / "native"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "numeric_crops_stage3"
    / "multi_screenshot_pilot_v3"
    / "ocr_experiment"
)

MASK_DIR = OUTPUT_DIR / "digit_only_images"

MASK_DIR.mkdir(parents=True, exist_ok=True)

# ==================================================
# MANUALLY VERIFIED REFERENCE VALUES
# ==================================================

REFERENCE_VALUES = {
    "130431_Overtaking_left_difference": 12,
    "130431_Qualifying_left_difference": -8,
    "130431_Tyre_Management_left_difference": 1,
    "130431_Tyre_Management_right_difference": -5,

    "130548_Defending_left_difference": -13,
    "130548_Overtaking_left_difference": -20,
    "130548_Qualifying_left_difference": -9,
    "130548_Race_Start_left_difference": 7,
    "130548_Tyre_Management_left_difference": -3,
    "130548_Tyre_Management_right_difference": -8,

    "130625_Qualifying_left_difference": -19,
    "130625_Race_Start_left_difference": -5,
    "130625_Tyre_Management_left_difference": -6,
    "130625_Tyre_Management_right_difference": -11,
}

# ==================================================
# SIGN DETECTION
# ==================================================

def detect_sign(image):

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Teal / cyan
    teal_mask = cv2.inRange(
        hsv,
        (85, 60, 60),
        (105, 255, 255)
    )

    # Red wraps around the HSV hue range.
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
        return "+", teal_mask, teal_pixels, red_pixels

    if red_pixels > teal_pixels and red_pixels > 0:
        return "-", red_mask, teal_pixels, red_pixels

    return "UNKNOWN", None, teal_pixels, red_pixels


# ==================================================
# PROCESS EACH CROP
# ==================================================

results = []

for filename, expected_value in REFERENCE_VALUES.items():

    filename += ".png"

    image_path = INPUT_DIR / filename

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Could not read {image_path}")

    sign, sign_mask, teal_pixels, red_pixels = detect_sign(image)

    if sign_mask is None:
        masked_image = image.copy()
        sign_status = "SIGN_NOT_DETECTED"

    else:
        # Remove coloured sign pixels before OCR.
        masked_image = image.copy()
        masked_image[sign_mask > 0] = (0, 0, 0)
        sign_status = "SIGN_DETECTED"

    # ==================================================
    # GRAYSCALE AND THRESHOLDING
    # ==================================================

    gray = cv2.cvtColor(
        masked_image,
        cv2.COLOR_BGR2GRAY
    )

    gray = cv2.resize(
        gray,
        None,
        fx=3,
        fy=3,
        interpolation=cv2.INTER_CUBIC
    )

    _, otsu = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # ==================================================
    # CONNECTED COMPONENT ANALYSIS
    # ==================================================

    binary = cv2.bitwise_not(otsu)

    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            binary,
            connectivity=8
        )
    )

    components = []

    for i in range(1, count):

        x, y, w, h, area = stats[i]

        if area >= 3:

            components.append({
                "x": int(x),
                "y": int(y),
                "width": int(w),
                "height": int(h),
                "area": int(area),
            })

    # ==================================================
    # DIGIT-ONLY OCR
    # ==================================================

    config = (
        "--oem 3 --psm 7 "
        "-c tessedit_char_whitelist=0123456789"
    )

    raw_ocr = pytesseract.image_to_string(
        otsu,
        config=config
    )

    digits = "".join(
        re.findall(r"\d", raw_ocr)
    )

    if digits:
        magnitude = int(digits)
    else:
        magnitude = None

    if magnitude is not None and sign != "UNKNOWN":

        extracted_value = (
            magnitude if sign == "+"
            else -magnitude
        )

    else:
        extracted_value = None

    # ==================================================
    # VALIDATION
    # ==================================================

    if extracted_value is None:
        status = "UNRESOLVED"

    elif extracted_value == expected_value:
        status = "MATCH"

    else:
        status = "MISMATCH"

    # ==================================================
    # SAVE DIAGNOSTIC IMAGE
    # ==================================================

    output_image = MASK_DIR / filename

    cv2.imwrite(
        str(output_image),
        otsu
    )

    # ==================================================
    # STORE RESULTS
    # ==================================================

    results.append({
        "crop_file": filename,
        "expected_value": expected_value,
        "detected_sign": sign,
        "sign_status": sign_status,
        "teal_pixels": teal_pixels,
        "red_pixels": red_pixels,
        "ocr_raw": raw_ocr.strip(),
        "ocr_digits": digits,
        "magnitude": magnitude,
        "extracted_value": extracted_value,
        "component_count": len(components),
        "components": str(components),
        "status": status,
    })

    print(
        f"{filename}: "
        f"Expected={expected_value}, "
        f"OCR={extracted_value}, "
        f"Status={status}"
    )

# ==================================================
# SAVE RESULTS
# ==================================================

df = pd.DataFrame(results)

output_csv = OUTPUT_DIR / "difference_v3_ocr_results.csv"

df.to_csv(output_csv, index=False)

# ==================================================
# SUMMARY
# ==================================================

print("\n" + "=" * 60)
print("V3 DIGIT-ONLY OCR EXPERIMENT COMPLETE")
print("=" * 60)

print(f"Total crops: {len(df)}")
print(f"Matches: {(df['status'] == 'MATCH').sum()}")
print(f"Mismatches: {(df['status'] == 'MISMATCH').sum()}")
print(f"Unresolved: {(df['status'] == 'UNRESOLVED').sum()}")

print("\nResults saved:")
print(output_csv)

print("\nDigit-only images saved:")
print(MASK_DIR)