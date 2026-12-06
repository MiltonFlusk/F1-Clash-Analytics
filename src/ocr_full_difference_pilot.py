from pathlib import Path
import csv
import re
import cv2
import pytesseract
import numpy as np


# --------------------------------------------------
# PATHS
# --------------------------------------------------

INPUT_DIR = Path(
    "data/processed/numeric_crops_stage3/remaining_screenshots/native"
)

OUTPUT_DIR = Path(
    "data/processed/numeric_crops_stage3/full_crop_ocr_review"
)

OCR_IMAGE_DIR = OUTPUT_DIR / "ocr_images"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OCR_IMAGE_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# TESSERACT
# --------------------------------------------------

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

CONFIGURATIONS = {
    "PSM7": "--psm 7 -c tessedit_char_whitelist=0123456789",
    "PSM8": "--psm 8 -c tessedit_char_whitelist=0123456789",
    "PSM13": "--psm 13 -c tessedit_char_whitelist=0123456789",
}


# --------------------------------------------------
# IMAGE PROCESSING
# --------------------------------------------------

def detect_blank_crop(gray):

    return gray.max() - gray.min() <= 2


def locate_sign(binary):

    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            binary,
            connectivity=8
        )
    )

    candidates = []

    for i in range(1, count):

        x, y, w, h, area = stats[i]

        # The sign is expected to be shorter than the digits
        # and positioned in the lower part of the crop.
        if (
            h <= 15
            and y >= 18
            and w >= 5
            and area >= 10
        ):

            candidates.append({
                "x": int(x),
                "y": int(y),
                "width": int(w),
                "height": int(h),
                "area": int(area),
                "label": i
            })

    if not candidates:
        return None

    # Select the leftmost candidate.
    candidates.sort(key=lambda item: item["x"])

    return candidates[0]


def prepare_ocr_images(image, sign):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    _, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Remove only the identified sign component.
    if sign is not None:

        count, labels, stats, centroids = (
            cv2.connectedComponentsWithStats(
                binary,
                connectivity=8
            )
        )

        sign_label = None

        for i in range(1, count):

            x, y, w, h, area = stats[i]

            if (
                x == sign["x"]
                and y == sign["y"]
                and w == sign["width"]
                and h == sign["height"]
            ):

                sign_label = i
                break

        if sign_label is not None:

            binary[labels == sign_label] = 0

    # Upscale without smoothing character edges.
    gray_upscaled = cv2.resize(
        gray,
        None,
        fx=3,
        fy=3,
        interpolation=cv2.INTER_NEAREST
    )

    binary_upscaled = cv2.resize(
        binary,
        None,
        fx=3,
        fy=3,
        interpolation=cv2.INTER_NEAREST
    )

    return gray_upscaled, binary_upscaled


def clean_ocr_result(text):

    digits = re.findall(r"\d+", text)

    if not digits:
        return ""

    return "".join(digits)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    crop_files = sorted(
        INPUT_DIR.glob("*.png")
    )

    results = []

    print("\nFULL-NUMBER OCR DIAGNOSTIC")
    print("--------------------------")
    print(f"Input crops: {len(crop_files)}")

    blank_count = 0
    sign_count = 0
    sign_missing_count = 0

    for crop_path in crop_files:

        image = cv2.imread(str(crop_path))

        if image is None:
            continue

        screenshot_id, attribute, side, _ = (
            crop_path.stem.split("_", 3)
        )

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        if detect_blank_crop(gray):

            blank_count += 1

            results.append({
                "screenshot_id": screenshot_id,
                "attribute": attribute,
                "side": side,
                "sign": "",
                "sign_status": "BLANK_CROP",
                "ocr_psm7": "",
                "ocr_psm8": "",
                "ocr_psm13": "",
                "value_status": "USER_CONFIRMED_ZERO"
            })

            continue

        _, binary = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        sign = locate_sign(binary)

        if sign is not None:
            sign_count += 1
            sign_status = "SIGN_COMPONENT_FOUND"
        else:
            sign_missing_count += 1
            sign_status = "SIGN_NOT_FOUND"

        gray_image, binary_image = prepare_ocr_images(
            image,
            sign
        )

        # Save diagnostic images.
        image_name = crop_path.stem

        cv2.imwrite(
            str(OCR_IMAGE_DIR / f"{image_name}_gray.png"),
            gray_image
        )

        cv2.imwrite(
            str(OCR_IMAGE_DIR / f"{image_name}_binary.png"),
            binary_image
        )

        readings = {}

        for name, config in CONFIGURATIONS.items():

            raw = pytesseract.image_to_string(
                binary_image,
                config=config
            )

            readings[name] = clean_ocr_result(raw)

        non_empty = [
            value for value in readings.values()
            if value
        ]

        if len(non_empty) == 0:
            value_status = "NO_READ"

        elif len(set(non_empty)) == 1:
            value_status = "AGREEMENT"

        else:
            value_status = "DISAGREEMENT"

        results.append({
            "screenshot_id": screenshot_id,
            "attribute": attribute,
            "side": side,
            "sign": "",
            "sign_status": sign_status,
            "ocr_psm7": readings["PSM7"],
            "ocr_psm8": readings["PSM8"],
            "ocr_psm13": readings["PSM13"],
            "value_status": value_status
        })

    # Save results.
    output_file = OUTPUT_DIR / "full_crop_ocr_results.csv"

    fieldnames = [
        "screenshot_id",
        "attribute",
        "side",
        "sign",
        "sign_status",
        "ocr_psm7",
        "ocr_psm8",
        "ocr_psm13",
        "value_status"
    ]

    with open(
        output_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    # Summary.
    counts = {}

    for row in results:

        status = row["value_status"]

        counts[status] = counts.get(status, 0) + 1

    print("\nDIAGNOSTIC COMPLETE")
    print("-------------------")
    print(f"Crops processed: {len(crop_files)}")
    print(f"Blank crops: {blank_count}")
    print(f"Sign components found: {sign_count}")
    print(f"Sign components missing: {sign_missing_count}")

    print("\nOCR RESULTS")

    for status, count in sorted(counts.items()):
        print(f"{status}: {count}")

    print("\nResults saved to:")
    print(output_file)


if __name__ == "__main__":
    main()