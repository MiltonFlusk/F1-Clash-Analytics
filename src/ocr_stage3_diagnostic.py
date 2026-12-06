from pathlib import Path
import cv2
import pytesseract
import pandas as pd
import re

# --------------------------------------------------
# PROJECT SETTINGS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]

INPUT_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "numeric_crops_stage3"
    / "upscaled_3x"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "numeric_crops_stage3"
)

OUTPUT_CSV = OUTPUT_DIR / "ocr_diagnostic_results.csv"

TESSERACT_PATH = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH


# --------------------------------------------------
# OCR CONFIGURATIONS
# --------------------------------------------------

PSM_MODES = [7, 8, 13]

CONFIGURATIONS = [
    ("Grayscale", "grayscale"),
    ("Otsu", "otsu"),
]

WHITELIST = "0123456789"


# --------------------------------------------------
# IMAGE PROCESSING
# --------------------------------------------------

def prepare_image(image, method):

    grayscale = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    if method == "grayscale":
        return grayscale

    if method == "otsu":

        _, thresholded = cv2.threshold(
            grayscale,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        return thresholded

    raise ValueError(f"Unknown processing method: {method}")


# --------------------------------------------------
# OCR
# --------------------------------------------------

def read_digits(image, psm):

    config = (
        f"--oem 3 --psm {psm} "
        f"-c tessedit_char_whitelist={WHITELIST}"
    )

    raw_text = pytesseract.image_to_string(
        image,
        config=config
    )

    cleaned_text = re.sub(
        r"[^0-9]",
        "",
        raw_text
    )

    return raw_text.strip(), cleaned_text


# --------------------------------------------------
# MAIN PROCESS
# --------------------------------------------------

print("\nSTAGE 3 - OCR DIAGNOSTIC")
print("=" * 60)

if not INPUT_DIR.exists():
    raise FileNotFoundError(INPUT_DIR)

files = sorted(INPUT_DIR.glob("*.png"))

if len(files) != 20:
    raise ValueError(
        f"Expected 20 images, found {len(files)}"
    )

results = []

for file_path in files:

    image = cv2.imread(str(file_path))

    if image is None:
        raise ValueError(
            f"Could not read image: {file_path.name}"
        )

    print(f"\nProcessing: {file_path.name}")

    for method_name, method in CONFIGURATIONS:

        processed = prepare_image(
            image,
            method
        )

        for psm in PSM_MODES:

            raw_text, extracted_digits = read_digits(
                processed,
                psm
            )

            results.append({
                "crop_name": file_path.stem,
                "processing_method": method_name,
                "psm_mode": psm,
                "raw_ocr_text": raw_text,
                "extracted_digits": extracted_digits,
            })

            print(
                f"  {method_name:<10} "
                f"PSM {psm:<2} "
                f"Result: {extracted_digits or 'NO READ'}"
            )


# --------------------------------------------------
# EXPORT RESULTS
# --------------------------------------------------

df = pd.DataFrame(results)

df.to_csv(
    OUTPUT_CSV,
    index=False
)

print("\n" + "=" * 60)
print("OCR DIAGNOSTIC COMPLETE")
print("=" * 60)

print(f"Images processed: {len(files)}")
print(f"Configurations per image: 6")
print(f"Total OCR attempts: {len(results)}")
print(f"Results saved to: {OUTPUT_CSV}")