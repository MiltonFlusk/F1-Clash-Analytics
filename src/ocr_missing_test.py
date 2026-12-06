
from pathlib import Path
import cv2
import pytesseract
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]

CROP_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "numeric_crop_test"
)

OUTPUT_FILE = CROP_DIR / "missing_ocr_diagnostics.csv"

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

MISSING_FILES = [
    "qualifying_left_difference.png",
    "race_start_right_difference.png",
    "tyre_management_right_difference.png",
]

results = []

for filename in MISSING_FILES:

    image_path = CROP_DIR / filename
    image = cv2.imread(str(image_path))

    if image is None:
        print(f"Could not read: {filename}")
        continue

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    enlarged = cv2.resize(
        gray,
        None,
        fx=3,
        fy=3,
        interpolation=cv2.INTER_CUBIC
    )

    _, otsu = cv2.threshold(
        enlarged,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    adaptive = cv2.adaptiveThreshold(
        enlarged,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        5
    )

    inverted = cv2.bitwise_not(otsu)

    methods = {
        "grayscale": enlarged,
        "otsu": otsu,
        "adaptive": adaptive,
        "inverted": inverted,
    }

    for method_name, processed in methods.items():

        for psm in [7, 8, 13]:

            config = (
                f"--oem 3 --psm {psm} "
                "-c tessedit_char_whitelist=0123456789"
            )

            text = pytesseract.image_to_string(
                processed,
                config=config
            ).strip()

            digits = "".join(
                character
                for character in text
                if character.isdigit()
            )

            results.append({
                "crop": filename,
                "method": method_name,
                "psm": psm,
                "ocr_text": text,
                "digits": digits
            })

            print(
                f"{filename} | {method_name} | "
                f"PSM {psm}: {digits or 'No digits'}"
            )

df = pd.DataFrame(results)
df.to_csv(OUTPUT_FILE, index=False)

print("\nDiagnostic test complete.")
print(f"Results saved to: {OUTPUT_FILE}")
