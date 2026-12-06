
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

OUTPUT_FILE = CROP_DIR / "psm13_comparison.csv"

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

results = []

for image_path in sorted(CROP_DIR.glob("*_difference.png")):

    image = cv2.imread(str(image_path))

    if image is None:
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

    inverted = cv2.bitwise_not(otsu)

    methods = {
        "grayscale": enlarged,
        "otsu": otsu,
        "inverted": inverted
    }

    for method_name, processed in methods.items():

        config = (
            "--oem 3 --psm 13 "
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
            "crop": image_path.name,
            "method": method_name,
            "digits": digits
        })

        print(
            f"{image_path.name} | "
            f"{method_name}: {digits or 'No digits'}"
        )

df = pd.DataFrame(results)
df.to_csv(OUTPUT_FILE, index=False)

print("\nPSM 13 test complete.")
print(f"Results saved to: {OUTPUT_FILE}")
