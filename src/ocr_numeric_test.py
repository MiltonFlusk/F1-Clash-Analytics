
from pathlib import Path
import cv2
import pytesseract
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]

CROP_DIR = PROJECT_DIR / "data" / "processed" / "numeric_crop_test"

OUTPUT_FILE = CROP_DIR / "numeric_ocr_comparison.csv"

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

results = []

for image_path in sorted(CROP_DIR.glob("*.png")):

    image = cv2.imread(str(image_path))

    if image is None:
        continue

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Enlarge the image further.
    enlarged = cv2.resize(
        gray,
        None,
        fx=2,
        fy=2,
        interpolation=cv2.INTER_CUBIC
    )

    # Method 1: Otsu thresholding.
    _, otsu = cv2.threshold(
        enlarged,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Method 2: Adaptive thresholding.
    adaptive = cv2.adaptiveThreshold(
        enlarged,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        5
    )

    # Method 3: Inverted Otsu thresholding.
    inverted = cv2.bitwise_not(otsu)

    methods = {
        "otsu": otsu,
        "adaptive": adaptive,
        "inverted": inverted
    }

    for method_name, processed_image in methods.items():

        for psm in [7, 8]:

            config = (
                f"--oem 3 --psm {psm} "
                "-c tessedit_char_whitelist=0123456789"
            )

            text = pytesseract.image_to_string(
                processed_image,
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
                "psm": psm,
                "ocr_text": text,
                "digits": digits
            })

            print(
                f"{image_path.name} | "
                f"{method_name} | PSM {psm}: "
                f"{digits or 'No digits'}"
            )

df = pd.DataFrame(results)

df.to_csv(OUTPUT_FILE, index=False)

print("\nComparison complete.")
print(f"Results saved to: {OUTPUT_FILE}")
