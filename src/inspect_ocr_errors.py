from pathlib import Path
import cv2
import pytesseract

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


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
    / "error_inspection"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = [
    "Qualifying_left_difference.png",
    "Qualifying_right_rating.png",
]

for filename in FILES:

    path = INPUT_DIR / filename
    image = cv2.imread(str(path))

    if image is None:
        raise FileNotFoundError(path)

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    _, otsu = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    cv2.imwrite(
        str(OUTPUT_DIR / filename),
        image
    )

    cv2.imwrite(
        str(OUTPUT_DIR / f"{path.stem}_gray.png"),
        gray
    )

    cv2.imwrite(
        str(OUTPUT_DIR / f"{path.stem}_otsu.png"),
        otsu
    )

    print(f"\n{filename}")

    for method, processed in [
        ("Grayscale", gray),
        ("Otsu", otsu),
    ]:

        for psm in [7, 8, 13]:

            config = (
                f"--oem 3 --psm {psm} "
                "-c tessedit_char_whitelist=0123456789"
            )

            result = pytesseract.image_to_string(
                processed,
                config=config
            )

            print(
                f"{method} PSM {psm}: "
                f"{repr(result.strip())}"
            )

print("\nERROR INSPECTION COMPLETE")
print(f"Images saved to: {OUTPUT_DIR}")