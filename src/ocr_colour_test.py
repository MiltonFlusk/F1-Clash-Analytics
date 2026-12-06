
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]

CROP_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "numeric_crop_test"
)

OUTPUT_FILE = CROP_DIR / "colour_detection_test.csv"

results = []

for image_path in sorted(CROP_DIR.glob("*_difference.png")):

    image = cv2.imread(str(image_path))

    if image is None:
        continue

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    # Only consider vivid, sufficiently bright pixels.
    coloured = (
        (saturation > 60)
        & (value > 60)
    )

    # Cyan/teal hue range.
    positive = (
        coloured
        & (hue >= 85)
        & (hue <= 105)
    )

    # Red hue range, including HSV wraparound.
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
        sign = "Positive"
    elif negative_count > positive_count:
        sign = "Negative"
    else:
        sign = "Uncertain"

    results.append({
        "crop": image_path.name,
        "positive_pixels": positive_count,
        "negative_pixels": negative_count,
        "detected_sign": sign
    })

    print(
        f"{image_path.name}: {sign} "
        f"(positive={positive_count}, "
        f"negative={negative_count})"
    )

df = pd.DataFrame(results)
df.to_csv(OUTPUT_FILE, index=False)

print("\nColour detection complete.")
print(f"Results saved to: {OUTPUT_FILE}")
