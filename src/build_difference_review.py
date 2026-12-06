from pathlib import Path
from collections import defaultdict
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

# ==================================================
# PROJECT PATHS
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

PILOT_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "numeric_crops_stage3"
    / "multi_screenshot_pilot_v2"
)

IMAGE_DIR = PILOT_DIR / "upscaled_3x"

DIAGNOSTIC_FILE = PILOT_DIR / "multi_pilot_ocr_diagnostic.csv"

OUTPUT_IMAGE = PILOT_DIR / "difference_review_contact_sheet.png"

OUTPUT_CSV = PILOT_DIR / "difference_manual_review.csv"

# ==================================================
# LOAD DIAGNOSTIC RESULTS
# ==================================================

df = pd.read_csv(DIAGNOSTIC_FILE)

differences = df[
    df["measurement_type"] == "DIFFERENCE"
].copy()

# Keep only uncertain crops.
uncertain = differences[
    differences["ocr_agreement"] != "AGREE"
].copy()

# ==================================================
# GROUP OCR RESULTS BY CROP
# ==================================================

grouped = defaultdict(dict)

for _, row in uncertain.iterrows():

    crop_file = row["crop_file"]

    grouped[crop_file]["screenshot"] = row["screenshot"]
    grouped[crop_file]["attribute"] = row["attribute"]
    grouped[crop_file]["crop_type"] = row["crop_type"]
    grouped[crop_file]["detected_sign"] = row["detected_sign"]
    grouped[crop_file]["agreement"] = row["ocr_agreement"]

    grouped[crop_file][f"PSM_{row['psm']}"] = row["ocr_digits"]

# ==================================================
# BUILD REVIEW DATAFRAME
# ==================================================

review_records = []

for crop_file, item in grouped.items():

    review_records.append({
        "screenshot": item["screenshot"],
        "attribute": item["attribute"],
        "crop_type": item["crop_type"],
        "crop_file": crop_file,
        "psm_7": item.get("PSM_7", ""),
        "psm_13": item.get("PSM_13", ""),
        "detected_sign": item["detected_sign"],
        "ocr_agreement": item["agreement"],
        "manual_verified_value": "",
        "verification_status": "PENDING",
    })

review_df = pd.DataFrame(review_records)

review_df = review_df.sort_values(
    ["screenshot", "attribute", "crop_type"]
).reset_index(drop=True)

review_df.to_csv(OUTPUT_CSV, index=False)

# ==================================================
# BUILD CONTACT SHEET
# ==================================================

columns = 2
card_width = 520
card_height = 250
rows = (len(review_df) + columns - 1) // columns

sheet = Image.new(
    "RGB",
    (columns * card_width, rows * card_height),
    "white"
)

draw = ImageDraw.Draw(sheet)

try:
    title_font = ImageFont.truetype("arial.ttf", 17)
    detail_font = ImageFont.truetype("arial.ttf", 14)
except OSError:
    title_font = ImageFont.load_default()
    detail_font = ImageFont.load_default()

for index, row in review_df.iterrows():

    column = index % columns
    row_number = index // columns

    x = column * card_width
    y = row_number * card_height

    # Card border
    draw.rectangle(
        (x + 5, y + 5, x + card_width - 5, y + card_height - 5),
        outline="black",
        width=2
    )

    # Heading
    heading = f"{row['attribute']} | {row['crop_type']}"

    draw.text(
        (x + 15, y + 12),
        heading,
        fill="black",
        font=title_font
    )

    # Screenshot
    screenshot_short = str(row["screenshot"]).replace(
        "Screenshot_20261121_", ""
    )

    draw.text(
        (x + 15, y + 38),
        f"Screenshot: {screenshot_short}",
        fill="black",
        font=detail_font
    )

    # OCR details
    details = (
        f"PSM 7: {row['psm_7']}    "
        f"PSM 13: {row['psm_13']}"
    )

    draw.text(
        (x + 15, y + 62),
        details,
        fill="black",
        font=detail_font
    )

    draw.text(
        (x + 15, y + 85),
        f"Detected sign: {row['detected_sign']}",
        fill="black",
        font=detail_font
    )

    draw.text(
        (x + 15, y + 108),
        f"Status: {row['ocr_agreement']}",
        fill="black",
        font=detail_font
    )

    # Crop image
    image_path = IMAGE_DIR / row["crop_file"]

    if image_path.exists():

        crop = Image.open(image_path).convert("RGB")

        crop.thumbnail((460, 115))

        image_x = x + (card_width - crop.width) // 2
        image_y = y + 130

        sheet.paste(crop, (image_x, image_y))

    else:

        draw.text(
            (x + 15, y + 150),
            "IMAGE NOT FOUND",
            fill="red",
            font=title_font
        )

# ==================================================
# SAVE CONTACT SHEET
# ==================================================

sheet.save(OUTPUT_IMAGE)

# ==================================================
# SUMMARY
# ==================================================

print("\n" + "=" * 60)
print("DIFFERENCE REVIEW SHEET COMPLETE")
print("=" * 60)

print(f"Difference crops: {len(differences)}")
print(f"Uncertain crops: {len(review_df)}")

print("\nUncertainty breakdown:")

print(
    review_df["ocr_agreement"]
    .value_counts()
    .to_string()
)

print("\nFiles created:")

print(OUTPUT_IMAGE)
print(OUTPUT_CSV)