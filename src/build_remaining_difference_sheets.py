from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import math

# ==================================================
# PROJECT PATHS
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

SCREENSHOT_DIR = (
    PROJECT_DIR
    / "data"
    / "raw"
    / "screenshots"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "numeric_crops_stage3"
    / "remaining_screenshots"
)

NATIVE_DIR = OUTPUT_DIR / "native"
UPSCALED_DIR = OUTPUT_DIR / "upscaled_3x"
CONTACT_DIR = OUTPUT_DIR / "contact_sheets"

for folder in [NATIVE_DIR, UPSCALED_DIR, CONTACT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# ==================================================
# EXCLUDE PREVIOUS PILOT SCREENSHOTS
# ==================================================

EXCLUDED_IDS = {
    "130431",
    "130548",
    "130625",
}

# ==================================================
# CROP COORDINATES
# ==================================================

ATTRIBUTE_Y = {
    "Overtaking": 876,
    "Defending": 965,
    "Qualifying": 1054,
    "Race_Start": 1143,
    "Tyre_Management": 1232,
}

X_COORDINATES = {
    "left_difference": (415, 100),
    "right_difference": (875, 100),
}

CROP_HEIGHT = 45

# ==================================================
# CONTACT SHEET SETTINGS
# ==================================================

CARD_WIDTH = 540
CARD_HEIGHT = 170
COLUMNS = 2

SCREENSHOTS_PER_SHEET = 5

# ==================================================
# FONT
# ==================================================

try:
    TITLE_FONT = ImageFont.truetype("arial.ttf", 17)
    DETAIL_FONT = ImageFont.truetype("arial.ttf", 14)
except OSError:
    TITLE_FONT = ImageFont.load_default()
    DETAIL_FONT = ImageFont.load_default()

# ==================================================
# FIND REMAINING SCREENSHOTS
# ==================================================

screenshots = sorted(
    SCREENSHOT_DIR.glob("Screenshot_*_F1 Clash.jpg")
)

remaining_screenshots = []

for path in screenshots:

    screenshot_id = path.stem.split("_")[2]

    if screenshot_id not in EXCLUDED_IDS:
        remaining_screenshots.append(path)

print("=" * 60)
print("REMAINING SCREENSHOT EXTRACTION")
print("=" * 60)

print(f"Total screenshots found: {len(screenshots)}")
print(f"Excluded pilot screenshots: {len(EXCLUDED_IDS)}")
print(f"Remaining screenshots: {len(remaining_screenshots)}")

if len(remaining_screenshots) != 29:
    raise ValueError(
        f"Expected 29 remaining screenshots, "
        f"found {len(remaining_screenshots)}."
    )

# ==================================================
# EXTRACT ALL DIFFERENCE CROPS
# ==================================================

all_crops = []

for screenshot_path in remaining_screenshots:

    screenshot_id = screenshot_path.stem.split("_")[2]

    image = Image.open(screenshot_path).convert("RGB")

    if image.size != (1080, 2340):
        raise ValueError(
            f"Unexpected dimensions for {screenshot_path.name}: "
            f"{image.size}"
        )

    for attribute, y in ATTRIBUTE_Y.items():

        for crop_type, (x, width) in X_COORDINATES.items():

            crop = image.crop((
                x,
                y,
                x + width,
                y + CROP_HEIGHT
            ))

            filename = (
                f"{screenshot_id}_"
                f"{attribute}_"
                f"{crop_type}.png"
            )

            native_path = NATIVE_DIR / filename
            upscaled_path = UPSCALED_DIR / filename

            crop.save(native_path)

            enlarged = crop.resize(
                (crop.width * 3, crop.height * 3),
                Image.Resampling.NEAREST
            )

            enlarged.save(upscaled_path)

            all_crops.append({
                "screenshot_id": screenshot_id,
                "attribute": attribute,
                "crop_type": crop_type,
                "filename": filename,
                "image": enlarged,
            })

print(f"\nTotal crops created: {len(all_crops)}")

if len(all_crops) != 290:
    raise ValueError(
        f"Expected 290 crops, created {len(all_crops)}."
    )

# ==================================================
# BUILD CONTACT SHEETS
# ==================================================

screenshots_grouped = {}

for crop in all_crops:

    screenshot_id = crop["screenshot_id"]

    screenshots_grouped.setdefault(
        screenshot_id, []
    ).append(crop)

screenshot_ids = sorted(screenshots_grouped.keys())

number_of_sheets = math.ceil(
    len(screenshot_ids) / SCREENSHOTS_PER_SHEET
)

for sheet_number in range(number_of_sheets):

    start = sheet_number * SCREENSHOTS_PER_SHEET

    end = start + SCREENSHOTS_PER_SHEET

    sheet_screenshot_ids = screenshot_ids[start:end]

    sheet_crops = []

    for screenshot_id in sheet_screenshot_ids:
        sheet_crops.extend(
            screenshots_grouped[screenshot_id]
        )

    rows = math.ceil(len(sheet_crops) / COLUMNS)

    sheet = Image.new(
        "RGB",
        (COLUMNS * CARD_WIDTH, rows * CARD_HEIGHT),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    for index, crop_data in enumerate(sheet_crops):

        column = index % COLUMNS
        row = index // COLUMNS

        x = column * CARD_WIDTH
        y = row * CARD_HEIGHT

        draw.rectangle(
            (
                x + 5,
                y + 5,
                x + CARD_WIDTH - 5,
                y + CARD_HEIGHT - 5
            ),
            outline="black",
            width=2
        )

        label = (
            f"{crop_data['screenshot_id']} | "
            f"{crop_data['attribute']} | "
            f"{crop_data['crop_type']}"
        )

        draw.text(
            (x + 15, y + 12),
            label,
            fill="black",
            font=TITLE_FONT
        )

        crop_image = crop_data["image"].copy()

        crop_image.thumbnail((500, 115))

        image_x = x + (CARD_WIDTH - crop_image.width) // 2

        image_y = y + 42

        sheet.paste(crop_image, (image_x, image_y))

    output_path = (
        CONTACT_DIR
        / f"difference_contact_sheet_{sheet_number + 1:02d}.png"
    )

    sheet.save(output_path)

    print(f"Created: {output_path.name}")

# ==================================================
# SUMMARY
# ==================================================

print("\n" + "=" * 60)
print("CONTACT SHEET GENERATION COMPLETE")
print("=" * 60)

print(f"Screenshots processed: {len(remaining_screenshots)}")
print(f"Difference crops: {len(all_crops)}")
print(f"Contact sheets: {number_of_sheets}")

print(f"\nNative crops: {NATIVE_DIR}")
print(f"Upscaled crops: {UPSCALED_DIR}")
print(f"Contact sheets: {CONTACT_DIR}")