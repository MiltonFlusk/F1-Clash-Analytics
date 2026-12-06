from pathlib import Path
import cv2
from PIL import Image, ImageDraw, ImageFont

# ==================================================
# PROJECT PATHS
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

SCREENSHOT_DIR = PROJECT_DIR / "data" / "raw" / "screenshots"

OUTPUT_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "numeric_crops_stage3"
    / "multi_screenshot_pilot_v2"
)

NATIVE_DIR = OUTPUT_DIR / "native"
UPSCALED_DIR = OUTPUT_DIR / "upscaled_3x"

# ==================================================
# SCREENSHOTS
# ==================================================

SCREENSHOTS = [
    "Screenshot_20261121_130431_F1 Clash.jpg",
    "Screenshot_20261121_130548_F1 Clash.jpg",
    "Screenshot_20261121_130625_F1 Clash.jpg",
]

# ==================================================
# CROP SETTINGS
# ==================================================

ATTRIBUTES = {
    "Overtaking": 876,
    "Defending": 965,
    "Qualifying": 1054,
    "Race Start": 1143,
    "Tyre Management": 1232,
}

# Keep the original horizontal coordinates.
# Reduce height from 50 to 45 pixels.
CROP_HEIGHT = 45

CROP_TYPES = {
    "Left Rating": (321, 80),
    "Left Difference": (415, 100),
    "Right Rating": (782, 80),
    "Right Difference": (907, 70),
}

SCALE_FACTOR = 3

# ==================================================
# CREATE FOLDERS
# ==================================================

NATIVE_DIR.mkdir(parents=True, exist_ok=True)
UPSCALED_DIR.mkdir(parents=True, exist_ok=True)

# Store crop information for the contact sheet.
all_crops = []

# ==================================================
# EXTRACT CROPS
# ==================================================

for screenshot_name in SCREENSHOTS:

    screenshot_path = SCREENSHOT_DIR / screenshot_name

    if not screenshot_path.exists():
        raise FileNotFoundError(
            f"Screenshot not found: {screenshot_name}"
        )

    image = cv2.imread(str(screenshot_path))

    if image is None:
        raise ValueError(
            f"Could not read screenshot: {screenshot_name}"
        )

    screenshot_id = screenshot_path.stem

    print(f"\nProcessing {screenshot_name}")

    for attribute, y_position in ATTRIBUTES.items():

        for crop_name, (x, width) in CROP_TYPES.items():

            crop = image[
                y_position:y_position + CROP_HEIGHT,
                x:x + width
            ]

            if crop.shape[0] != CROP_HEIGHT:
                raise ValueError(
                    f"Invalid crop: {screenshot_id} "
                    f"{attribute} {crop_name}"
                )

            filename = (
                f"{screenshot_id}__"
                f"{attribute.replace(' ', '_')}__"
                f"{crop_name.replace(' ', '_')}.png"
            )

            native_path = NATIVE_DIR / filename
            upscaled_path = UPSCALED_DIR / filename

            cv2.imwrite(str(native_path), crop)

            upscaled = cv2.resize(
                crop,
                None,
                fx=SCALE_FACTOR,
                fy=SCALE_FACTOR,
                interpolation=cv2.INTER_CUBIC
            )

            cv2.imwrite(str(upscaled_path), upscaled)

            all_crops.append({
                "screenshot": screenshot_id,
                "attribute": attribute,
                "crop_name": crop_name,
                "path": native_path,
            })

            print(f"  Saved {attribute} - {crop_name}")

# ==================================================
# CONTACT SHEET
# ==================================================

THUMB_WIDTH = 240
THUMB_HEIGHT = 120
LABEL_HEIGHT = 30
HEADER_HEIGHT = 55

COLUMNS = 4
ROWS_PER_SCREENSHOT = 5

SECTION_HEIGHT = (
    HEADER_HEIGHT
    + ROWS_PER_SCREENSHOT * (THUMB_HEIGHT + LABEL_HEIGHT)
)

SHEET_WIDTH = COLUMNS * THUMB_WIDTH
SHEET_HEIGHT = len(SCREENSHOTS) * SECTION_HEIGHT

sheet = Image.new(
    "RGB",
    (SHEET_WIDTH, SHEET_HEIGHT),
    "white"
)

draw = ImageDraw.Draw(sheet)

try:
    title_font = ImageFont.truetype("arial.ttf", 22)
    label_font = ImageFont.truetype("arial.ttf", 14)
except OSError:
    title_font = ImageFont.load_default()
    label_font = ImageFont.load_default()

for screenshot_index, screenshot_name in enumerate(SCREENSHOTS):

    screenshot_id = Path(screenshot_name).stem

    section_y = screenshot_index * SECTION_HEIGHT

    draw.text(
        (12, section_y + 12),
        f"SCREENSHOT {screenshot_index + 1}: {screenshot_id}",
        fill="black",
        font=title_font
    )

    screenshot_crops = [
        item for item in all_crops
        if item["screenshot"] == screenshot_id
    ]

    for index, item in enumerate(screenshot_crops):

        row = index // COLUMNS
        column = index % COLUMNS

        x = column * THUMB_WIDTH
        y = section_y + HEADER_HEIGHT + row * (
            THUMB_HEIGHT + LABEL_HEIGHT
        )

        crop_image = Image.open(item["path"]).convert("RGB")

        crop_image.thumbnail(
            (THUMB_WIDTH - 20, THUMB_HEIGHT - 10)
        )

        sheet.paste(
            crop_image,
            (x + 10, y + 5)
        )

        label = (
            f"{item['attribute']} | {item['crop_name']}"
        )

        draw.text(
            (x + 8, y + THUMB_HEIGHT),
            label,
            fill="black",
            font=label_font
        )

contact_sheet_path = OUTPUT_DIR / "multi_pilot_contact_sheet_v2.png"

sheet.save(contact_sheet_path)

# ==================================================
# SUMMARY
# ==================================================

expected = len(SCREENSHOTS) * 20
created = len(all_crops)

print("\n" + "=" * 60)
print("MULTI-SCREENSHOT CROP PILOT V2 COMPLETE")
print("=" * 60)

print(f"Screenshots processed: {len(SCREENSHOTS)}")
print(f"Numeric crops created: {created}")
print(f"Expected crops: {expected}")

print(f"\nNative crops: {NATIVE_DIR}")
print(f"Upscaled crops: {UPSCALED_DIR}")
print(f"Contact sheet: {contact_sheet_path}")

if created != expected:
    print("\nWARNING: Crop count does not match expected count.")
else:
    print("\nSUCCESS: All expected crops created.")