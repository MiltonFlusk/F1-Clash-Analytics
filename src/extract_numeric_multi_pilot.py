from pathlib import Path
import cv2
from PIL import Image, ImageDraw, ImageFont

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

SCREENSHOT_DIR = PROJECT_DIR / "data" / "raw" / "screenshots"

OUTPUT_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "numeric_crops_stage3"
    / "multi_screenshot_pilot"
)

NATIVE_DIR = OUTPUT_DIR / "native"
UPSCALED_DIR = OUTPUT_DIR / "upscaled_3x"

# --------------------------------------------------
# SCREENSHOTS FOR THIS PILOT
# --------------------------------------------------

SCREENSHOTS = [
    "Screenshot_20261121_130431_F1 Clash.jpg",
    "Screenshot_20261121_130548_F1 Clash.jpg",
    "Screenshot_20261121_130625_F1 Clash.jpg",
]

# --------------------------------------------------
# ATTRIBUTE POSITIONS
# --------------------------------------------------

ATTRIBUTES = {
    "Overtaking": 876,
    "Defending": 965,
    "Qualifying": 1054,
    "Race_Start": 1143,
    "Tyre_Management": 1232,
}

# Crop coordinates: x, y, width, height
CROP_TYPES = {
    "left_rating": (321, 0, 80, 50),
    "left_difference": (415, 0, 100, 50),
    "right_rating": (782, 0, 80, 50),
    "right_difference": (907, 0, 70, 50),
}

SCALE_FACTOR = 3

# --------------------------------------------------
# CREATE OUTPUT FOLDERS
# --------------------------------------------------

NATIVE_DIR.mkdir(parents=True, exist_ok=True)
UPSCALED_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# PROCESS SCREENSHOTS
# --------------------------------------------------

all_crops = []

for screenshot_name in SCREENSHOTS:

    screenshot_path = SCREENSHOT_DIR / screenshot_name

    if not screenshot_path.exists():
        print(f"ERROR: Screenshot not found: {screenshot_name}")
        continue

    image = cv2.imread(str(screenshot_path))

    if image is None:
        print(f"ERROR: Could not read: {screenshot_name}")
        continue

    screenshot_id = screenshot_path.stem

    print(f"\nProcessing: {screenshot_name}")

    for attribute, y_position in ATTRIBUTES.items():

        for crop_name, (x, _, width, height) in CROP_TYPES.items():

            y = y_position

            crop = image[
                y:y + height,
                x:x + width
            ]

            if crop.size == 0:
                print(f"ERROR: Empty crop: {attribute} {crop_name}")
                continue

            filename = (
                f"{screenshot_id}__{attribute}__{crop_name}.png"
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

            all_crops.append((filename, native_path))

            print(f"  Saved: {attribute} - {crop_name}")

# --------------------------------------------------
# CREATE CONTACT SHEET
# --------------------------------------------------

if all_crops:

    thumbnail_width = 240
    thumbnail_height = 150
    label_height = 35
    columns = 4

    rows = (len(all_crops) + columns - 1) // columns

    sheet_width = columns * thumbnail_width
    sheet_height = rows * (thumbnail_height + label_height)

    contact_sheet = Image.new(
        "RGB",
        (sheet_width, sheet_height),
        "white"
    )

    draw = ImageDraw.Draw(contact_sheet)

    try:
        font = ImageFont.truetype("arial.ttf", 14)
    except OSError:
        font = ImageFont.load_default()

    for index, (filename, image_path) in enumerate(all_crops):

        crop_image = Image.open(image_path).convert("RGB")

        crop_image.thumbnail(
            (thumbnail_width - 10, thumbnail_height - 10)
        )

        column = index % columns
        row = index // columns

        x = column * thumbnail_width
        y = row * (thumbnail_height + label_height)

        contact_sheet.paste(
            crop_image,
            (x + 5, y + 5)
        )

        draw.text(
            (x + 5, y + thumbnail_height),
            filename.replace("__", " | "),
            fill="black",
            font=font
        )

    contact_sheet_path = OUTPUT_DIR / "multi_pilot_contact_sheet.png"

    contact_sheet.save(contact_sheet_path)

    print("\nContact sheet saved:")
    print(contact_sheet_path)

# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

print("\n" + "=" * 60)
print("MULTI-SCREENSHOT CROP PILOT COMPLETE")
print("=" * 60)

print(f"Screenshots requested: {len(SCREENSHOTS)}")
print(f"Numeric crops created: {len(all_crops)}")
print(f"Expected crops: {len(SCREENSHOTS) * 20}")

print(f"\nNative crops: {NATIVE_DIR}")
print(f"Upscaled crops: {UPSCALED_DIR}")
print(f"Output folder: {OUTPUT_DIR}")