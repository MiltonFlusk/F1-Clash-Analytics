from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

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
    / "multi_screenshot_pilot_v3"
)

NATIVE_DIR = OUTPUT_DIR / "native"
UPSCALED_DIR = OUTPUT_DIR / "upscaled_3x"

NATIVE_DIR.mkdir(parents=True, exist_ok=True)
UPSCALED_DIR.mkdir(parents=True, exist_ok=True)

# ==================================================
# SCREENSHOT AND ATTRIBUTE COORDINATES
# ==================================================

SCREENSHOTS = [
    "Screenshot_20261121_130431_F1 Clash.jpg",
    "Screenshot_20261121_130548_F1 Clash.jpg",
    "Screenshot_20261121_130625_F1 Clash.jpg",
]

ATTRIBUTE_Y = {
    "Overtaking": 876,
    "Defending": 965,
    "Qualifying": 1054,
    "Race_Start": 1143,
    "Tyre_Management": 1232,
}

CROP_HEIGHT = 45

X_COORDINATES = {
    "left_difference": (415, 100),
    "right_difference": (875, 100),
}

# ==================================================
# ONLY THE 14 UNCERTAIN CROPS
# ==================================================

REVIEW_ITEMS = [
    ("130431", "Overtaking", "left_difference"),
    ("130431", "Qualifying", "left_difference"),
    ("130431", "Tyre_Management", "left_difference"),
    ("130431", "Tyre_Management", "right_difference"),

    ("130548", "Defending", "left_difference"),
    ("130548", "Overtaking", "left_difference"),
    ("130548", "Qualifying", "left_difference"),
    ("130548", "Race_Start", "left_difference"),
    ("130548", "Tyre_Management", "left_difference"),
    ("130548", "Tyre_Management", "right_difference"),

    ("130625", "Qualifying", "left_difference"),
    ("130625", "Race_Start", "left_difference"),
    ("130625", "Tyre_Management", "left_difference"),
    ("130625", "Tyre_Management", "right_difference"),
]

# ==================================================
# FONT
# ==================================================

try:
    FONT = ImageFont.truetype("arial.ttf", 18)
except OSError:
    FONT = ImageFont.load_default()

# ==================================================
# EXTRACT CROPS
# ==================================================

review_images = []

for screenshot_id, attribute, crop_type in REVIEW_ITEMS:

    screenshot_name = next(
        name for name in SCREENSHOTS
        if screenshot_id in name
    )

    screenshot_path = SCREENSHOT_DIR / screenshot_name

    if not screenshot_path.exists():
        raise FileNotFoundError(screenshot_path)

    image = Image.open(screenshot_path).convert("RGB")

    y = ATTRIBUTE_Y[attribute]

    x, width = X_COORDINATES[crop_type]

    crop = image.crop((
        x,
        y,
        x + width,
        y + CROP_HEIGHT
    ))

    filename = (
        f"{screenshot_id}_{attribute}_{crop_type}.png"
    )

    native_path = NATIVE_DIR / filename
    upscaled_path = UPSCALED_DIR / filename

    crop.save(native_path)

    enlarged = crop.resize(
        (crop.width * 3, crop.height * 3),
        Image.Resampling.LANCZOS
    )

    enlarged.save(upscaled_path)

    review_images.append((
        screenshot_id,
        attribute,
        crop_type,
        enlarged
    ))

    print(f"Created: {filename}")

# ==================================================
# CONTACT SHEET
# ==================================================

CARD_WIDTH = 550
CARD_HEIGHT = 230
COLUMNS = 2

ROWS = (len(review_images) + COLUMNS - 1) // COLUMNS

sheet = Image.new(
    "RGB",
    (COLUMNS * CARD_WIDTH, ROWS * CARD_HEIGHT),
    "white"
)

draw = ImageDraw.Draw(sheet)

for index, (screenshot_id, attribute, crop_type, crop) in enumerate(
    review_images
):

    column = index % COLUMNS
    row = index // COLUMNS

    x = column * CARD_WIDTH
    y = row * CARD_HEIGHT

    draw.rectangle(
        (x + 5, y + 5, x + CARD_WIDTH - 5, y + CARD_HEIGHT - 5),
        outline="black",
        width=2
    )

    label = (
        f"{screenshot_id} | {attribute} | {crop_type}"
    )

    draw.text(
        (x + 15, y + 15),
        label,
        fill="black",
        font=FONT
    )

    crop.thumbnail((500, 170))

    image_x = x + (CARD_WIDTH - crop.width) // 2
    image_y = y + 45

    sheet.paste(crop, (image_x, image_y))

CONTACT_SHEET = OUTPUT_DIR / "difference_review_v3.png"

sheet.save(CONTACT_SHEET)

# ==================================================
# SUMMARY
# ==================================================

print("\n" + "=" * 55)
print("V3 CROP EXTRACTION COMPLETE")
print("=" * 55)

print(f"Review crops created: {len(review_images)}")
print(f"Native crops: {NATIVE_DIR}")
print(f"Upscaled crops: {UPSCALED_DIR}")
print(f"Contact sheet: {CONTACT_SHEET}")