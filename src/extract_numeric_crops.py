from pathlib import Path
import cv2

# --------------------------------------------------
# PROJECT SETTINGS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]

SCREENSHOT_DIR = PROJECT_DIR / "data" / "raw" / "screenshots"

OUTPUT_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "numeric_crops_stage3"
)

SCREENSHOT_NAME = "Screenshot_20261121_130431_F1 Clash.jpg"

SCREENSHOT_PATH = SCREENSHOT_DIR / SCREENSHOT_NAME

NATIVE_DIR = OUTPUT_DIR / "native"
UPSCALED_DIR = OUTPUT_DIR / "upscaled_3x"

NATIVE_DIR.mkdir(parents=True, exist_ok=True)
UPSCALED_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# SCREENSHOT COORDINATES
# --------------------------------------------------

ATTRIBUTES = {
    "Overtaking": 876,
    "Defending": 965,
    "Qualifying": 1054,
    "Race_Start": 1143,
    "Tyre_Management": 1232,
}

REGIONS = {
    "left_rating": (321, 80),
    "left_difference": (415, 100),
    "right_rating": (782, 80),
    "right_difference": (907, 70),
}

CROP_HEIGHT = 50
UPSCALE_FACTOR = 3


# --------------------------------------------------
# LOAD SCREENSHOT
# --------------------------------------------------

print("\nNUMERIC CROP GENERATOR")
print("=" * 60)

if not SCREENSHOT_PATH.exists():
    raise FileNotFoundError(SCREENSHOT_PATH)

image = cv2.imread(str(SCREENSHOT_PATH))

if image is None:
    raise ValueError("Could not read screenshot.")

image_height, image_width = image.shape[:2]

print(f"Screenshot: {SCREENSHOT_NAME}")
print(f"Dimensions: {image_width} x {image_height}")


# --------------------------------------------------
# VERIFY COORDINATES
# --------------------------------------------------

if image_width != 1080 or image_height != 2340:
    raise ValueError(
        "Screenshot dimensions differ from the "
        "coordinates used by this script."
    )

crop_count = 0


# --------------------------------------------------
# GENERATE NUMERIC CROPS
# --------------------------------------------------

for attribute, y in ATTRIBUTES.items():

    for region_name, (x, width) in REGIONS.items():

        x2 = x + width
        y2 = y + CROP_HEIGHT

        if x < 0 or y < 0 or x2 > image_width or y2 > image_height:
            raise ValueError(
                f"Crop outside screenshot: {attribute}, {region_name}"
            )

        # Extract original colour crop
        crop = image[y:y2, x:x2].copy()

        if crop.size == 0:
            raise ValueError(
                f"Empty crop: {attribute}, {region_name}"
            )

        filename = f"{attribute}_{region_name}.png"

        native_path = NATIVE_DIR / filename

        upscaled_path = UPSCALED_DIR / filename

        # Save original-size colour crop
        cv2.imwrite(str(native_path), crop)

        # Enlarge 3x for OCR experiments
        upscaled = cv2.resize(
            crop,
            None,
            fx=UPSCALE_FACTOR,
            fy=UPSCALE_FACTOR,
            interpolation=cv2.INTER_CUBIC,
        )

        cv2.imwrite(str(upscaled_path), upscaled)

        crop_count += 1

        print(
            f"Created: {filename} "
            f"| Native: {width}x{CROP_HEIGHT} "
            f"| Upscaled: {width * 3}x{CROP_HEIGHT * 3}"
        )


# --------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------

print("\nCROP GENERATION COMPLETE")
print("=" * 60)

print(f"Attributes processed: {len(ATTRIBUTES)}")
print(f"Regions per attribute: {len(REGIONS)}")
print(f"Native crops created: {crop_count}")
print(f"Upscaled crops created: {crop_count}")

print("\nNative crops:")
print(NATIVE_DIR)

print("\nUpscaled crops:")
print(UPSCALED_DIR)