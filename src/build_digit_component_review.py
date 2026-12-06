from pathlib import Path
import csv
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# --------------------------------------------------
# PATHS
# --------------------------------------------------

INPUT_DIR = Path(
    "data/processed/numeric_crops_stage3/remaining_screenshots/native"
)

OUTPUT_DIR = Path(
    "data/processed/numeric_crops_stage3/digit_templates"
)

COMPONENT_DIR = OUTPUT_DIR / "components"
CONTACT_DIR = OUTPUT_DIR / "contact_sheets"

COMPONENT_DIR.mkdir(parents=True, exist_ok=True)
CONTACT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

COMPONENT_SIZE = 100
COMPONENT_SCALE = 3

CONTACT_COLUMNS = 8
CONTACT_ROWS_PER_SHEET = 10

CELL_WIDTH = 170
CELL_HEIGHT = 450


# --------------------------------------------------
# IMAGE PROCESSING
# --------------------------------------------------

def prepare_component(component):

    h, w = component.shape

    scale = min(
        70 / w,
        70 / h
    )

    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    resized = cv2.resize(
        component,
        (new_w, new_h),
        interpolation=cv2.INTER_NEAREST
    )

    canvas = np.zeros(
        (COMPONENT_SIZE, COMPONENT_SIZE),
        dtype=np.uint8
    )

    x_offset = (COMPONENT_SIZE - new_w) // 2
    y_offset = (COMPONENT_SIZE - new_h) // 2

    canvas[
        y_offset:y_offset + new_h,
        x_offset:x_offset + new_w
    ] = resized

    return Image.fromarray(canvas)


def extract_components(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # Uniform crops represent confirmed zero differences.
    if gray.max() - gray.min() <= 2:

        return [], "USER_CONFIRMED_ZERO"

    # Normal Otsu: bright characters become white.
    _, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            binary,
            connectivity=8
        )
    )

    components = []

    for i in range(1, count):

        x, y, w, h, area = stats[i]

        # Ignore tiny noise.
        if area < 5:
            continue

        # Ignore full-frame background components.
        if w >= 95 and h >= 40:
            continue

        components.append({
            "x": int(x),
            "y": int(y),
            "width": int(w),
            "height": int(h),
            "area": int(area),
            "image": binary[y:y + h, x:x + w]
        })

    components.sort(
        key=lambda item: item["x"]
    )

    return components, "COMPONENTS_FOUND"


# --------------------------------------------------
# CONTACT SHEETS
# --------------------------------------------------

def create_contact_sheets(records):

    try:
        font = ImageFont.truetype(
            "arial.ttf",
            12
        )
    except OSError:
        font = ImageFont.load_default()

    per_sheet = (
        CONTACT_COLUMNS * CONTACT_ROWS_PER_SHEET
    )

    for sheet_number, start in enumerate(
        range(0, len(records), per_sheet),
        start=1
    ):

        batch = records[start:start + per_sheet]

        rows = (
            len(batch) + CONTACT_COLUMNS - 1
        ) // CONTACT_COLUMNS

        sheet = Image.new(
            "RGB",
            (
                CONTACT_COLUMNS * CELL_WIDTH,
                rows * CELL_HEIGHT
            ),
            "white"
        )

        draw = ImageDraw.Draw(sheet)

        for position, record in enumerate(batch):

            col = position % CONTACT_COLUMNS
            row = position // CONTACT_COLUMNS

            x = col * CELL_WIDTH
            y = row * CELL_HEIGHT

            component_image = Image.open(
                record["component_path"]
            ).convert("RGB")

            component_image = component_image.resize(
                (
                    COMPONENT_SIZE * COMPONENT_SCALE,
                    COMPONENT_SIZE * COMPONENT_SCALE
                ),
                Image.Resampling.NEAREST
            )

            sheet.paste(
                component_image,
                (x + 10, y + 10)
            )

            label = (
                f'ID: {record["component_id"]}\n'
                f'Screenshot: {record["screenshot_id"]}\n'
                f'{record["attribute"]}\n'
                f'Side: {record["side"]}\n'
                f'Position: {record["digit_position"]}\n'
                f'Crop X: {record["x"]}\n'
                f'Size: {record["width"]}x{record["height"]}'
            )

            draw.multiline_text(
                (x + 10, y + 325),
                label,
                fill="black",
                font=font,
                spacing=5
            )

        output_path = CONTACT_DIR / (
            f"digit_contact_sheet_{sheet_number:02d}.png"
        )

        sheet.save(output_path)

        print(f"Created: {output_path.name}")


# --------------------------------------------------
# MAIN PROCESS
# --------------------------------------------------

def main():

    crop_files = sorted(
        INPUT_DIR.glob("*.png")
    )

    print("\nDIGIT COMPONENT EXTRACTION")
    print("-------------------------")
    print(f"Input crops found: {len(crop_files)}")

    records = []
    zero_records = []
    review_records = []

    component_counter = 0

    for crop_path in crop_files:

        image = cv2.imread(
            str(crop_path)
        )

        if image is None:
            print(f"WARNING: Cannot read {crop_path.name}")
            continue

        screenshot_id, attribute, side, _ = (
            crop_path.stem.split("_", 3)
        )

        components, status = extract_components(image)

        if status == "USER_CONFIRMED_ZERO":

            zero_records.append({
                "screenshot_id": screenshot_id,
                "attribute": attribute,
                "side": side,
                "value": 0,
                "status": status
            })

            continue

        if len(components) < 2:

            review_records.append({
                "screenshot_id": screenshot_id,
                "attribute": attribute,
                "side": side,
                "component_count": len(components),
                "status": "REVIEW_REQUIRED"
            })

            continue

        # First component is the sign.
        # Remaining components are the digits.
        sign_component = components[0]
        digit_components = components[1:]

        for digit_position, component in enumerate(
            digit_components,
            start=1
        ):

            component_counter += 1

            component_id = (
                f"D{component_counter:04d}"
            )

            prepared = prepare_component(
                component["image"]
            )

            component_path = COMPONENT_DIR / (
                f"{component_id}.png"
            )

            prepared.save(component_path)

            records.append({
                "component_id": component_id,
                "screenshot_id": screenshot_id,
                "attribute": attribute,
                "side": side,
                "digit_position": digit_position,
                "x": component["x"],
                "y": component["y"],
                "width": component["width"],
                "height": component["height"],
                "area": component["area"],
                "component_path": str(component_path)
            })

    # Save component index.
    if records:

        index_path = (
            OUTPUT_DIR / "component_index.csv"
        )

        fieldnames = [
            key for key in records[0]
            if key != "component_path"
        ]

        with open(
            index_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames
            )

            writer.writeheader()

            for record in records:

                row = record.copy()
                row.pop("component_path")

                writer.writerow(row)

    # Save zero crops.
    with open(
        OUTPUT_DIR / "confirmed_zero_crops.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "screenshot_id",
                "attribute",
                "side",
                "value",
                "status"
            ]
        )

        writer.writeheader()
        writer.writerows(zero_records)

    # Save components requiring review.
    with open(
        OUTPUT_DIR / "component_review_required.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "screenshot_id",
                "attribute",
                "side",
                "component_count",
                "status"
            ]
        )

        writer.writeheader()
        writer.writerows(review_records)

    create_contact_sheets(records)

    print("\nEXTRACTION COMPLETE")
    print("-------------------")
    print(f"Original crops processed: {len(crop_files)}")
    print(f"Digit components extracted: {len(records)}")
    print(f"Confirmed zero crops: {len(zero_records)}")
    print(f"Requires manual review: {len(review_records)}")
    print(f"Contact sheets: {len(list(CONTACT_DIR.glob('*.png')))}")

    print("\nOutput directory:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()