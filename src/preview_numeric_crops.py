from pathlib import Path
import cv2
import math

PROJECT_DIR = Path(__file__).resolve().parents[1]

INPUT_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "numeric_crops_stage3"
    / "native"
)

OUTPUT_PATH = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "numeric_crops_stage3"
    / "contact_sheet.png"
)

# Arrange 20 crops in 4 columns and 5 rows
COLUMNS = 4
CELL_WIDTH = 330
CELL_HEIGHT = 180
LABEL_HEIGHT = 35

files = sorted(INPUT_DIR.glob("*.png"))

if len(files) != 20:
    raise ValueError(
        f"Expected 20 crop images, found {len(files)}"
    )

rows = math.ceil(len(files) / COLUMNS)

sheet = 255 * (
    __import__("numpy").ones(
        (
            rows * CELL_HEIGHT,
            COLUMNS * CELL_WIDTH,
            3
        ),
        dtype="uint8"
    )
)

for index, file_path in enumerate(files):

    image = cv2.imread(str(file_path))

    if image is None:
        raise ValueError(f"Could not read {file_path.name}")

    # Enlarge for easier visual inspection
    scale = min(
        (CELL_WIDTH - 20) / image.shape[1],
        (CELL_HEIGHT - LABEL_HEIGHT - 20) / image.shape[0]
    )

    resized = cv2.resize(
        image,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_CUBIC
    )

    row = index // COLUMNS
    column = index % COLUMNS

    x = column * CELL_WIDTH
    y = row * CELL_HEIGHT

    cv2.putText(
        sheet,
        file_path.stem,
        (x + 8, y + 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 0, 0),
        1,
        cv2.LINE_AA
    )

    image_x = x + (CELL_WIDTH - resized.shape[1]) // 2
    image_y = y + LABEL_HEIGHT + (
        CELL_HEIGHT - LABEL_HEIGHT - resized.shape[0]
    ) // 2

    sheet[
        image_y:image_y + resized.shape[0],
        image_x:image_x + resized.shape[1]
    ] = resized

cv2.imwrite(str(OUTPUT_PATH), sheet)

print("CONTACT SHEET CREATED")
print(f"Images included: {len(files)}")
print(f"Saved to: {OUTPUT_PATH}")