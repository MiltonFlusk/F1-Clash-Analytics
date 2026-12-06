from pathlib import Path
import re
import csv

# Project directories
OCR_FOLDER = Path("data/processed/ocr_preview_old")
OUTPUT_FOLDER = Path("data/processed/extracted")

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

results = []

# Match two abbreviated driver names on the same line
driver_pattern = re.compile(
    r"([A-Z]\.\s*[A-Za-z]+)\s+"
    r"([A-Z]\.\s*[A-Za-z]+)",
    re.IGNORECASE
)

for file_path in sorted(OCR_FOLDER.glob("*.txt")):

    text = file_path.read_text(
        encoding="utf-8",
        errors="replace"
    )

    lines = text.splitlines()

    left_driver = ""
    right_driver = ""
    comparison_line_index = None

    # Locate comparison-driver line
    for index, line in enumerate(lines):

        match = driver_pattern.search(line)

        if match:
            left_driver = match.group(1).strip()
            right_driver = match.group(2).strip()
            comparison_line_index = index
            break

    # Capture the text above the comparison drivers
    header_lines = []

    if comparison_line_index is not None:
        header_lines = lines[:comparison_line_index]

    # Retain the last 12 lines of the header for inspection
    header_text = " | ".join(
        line.strip()
        for line in header_lines[-12:]
        if line.strip()
    )

    results.append({
        "screenshot": file_path.stem,
        "selected_driver_area": header_text,
        "left_driver": left_driver,
        "right_driver": right_driver,
        "status": (
            "REVIEW_SELECTED_DRIVER"
            if left_driver and right_driver
            else "REVIEW_ALL_NAMES"
        )
    })


# Export results
output_file = (
    OUTPUT_FOLDER / "driver_name_diagnostics_v2.csv"
)

with output_file.open(
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "screenshot",
            "selected_driver_area",
            "left_driver",
            "right_driver",
            "status"
        ]
    )

    writer.writeheader()
    writer.writerows(results)


print(f"Processed {len(results)} OCR files.")

successful = sum(
    1 for row in results
    if row["left_driver"] and row["right_driver"]
)

print(f"Comparison pairs detected: {successful}")
print(f"Selected-driver areas captured: {len(results)}")
print(f"Report saved to: {output_file}")