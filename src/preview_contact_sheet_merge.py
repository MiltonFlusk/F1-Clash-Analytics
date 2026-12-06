from pathlib import Path
import pandas as pd

root = Path(".")
source = root / "contact_sheet_values.tsv"
target = root / "data/processed/numeric_crops_stage3/multi_screenshot_pilot_v2/difference_manual_review.csv"
output = target.with_name("difference_manual_review_merged_preview.csv")

columns = ["sheet", "screenshot_id", "attribute", "side", "value", "type"]
new = pd.read_csv(source, sep="\t", header=None, names=columns)
old = pd.read_csv(target)

def make_key(screenshot, attribute, crop_type):
    import re

    matches = re.findall(r"(?<!\d)\d{6}(?!\d)", str(screenshot))

    if not matches:
        raise ValueError(f"Could not identify screenshot ID: {screenshot}")

    screenshot_id = matches[-1]

    return (
        screenshot_id,
        str(attribute).replace("_", " ").strip().lower(),
        str(crop_type).strip().lower()
    )

def contact_key(row):
    attribute = row["attribute"].replace(" ", "_")
    side = row["side"].strip().lower()
    crop = "Left_Difference" if side == "left" else "Right_Difference"
    return make_key(row["screenshot_id"], attribute, crop)

def existing_key(row):
    return make_key(row["screenshot"], row["attribute"], row["crop_type"])

old_keys = {existing_key(row): row for _, row in old.iterrows()}

visible = new[new["type"].str.upper() == "VISIBLE"].copy()
zeros = new[new["type"].str.upper() == "BLANK_CROP"].copy()

if len(new) != 290 or new["screenshot_id"].nunique() != 29:
    raise ValueError("Unexpected source row or screenshot count.")

if new.duplicated(["screenshot_id", "attribute", "side"]).any():
    raise ValueError("Duplicate source keys detected.")

additions = []
overlaps = []

for _, row in visible.iterrows():
    key = contact_key(row)
    value = int(row["value"])

    if key in old_keys:
        previous = old_keys[key]
        previous_value = int(previous["manual_verified_value"])

        if previous_value != value:
            raise ValueError(
                f"CONFLICT: {key}: existing {previous_value}, "
                f"contact sheet {value}"
            )

        overlaps.append(key)
        continue

    attribute = row["attribute"].replace(" ", "_")
    side = row["side"].strip().lower()

    additions.append({
        "screenshot": f"Screenshot_20261121_{int(row['screenshot_id']):06d}_F1 Clash",
        "attribute": attribute,
        "crop_type": "Left_Difference" if side == "left" else "Right_Difference",
        "crop_file": str(row["sheet"]) + ".png",
        "psm_7": None,
        "psm_13": None,
        "detected_sign": "+" if value > 0 else "-",
        "ocr_agreement": False,
        "manual_verified_value": value,
        "verification_status": "USER_CONFIRMED"
    })

merged = pd.concat([old, pd.DataFrame(additions)], ignore_index=True)

if merged.duplicated(["screenshot", "attribute", "crop_type"]).any():
    raise ValueError("Duplicate keys found in merged output.")

merged.to_csv(output, index=False)

print("PREVIEW CREATED")
print("Original records:", len(old))
print("Visible contact-sheet readings:", len(visible))
print("Blank crops retained in confirmed-zero file:", len(zeros))
print("Matching existing records:", len(overlaps))
print("New records added:", len(additions))
print("Preview records:", len(merged))
print("Preview file:", output)
print("Original file unchanged.")