r"""
F1 Clash Analytics - consolidated numeric extraction

Run from the project root with the virtual environment activated:
    py src/extract_all_numeric_records.py

Reads the original screenshots plus any manual-confirmation CSVs.
Writes (to data/processed/extracted/):
    final_numeric_extraction.csv   one row per crop (20 per screenshot)
    final_numeric_review.csv       one row per screenshot + attribute

Sign of every difference comes from colour (teal = +, red = -), never from OCR.
OCR reads only the digits. Nothing is invented: conflicts stay flagged.
"""
from pathlib import Path
import re

import cv2
import numpy as np
import pandas as pd
import pytesseract

ROOT = Path(__file__).resolve().parents[1]
SCREENSHOT_DIR = ROOT / "data" / "raw" / "screenshots"
OUT_DIR = ROOT / "data" / "processed" / "extracted"
OUT_DIR.mkdir(parents=True, exist_ok=True)

_WIN_TESS = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
if _WIN_TESS.exists():
    pytesseract.pytesseract.tesseract_cmd = str(_WIN_TESS)

# Crop boxes at native screenshot resolution (1080 x 2340).
ATTRIBUTES = [
    ("Overtaking", 876),
    ("Defending", 965),
    ("Qualifying", 1054),
    ("Race Start", 1143),
    ("Tyre Management", 1232),
]
CROP_HEIGHT = 50
REGIONS = {                      # name: (x, width)
    "Left_Rating": (321, 80),
    "Right_Rating": (782, 80),
    "Left_Difference": (415, 100),
    "Right_Difference": (875, 100),
}
MIN_SIGN_PIXELS = 40             # coloured pixels needed to trust a sign
SIGN_MAX_AREA = 330              # leftmost blob smaller than this is the +/- glyph


# ---------------------------------------------------------------- key helpers
def short_id(text):
    """'Screenshot_20261121_130625_F1 Clash' or '130625' -> '130625'."""
    m = re.search(r"(?<!\d)(\d{6})(?!\d)", str(text))
    return m.group(1) if m else str(text).strip()

def norm_attr(text):
    return str(text).replace("_", " ").strip().lower()

def norm_crop(text):
    return str(text).strip().lower().replace(" ", "_").replace("-", "_")

def row_key(row):
    """Build (screenshot, attribute, crop_type) from whatever columns exist."""
    cols = {c.lower().strip(): c for c in row.index}
    def get(*names):
        for n in names:
            if n in cols and pd.notna(row[cols[n]]):
                return str(row[cols[n]])
        return None
    shot = get("screenshot", "screenshot_id", "screenshot_name", "image")
    attr = get("attribute")
    crop = get("crop_type", "crop", "region", "crop_name")
    crop_file = get("crop_file", "filename", "file_name", "crop_filename")
    if crop_file and not (shot and attr and crop):
        m = re.match(r"(\d{6})_(.+)_(left|right)_(difference|rating)$",
                     Path(crop_file).stem, re.I)
        if m:
            shot, attr = m.group(1), m.group(2)
            crop = f"{m.group(3)}_{m.group(4)}"
    if not (shot and attr and crop):
        return None
    return (short_id(shot), norm_attr(attr), norm_crop(crop))


def load_manual_overrides():
    overrides = {}
    base = ROOT / "data" / "processed" / "numeric_crops_stage3"
    sources = [
        (base / "multi_screenshot_pilot_v2" / "difference_manual_review.csv", False),
        (base / "digit_templates" / "confirmed_zero_crops.csv", True),
    ]
    for path, is_zero_file in sources:
        if not path.exists():
            print(f"[overrides] not found, skipped: {path}")
            continue
        df = pd.read_csv(path)
        print(f"[overrides] {path.name}: columns = {list(df.columns)}")
        used = skipped = 0
        for _, row in df.iterrows():
            if is_zero_file:
                screenshot_id = str(int(float(row["screenshot_id"])))
                side = str(row["side"]).strip().lower()
                crop = "Left_Difference" if side == "left" else "Right_Difference"

                key = (
                    short_id(screenshot_id),
                    norm_attr(row["attribute"]),
                    norm_crop(crop)
                )
            else:
                key = row_key(row)

            if key is None:
                skipped += 1
                continue
            if is_zero_file:
                overrides[key] = 0
                used += 1
                continue
            value = next((row[c] for c in df.columns
                          if c.lower() in ("manual_verified_value", "manual_value")
                          and pd.notna(row[c])), None)
            status_col = next((c for c in df.columns
                               if c.lower() == "verification_status"), None)
            confirmed = (status_col is None
                         or str(row[status_col]).strip().upper() == "USER_CONFIRMED")
            if value is not None and confirmed:
                overrides[key] = int(value)
                used += 1
            else:
                skipped += 1
        print(f"[overrides]   loaded {used}, skipped {skipped}")
    return overrides


# ---------------------------------------------------------------- OCR helpers
def tesseract_digits(binary_black_on_white, psm):
    padded = cv2.copyMakeBorder(binary_black_on_white, 20, 20, 20, 20,
                                cv2.BORDER_CONSTANT, value=255)
    config = f"--oem 3 --psm {psm} -c tessedit_char_whitelist=0123456789"
    return pytesseract.image_to_string(padded, config=config).strip()

def to_int(text):
    return int(text) if text and text.isdigit() else None

def read_rating(crop):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    a, b = tesseract_digits(binary, 8), tesseract_digits(binary, 13)
    return a, to_int(a), b, to_int(b), ""

def colour_masks(crop):
    bch, gch, rch = [crop[..., i].astype(int) for i in range(3)]
    teal = (rch < 110) & (gch > 150) & (bch > 160)
    red = (rch > 170) & (gch < 110) & (bch < 110)
    return teal, red

def read_difference(crop):
    """Return raw_a, value_a, raw_b, value_b, sign_note. Sign from colour only."""
    teal, red = colour_masks(crop)
    n_teal, n_red = int(teal.sum()), int(red.sum())
    if max(n_teal, n_red) < MIN_SIGN_PIXELS or (n_teal and n_red and
            min(n_teal, n_red) > 0.2 * max(n_teal, n_red)):
        return "", None, "", None, f"SIGN_UNCLEAR(teal={n_teal},red={n_red})"
    sign, mask = (1, teal) if n_teal > n_red else (-1, red)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    comps = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 20]
    comps.sort(key=lambda i: stats[i, cv2.CC_STAT_LEFT])
    if comps and stats[comps[0], cv2.CC_STAT_AREA] < SIGN_MAX_AREA:
        comps = comps[1:]                      # drop the +/- glyph
    if not comps:
        return "", None, "", None, "NO_DIGIT_COMPONENTS"

    digits_mask = np.isin(labels, comps)
    img = np.where(digits_mask, 0, 255).astype(np.uint8)       # black on white
    x0 = stats[comps[0], cv2.CC_STAT_LEFT]
    x1 = max(stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] for i in comps)
    img = img[:, max(x0 - 2, 0):x1 + 2]
    img = cv2.resize(img, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)

    raw_a = tesseract_digits(img, 7)                           # whole digit strip
    per = []                                                   # one glyph at a time
    for i in comps:
        x, w = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_WIDTH]
        g = np.where(labels[:, x:x + w] == i, 0, 255).astype(np.uint8)
        g = cv2.resize(g, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
        per.append(tesseract_digits(g, 10))
    raw_b = "".join(per)

    va, vb = to_int(raw_a), to_int(raw_b)
    # digit count must equal glyph count, otherwise the reading is not trusted
    if va is not None and len(raw_a) != len(comps):
        va = None
    if vb is not None and len(raw_b) != len(comps):
        vb = None
    va = None if va is None else sign * va
    vb = None if vb is None else sign * vb
    return raw_a, va, raw_b, vb, f"sign={'+' if sign > 0 else '-'};glyphs={len(comps)}"


# ----------------------------------------------------------------------- main
def main():
    files = sorted(p for p in SCREENSHOT_DIR.iterdir()
                   if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not files:
        raise SystemExit(f"No screenshots found in {SCREENSHOT_DIR}")

    overrides = load_manual_overrides()
    used_keys = set()
    detail = []

    for path in files:
        image = cv2.imread(str(path))
        if image is None:
            print(f"SKIP unreadable image: {path.name}")
            continue
        sid = short_id(path.stem)
        for attribute, y in ATTRIBUTES:
            for region, (x, width) in REGIONS.items():
                crop = image[y:y + CROP_HEIGHT, x:x + width]
                if crop.size == 0:
                    continue
                is_diff = "Difference" in region
                raw_a, val_a, raw_b, val_b, note = (
                    read_difference(crop) if is_diff else read_rating(crop))

                key = (sid, norm_attr(attribute), norm_crop(region))
                manual = overrides.get(key)
                if manual is not None:
                    used_keys.add(key)
                    final_value, status = manual, "USER_CONFIRMED"
                elif val_a is not None and val_a == val_b:
                    final_value, status = val_a, "OCR_AGREEMENT"
                elif val_a is not None and val_b is not None:
                    final_value, status = None, "MANUAL_REVIEW_DISAGREEMENT"
                elif val_a is not None or val_b is not None:
                    final_value, status = None, "MANUAL_REVIEW_SINGLE_READING"
                else:
                    final_value, status = None, "MISSING"

                detail.append({
                    "screenshot": sid, "attribute": attribute, "crop_type": region,
                    "raw_primary": raw_a, "value_primary": val_a,
                    "raw_secondary": raw_b, "value_secondary": val_b,
                    "note": note, "final_value": final_value, "status": status,
                })
        print(f"Processed {path.name}")

    df = pd.DataFrame(detail)
    detail_path = OUT_DIR / "final_numeric_extraction.csv"
    df.to_csv(detail_path, index=False)

    summary = []
    for (sid, attribute), g in df.groupby(["screenshot", "attribute"], sort=False):
        v = {r["crop_type"]: r["final_value"] for _, r in g.iterrows()}
        def num(k):
            x = v.get(k)
            return None if x is None or pd.isna(x) else int(x)
        lr, rr, ld, rd = (num("Left_Rating"), num("Right_Rating"),
                          num("Left_Difference"), num("Right_Difference"))
        lc = lr + ld if lr is not None and ld is not None else None
        rc = rr + rd if rr is not None and rd is not None else None
        if lc is not None and rc is not None:
            rec = "RECONCILED" if lc == rc else "CALCULATION_DISAGREEMENT"
        else:
            rec = "INCOMPLETE"
        summary.append({
            "screenshot": sid, "attribute": attribute,
            "left_rating": lr, "left_difference": ld, "left_calculated_selected_rating": lc,
            "right_rating": rr, "right_difference": rd, "right_calculated_selected_rating": rc,
            "reconciliation_status": rec,
        })
    sdf = pd.DataFrame(summary)
    review_path = OUT_DIR / "final_numeric_review.csv"
    sdf.to_csv(review_path, index=False)

    unused = set(overrides) - used_keys
    print("\nExtraction complete.")
    print(f"Detailed OCR:          {detail_path}")
    print(f"Reconciliation review: {review_path}")
    print("\nStatus counts:")
    print(df["status"].value_counts(dropna=False).to_string())
    print("\nReconciliation counts:")
    print(sdf["reconciliation_status"].value_counts(dropna=False).to_string())
    if overrides:
        print(f"\nManual overrides loaded: {len(overrides)}; applied: {len(used_keys)}; "
              f"never matched a crop: {len(unused)}")
        for k in sorted(unused)[:10]:
            print("  unmatched override:", k)


if __name__ == "__main__":
    main()