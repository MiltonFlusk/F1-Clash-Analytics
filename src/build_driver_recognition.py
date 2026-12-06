import pandas as pd
import re
import unicodedata
from pathlib import Path


# --------------------------------------------------
# 1. FILE LOCATIONS
# --------------------------------------------------

INPUT_FILE = Path(
    "data/processed/extracted/driver_name_diagnostics_v2.csv"
)

REPORT_FILE = Path(
    "data/processed/extracted/driver_name_candidates.csv"
)

DICTIONARY_FILE = Path(
    "data/processed/extracted/driver_recognition_dictionary.csv"
)


# --------------------------------------------------
# 2. PROVISIONAL DRIVER RECOGNITION DICTIONARY
# --------------------------------------------------

DRIVERS = {
    "Alexander Albon": ["ALBON", "ALEX ALBON", "ALEXANDER ALBON"],
    "Fernando Alonso": ["ALONSO", "FERNANDO ALONSO"],
    "Oliver Bearman": ["BEARMAN", "OLLIE BEARMAN", "OLIVER BEARMAN"],
    "Valtteri Bottas": ["BOTTAS", "VALTTERI BOTTAS"],
    "Gabriel Bortoleto": ["BORTOLETO", "GABRIEL BORTOLETO"],
    "Franco Colapinto": ["COLAPINTO", "FRANCO COLAPINTO"],
    "Pierre Gasly": ["GASLY", "PIERRE GASLY"],
    "Lewis Hamilton": ["HAMILTON", "LEWIS HAMILTON"],
    "Nico Hulkenberg": ["HULKENBERG", "HULKENBERG", "NICO HULKENBERG"],
    "Isack Hadjar": ["HADJAR", "ISACK HADJAR"],
    "Charles Leclerc": ["LECLERC", "CHARLES LECLERC"],
    "Arvid Lindblad": ["LINDBLAD", "ARVID LINDBLAD", "LEVDBLAD"],
    "Liam Lawson": ["LAWSON", "LIAM LAWSON"],
    "Esteban Ocon": ["OCON", "ESTEBAN OCON"],
    "Sergio Perez": ["PEREZ", "SERGIO PEREZ"],
    "Oscar Piastri": ["PIASTRI", "OSCAR PIASTRI"],
    "Carlos Sainz": ["SAINZ", "SAIN2Z", "CARLOS SAINZ"],
    "Lance Stroll": ["STROLL", "LANCE STROLL"],
    "Max Verstappen": ["VERSTAPPEN", "MAX VERSTAPPEN"],
    "George Russell": ["RUSSELL", "GEORGE RUSSELL"],
    "Lando Norris": ["NORRIS", "LANDO NORRIS"],
    "Kimi Antonelli": ["ANTONELLI", "KIMI ANTONELLI"],
}


# --------------------------------------------------
# 3. MANUAL CONFIRMATIONS
# --------------------------------------------------

MANUAL_OVERRIDES = {
    "Screenshot_20261121_130440_F1 Clash": "Kimi Antonelli",
    "Screenshot_20261121_130548_F1 Clash": "Sergio Perez",
    "Screenshot_20261121_130551_F1 Clash": "Kimi Antonelli",
    "Screenshot_20261121_130625_F1 Clash": "Esteban Ocon",
    "Screenshot_20261121_130631_F1 Clash": "Lance Stroll",
}

# --------------------------------------------------
# 4. TEXT NORMALISATION
# --------------------------------------------------

def normalise(text):
    if pd.isna(text):
        return ""

    text = str(text).upper()

    text = unicodedata.normalize("NFKD", text)
    text = "".join(
        char for char in text
        if not unicodedata.combining(char)
    )

    text = re.sub(r"[^A-Z0-9 ]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# --------------------------------------------------
# 5. BUILD ALIAS LOOKUP
# --------------------------------------------------

ALIAS_LOOKUP = {}

for driver, aliases in DRIVERS.items():
    for alias in aliases:
        ALIAS_LOOKUP[normalise(alias)] = driver

    ALIAS_LOOKUP[normalise(driver)] = driver


# --------------------------------------------------
# 6. RECOGNISE A DRIVER
# --------------------------------------------------

def recognise_driver(text):

    cleaned = normalise(text)

    if not cleaned:
        return "", "NO_MATCH", "No readable name"

    # Match complete names even when OCR inserts separators
    for driver in DRIVERS:

        full_name = normalise(driver)

        if full_name in cleaned:
            return driver, "OCR_MATCH", "Full name detected"

    # Match known aliases
    for alias, driver in ALIAS_LOOKUP.items():

        if len(alias) < 4:
            continue

        if re.search(
            r"\b" + re.escape(alias) + r"\b",
            cleaned
        ):

            if len(alias.split()) >= 2:
                return driver, "OCR_MATCH", "Full name detected"

            return driver, "ROSTER_INFERENCE_REVIEW", "Surname only"

    return "", "MANUAL_REVIEW", "No reliable dictionary match"
# --------------------------------------------------
# 7. LOAD EXISTING DIAGNOSTICS
# --------------------------------------------------

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input file not found: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE, encoding="utf-8-sig")


required_columns = [
    "screenshot",
    "selected_driver_area",
    "left_driver",
    "right_driver",
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing expected columns: {missing_columns}"
    )


# --------------------------------------------------
# 8. IDENTIFY SELECTED DRIVER
# --------------------------------------------------

selected_names = []
selected_statuses = []
selected_evidence = []

for _, row in df.iterrows():

    screenshot = str(row["screenshot"])
    text = row["selected_driver_area"]

    filename = Path(screenshot).stem

    if filename in MANUAL_OVERRIDES:

        selected_names.append(
            MANUAL_OVERRIDES[filename]
        )

        selected_statuses.append("USER_CONFIRMED")

        selected_evidence.append(
            "Manual identification confirmed by user"
        )

    else:

        name, status, evidence = recognise_driver(text)

        selected_names.append(name)
        selected_statuses.append(status)
        selected_evidence.append(evidence)


df["selected_driver"] = selected_names
df["selected_status"] = selected_statuses
df["selected_evidence"] = selected_evidence


# --------------------------------------------------
# 9. NORMALISE COMPARISON DRIVERS
# --------------------------------------------------

def clean_comparison_name(text):

    if pd.isna(text):
        return "", "NO_MATCH"

    text = str(text).strip()

    # Handle abbreviated comparison names:
    # A. Lindblad -> Arvid Lindblad
    # P. Gasly -> Pierre Gasly

    match = re.match(
        r"^\s*([A-Z])\.\s*([A-Za-z]+)",
        text,
        flags=re.IGNORECASE
    )

    if match:

        surname = match.group(2)

        name, status, _ = recognise_driver(surname)

        if name:
            return name, "ROSTER_INFERENCE_REVIEW"

    return recognise_driver(text)[:2]


left_results = df["left_driver"].apply(clean_comparison_name)
right_results = df["right_driver"].apply(clean_comparison_name)

df["left_driver_clean"] = left_results.apply(lambda x: x[0])
df["left_driver_status"] = left_results.apply(lambda x: x[1])

df["right_driver_clean"] = right_results.apply(lambda x: x[0])
df["right_driver_status"] = right_results.apply(lambda x: x[1])


# --------------------------------------------------
# 10. CREATE RECOGNITION REPORT
# --------------------------------------------------

df.to_csv(
    REPORT_FILE,
    index=False,
    encoding="utf-8-sig"
)


# --------------------------------------------------
# 11. EXPORT DICTIONARY
# --------------------------------------------------

dictionary_rows = []

for driver, aliases in DRIVERS.items():

    for alias in aliases:

        dictionary_rows.append({
            "standard_driver_name": driver,
            "recognition_alias": alias,
        })


dictionary_df = pd.DataFrame(dictionary_rows)

dictionary_df.to_csv(
    DICTIONARY_FILE,
    index=False,
    encoding="utf-8-sig"
)


# --------------------------------------------------
# 12. SUMMARY
# --------------------------------------------------

print("\nDRIVER RECOGNITION COMPLETE")
print("---------------------------")

print(f"Screenshots processed: {len(df)}")

print("\nSelected driver status:")
print(df["selected_status"].value_counts().to_string())

print("\nUnresolved selected drivers:")

unresolved = df[
    df["selected_status"] == "MANUAL_REVIEW"
]

if unresolved.empty:
    print("None")
else:
    print(
        unresolved[
            ["screenshot", "selected_driver_area"]
        ].to_string(index=False)
    )

print("\nFiles created:")
print(REPORT_FILE)
print(DICTIONARY_FILE)