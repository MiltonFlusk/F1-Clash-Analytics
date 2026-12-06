# F1 Clash Analytics

An independent, Python-based analytics project that transforms F1 Clash gameplay screenshots into structured driver-performance data, comparative ratings and interactive visualisations.

## 1. Project Overview

F1 Clash Analytics is a data extraction, processing and visualisation project developed to analyse driver performance using screenshots captured from the F1 Clash mobile game.

The project explores how image processing, Optical Character Recognition (OCR), data validation and weighted scoring methodologies can be combined to transform unstructured visual information into structured analytical datasets.

The objective is to create a reproducible analytical workflow that extracts driver attributes, identifies selected drivers, validates numerical observations and compares performance across available screenshots.

## 2. Key Features

- Automated numerical extraction from gameplay screenshots using Tesseract OCR.
- Image processing and colour-based identification of positive and negative rating differences.
- Dual OCR readings to identify extraction disagreements.
- Driver-name recognition using text normalisation and a reference dictionary.
- Manual verification of uncertain numerical values and driver identities.
- Numerical reconciliation and data-integrity checks.
- Weighted driver-performance calculations.
- Interactive Streamlit dashboard.
- CSV and Excel analytical exports.

## 3. Technologies

| Technology          | Application                              |
| ------------------- | ---------------------------------------- |
| Python              | Core programming language                |
| OpenCV              | Image processing and screenshot analysis |
| Tesseract OCR       | Numerical and text recognition           |
| Pytesseract         | Python interface for Tesseract           |
| NumPy               | Numerical and image-array operations     |
| Pandas              | Data manipulation and analysis           |
| Regular Expressions | Text extraction and normalisation        |
| OpenPyXL            | Excel workbook generation                |
| Streamlit           | Interactive dashboard                    |
| Plotly              | Data visualisation                       |
| Git and GitHub      | Version control and project management   |

## 4. Data Collection and Processing

### Screenshot Collection

Gameplay screenshots are manually captured from the F1 Clash Android application.

The screenshots contain driver performance attributes, numerical ratings and rating differences between competing drivers.

The extraction workflow uses screenshots at a native resolution of 1080 × 2340 pixels.

### Numerical Extraction

OpenCV is used to isolate predefined image regions corresponding to five performance attributes:

- Overtaking
- Defending
- Qualifying
- Race Start
- Tyre Management

For each attribute, four numerical regions are processed:

- Left rating
- Right rating
- Left difference
- Right difference

This produces 20 numerical crop observations per screenshot.

Tesseract OCR performs two separate readings using different page segmentation modes. The resulting values are compared to identify potential extraction disagreements.

The extraction process distinguishes between:

- `OCR_AGREEMENT` — both readings agree.
- `USER_CONFIRMED` — a manually verified value takes precedence.
- `MANUAL_REVIEW_DISAGREEMENT` — both readings return different values.
- `MANUAL_REVIEW_SINGLE_READING` — only one reading produces a usable value.
- `MISSING` — neither reading produces a usable value.

### Colour-Based Difference Detection

Positive and negative rating differences are identified through colour rather than relying on OCR to recognise mathematical signs.

- Teal indicates a positive difference.
- Red indicates a negative difference.

The extraction process also checks colour evidence and digit components before accepting a result.

Unclear signs and uncertain digit readings are retained for review rather than automatically converted into accepted values.

### Driver Recognition

Driver identification combines OCR-extracted text, a reference dictionary, text normalisation and manually confirmed identities.

The recognition process handles differences in character formatting, punctuation, abbreviations and OCR output.

Identification results are classified using confidence-related statuses:

- `OCR_MATCH`
- `ROSTER_INFERENCE_REVIEW`
- `MANUAL_REVIEW`
- `USER_CONFIRMED`

Manually confirmed identities take precedence over automated recognition.

## 5. Validation and Reconciliation

The project incorporates validation logic and dedicated test scripts covering several aspects of data quality.

### OCR Agreement

Two Tesseract OCR readings, using different page segmentation modes, are compared before a numerical value is accepted automatically.

Disagreements are flagged for manual review.

### Rating Reconciliation

For each screenshot and attribute, the calculated rating is independently derived from both sides of the comparison.

**Left calculated rating**

Left rating + Left difference

**Right calculated rating**

Right rating + Right difference

The two calculations are compared.

Records receive one of the following reconciliation statuses:

- `RECONCILED`
- `CALCULATION_DISAGREEMENT`
- `INCOMPLETE`

### Data Integrity Checks

Validation scripts test for:

- Missing numerical ratings.
- Ratings outside permitted ranges.
- Inconsistent difference signs and detected colours.
- Incorrect zero-difference classifications.
- Missing or duplicate performance attributes.
- Incorrect weighted-rating calculations.

The project also includes dedicated tests for weighted-rating calculations, cross-screenshot comparisons and error detection.

These tests use defined sample datasets and reference cases. They demonstrate the validation logic but should not be interpreted as a complete end-to-end validation of every production screenshot.

## 6. Driver Performance Scoring

The project uses a weighted scoring methodology to reflect the relative importance assigned to each performance attribute.

| Attribute       | Weight |
| --------------- | -----: |
| Qualifying      |      5 |
| Overtaking      |      4 |
| Race Start      |      3 |
| Defending       |      2 |
| Tyre Management |      1 |
| **Total**       | **15** |

The weighted rating is calculated as:

$$
WR = \frac{5Q + 4O + 3R + 2D + T}{15}
$$

Where:

- Q = Qualifying
- O = Overtaking
- R = Race Start
- D = Defending
- T = Tyre Management

The resulting rating provides a consolidated measure of observed driver performance.

Driver rankings use average weighted ratings across available screenshot observations.

Results should be interpreted with consideration for differences in the number of observations available for each driver.

## 7. Interactive Dashboard

The Streamlit application provides an interactive interface for exploring the processed datasets.

The dashboard provides five main analytical sections, alongside data-export functionality.

### Project Overview

Provides an overview of the dataset, performance rankings and scoring methodology.

### Driver Rankings

Ranks drivers according to their average weighted performance ratings.

### Driver Comparison

Allows users to compare individual driver performance across the available attributes.

### Performance Analysis

Explores observed performance patterns and attribute-level results.

### Data Quality and Verification

Provides visibility into driver-identification statuses, reconciliation results and screenshot-level records.

### Data Exports

Users can download:

- Performance Data in CSV format.
- Analytics in Excel format, containing driver rankings, screenshot ratings and performance records.

## 8. Project Structure

```text
F1-Clash-Analytics/
│
├── src/
│   ├── build_driver_recognition.py
│   ├── build_final_workbook.py
│   ├── extract_all_numeric_records.py
│   ├── test_data_integrity.py
│   ├── test_error_detection.py
│   ├── test_weighted_rating.py
│   └── ... additional extraction, OCR,
│       validation and diagnostic scripts
│
├── public/
│   ├── app.py
│   ├── F1_Clash_Analytics_Final.xlsx
│   ├── requirements.txt
│   │
│   └── data/
│       └── processed/
│           └── extracted/
│               ├── driver_name_candidates.csv
│               ├── driver_recognition_dictionary.csv
│               ├── final_numeric_extraction.csv
│               └── final_numeric_review.csv
│
├── .gitignore
└── README.md
```

The `src/` directory contains the Python scripts developed for extraction, image processing, driver recognition, validation, diagnostics and workbook generation.

The `public/` directory contains the Streamlit application and the processed datasets required by the published dashboard.

Raw screenshots, intermediate processing files and local development environments are excluded from the public repository.

## 9. Installation and Execution

### Requirements

- Python 3.13 or a compatible Python environment.
- Git.
- Tesseract OCR for the screenshot-extraction workflow.
- Access to the original screenshot and intermediate data files for reproducing the full extraction pipeline.

### Clone the Repository

```bash
git clone https://github.com/MiltonFlusk/F1-Clash-Analytics.git
cd F1-Clash-Analytics
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### Install Dependencies

```bash
python -m pip install -r public/requirements.txt
```

### Launch the Dashboard

From the project root:

```bash
python -m streamlit run public/app.py
```

The application will open in your browser.

### Running the Extraction Workflow

The consolidated numerical extraction script is designed to run from the project root:

```bash
python src/extract_all_numeric_records.py
```

The extraction workflow expects original screenshots and relevant manual-confirmation files in the local `data/` directory.

These raw and intermediate inputs are not included in the published repository.

## 10. Limitations

- Screenshot acquisition is manual.
- OCR accuracy depends on screenshot quality and image consistency.
- Some numerical readings require manual verification.
- Driver identification may require manual confirmation where OCR evidence is incomplete.
- Driver rankings depend on the available screenshot observations.
- The published dashboard uses pre-extracted datasets rather than processing new screenshots directly.

The project is an independent analytical exercise based on observations from F1 Clash gameplay. Its ratings represent the project's scoring methodology and should not be interpreted as official game ratings or developer rankings.

## 11. Future Development

Potential areas for further development include:

- Expanding the screenshot dataset.
- Improving OCR accuracy and reducing manual review requirements.
- Strengthening automated driver identification.
- Expanding comparative driver-performance analysis.
- Introducing additional statistical measures.
- Tracking performance changes across successive game updates.
- Developing more advanced analytical visualisations.

## 12. Project Purpose

This project demonstrates the application of Python programming, image processing, data extraction, data validation and quantitative analysis to a practical problem.

It brings together several stages of the data analytics lifecycle, from unstructured data collection to structured processing, analytical modelling and interactive reporting.

## Testing and Validation

The project includes a pytest-based integration testing framework for its existing validation scripts.

### Install development dependencies

Activate your virtual environment and install the development requirements:

```powershell
python -m pip install -r requirements-dev.txt
```

### Run the test suite

Execute the following command from the project root:

```powershell
python -m pytest -v -p no:cacheprovider
```

### Validation coverage

The integration tests execute four standalone validation scripts:

| Validation script | Scenarios |
|---|---:|
| `test_weighted_rating.py` | 5 |
| `test_data_integrity.py` | 4 |
| `test_error_detection.py` | 5 |
| `test_cross_screenshot.py` | 7 |
| **Total** | **21** |

The pytest framework checks script execution, expected success messages, scenario counts, failure counts and the generation of validation reports.

The original standalone validation scripts are preserved independently of the pytest framework.

---

**Developed by Milton Flusk**

Independent F1 Clash Analytics Project  
Python | Data Engineering | Quantitative Analysis | Business Intelligence
