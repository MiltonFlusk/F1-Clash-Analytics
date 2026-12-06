from pathlib import Path
import subprocess
import sys

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


VALIDATION_SCRIPTS = [
    (
        "test_weighted_rating.py",
        "ALL WEIGHTED RATING TESTS PASSED",
        "Tests performed: 5",
        "Failed: 0",
        ["weighted_rating_test.csv"],
    ),
    (
        "test_data_integrity.py",
        "ALL DATA INTEGRITY TESTS PASSED",
        "Tests performed: 4",
        "Failed: 0",
        ["data_integrity_test.csv"],
    ),
    (
        "test_error_detection.py",
        "ALL ERROR DETECTION TESTS PASSED",
        "Tests performed: 5",
        "Errors missed: 0",
        ["error_detection_test.csv"],
    ),
    (
        "test_cross_screenshot.py",
        "ALL CROSS-SCREENSHOT TESTS PASSED",
        "Tests performed: 7",
        "Failed: 0",
        [
            "cross_screenshot_test.csv",
            "cross_screenshot_test_results.csv",
        ],
    ),
]


@pytest.mark.parametrize(
    "script_name,success_message,scenario_count,failure_count,reports",
    VALIDATION_SCRIPTS,
)
def test_validation_script(
    script_name,
    success_message,
    scenario_count,
    failure_count,
    reports,
):
    script_path = PROJECT_ROOT / "src" / script_name

    result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    output = result.stdout + result.stderr

    assert result.returncode == 0, (
        f"{script_name} failed to execute:\n{output}"
    )

    assert success_message in output, (
        f"Expected success message was not found:\n{output}"
    )

    assert scenario_count in output, (
        f"Expected scenario count was not found:\n{output}"
    )

    assert failure_count in output, (
        f"Expected zero failures:\n{output}"
    )

    report_directory = (
        PROJECT_ROOT / "data" / "processed" / "extracted"
    )

    for report in reports:
        report_path = report_directory / report

        assert report_path.exists(), (
            f"Expected report was not generated: {report}"
        )

        assert report_path.stat().st_size > 0, (
            f"Generated report is empty: {report}"
        )
