import subprocess
import sys
from pathlib import Path


PROJECT_STEPS = [
    "src/01_extract_mlspa_pdf.py",
    "src/02_build_real_mls_risk_dataset.py",
    "src/03_run_monte_carlo_stress_test.py",
    "src/04_create_comparative_audit.py",
    "src/05_create_final_dashboard.py",
]


def run_step(script_path):
    print("")
    print("=" * 80)
    print(f"RUNNING: {script_path}")
    print("=" * 80)

    result = subprocess.run(
        [sys.executable, script_path],
        check=False,
    )

    if result.returncode != 0:
        raise RuntimeError(f"Step failed: {script_path}")

    print("")
    print(f"COMPLETED: {script_path}")


def validate_project_structure():
    required_paths = [
        Path("data/raw/mlspa_2025_fall_salary_release.pdf"),
        Path("src/01_extract_mlspa_pdf.py"),
        Path("src/02_build_real_mls_risk_dataset.py"),
        Path("src/03_run_monte_carlo_stress_test.py"),
        Path("src/04_create_comparative_audit.py"),
        Path("src/05_create_final_dashboard.py"),
    ]

    missing_paths = [path for path in required_paths if not path.exists()]

    if missing_paths:
        missing_text = "\n".join(str(path) for path in missing_paths)
        raise FileNotFoundError(
            "Missing required project files:\n"
            f"{missing_text}"
        )


def main():
    validate_project_structure()

    for step in PROJECT_STEPS:
        run_step(step)

    print("")
    print("=" * 80)
    print("PROJECT COMPLETE")
    print("=" * 80)
    print("")
    print("Final dashboard:")
    print("reports/final_dashboard/MLS_Roster_Financial_Risk_Dashboard.html")
    print("")
    print("Open with:")
    print("open reports/final_dashboard/MLS_Roster_Financial_Risk_Dashboard.html")
    print("")


if __name__ == "__main__":
    main()