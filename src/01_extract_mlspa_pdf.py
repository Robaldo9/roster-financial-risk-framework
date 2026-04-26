import re
from pathlib import Path

import pandas as pd
import pdfplumber


PDF_PATH = Path("data/raw/mlspa_2025_fall_salary_release.pdf")
OUTPUT_PATH = Path("data/processed/mlspa_2025_fall_salary_clean.csv")


EXPECTED_COLUMNS = [
    "first_name",
    "last_name",
    "team_name",
    "position",
    "base_salary",
    "guaranteed_compensation",
    "source_page",
]


def clean_text(value):
    if value is None:
        return ""

    text = str(value)
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def clean_money(value):
    if value is None:
        return None

    text = str(value)
    text = text.replace("$", "")
    text = text.replace(",", "")
    text = text.strip()
    text = re.sub(r"[^0-9.\-]", "", text)

    if text == "":
        return None

    try:
        return float(text)
    except ValueError:
        return None


def normalize_header(value):
    value = clean_text(value).lower()
    value = value.replace(" ", "")
    value = value.replace("-", "")
    return value


def row_looks_like_player(row):
    if len(row) < 6:
        return False

    first_name = clean_text(row[0])
    last_name = clean_text(row[1])
    team_name = clean_text(row[2])
    position = clean_text(row[3])
    base_salary = clean_money(row[4])
    guaranteed_compensation = clean_money(row[5])

    if not first_name or not last_name or not team_name or not position:
        return False

    if base_salary is None or guaranteed_compensation is None:
        return False

    header_tokens = {
        "firstname",
        "lastname",
        "teamname",
        "position",
        "pabasesalary",
        "guaranteedcomp",
    }

    row_tokens = {normalize_header(item) for item in row[:6]}

    if row_tokens.intersection(header_tokens):
        return False

    return True


def extract_rows_from_pdf():
    extracted_rows = []

    if not PDF_PATH.exists():
        raise FileNotFoundError(
            f"PDF not found at {PDF_PATH}. "
            "Put the MLSPA PDF inside data/raw and rename it correctly."
        )

    with pdfplumber.open(PDF_PATH) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            tables = page.extract_tables()

            for table in tables:
                if not table:
                    continue

                for row in table:
                    if row is None:
                        continue

                    row = row[:6]

                    if row_looks_like_player(row):
                        extracted_rows.append(
                            {
                                "first_name": clean_text(row[0]),
                                "last_name": clean_text(row[1]),
                                "team_name": clean_text(row[2]),
                                "position": clean_text(row[3]),
                                "base_salary": clean_money(row[4]),
                                "guaranteed_compensation": clean_money(row[5]),
                                "source_page": page_number,
                            }
                        )

    return extracted_rows


def validate_dataset(df):
    required_columns = EXPECTED_COLUMNS

    missing_columns = [
        column for column in required_columns if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    if df.empty:
        raise ValueError("No player rows were extracted from the PDF.")

    if df["team_name"].nunique() < 20:
        raise ValueError(
            "Too few teams extracted. PDF parsing likely failed."
        )

    if len(df) < 500:
        raise ValueError(
            "Too few players extracted. PDF parsing likely failed."
        )

    if df["guaranteed_compensation"].isna().any():
        raise ValueError(
            "Some guaranteed compensation values are missing."
        )


def main():
    rows = extract_rows_from_pdf()

    df = pd.DataFrame(rows)

    if df.empty:
        raise ValueError("Extraction failed. No valid rows found.")

    df["player_name"] = (
        df["first_name"].astype(str).str.strip()
        + " "
        + df["last_name"].astype(str).str.strip()
    )

    df = df[
        [
            "player_name",
            "first_name",
            "last_name",
            "team_name",
            "position",
            "base_salary",
            "guaranteed_compensation",
            "source_page",
        ]
    ]

    df = df.drop_duplicates(
        subset=[
            "player_name",
            "team_name",
            "position",
            "base_salary",
            "guaranteed_compensation",
        ]
    )

    validate_dataset(df)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(OUTPUT_PATH, index=False)

    print("")
    print("PHASE 1 COMPLETE: MLSPA PDF EXTRACTION")
    print("--------------------------------------")
    print(f"Rows extracted: {len(df)}")
    print(f"Teams extracted: {df['team_name'].nunique()}")
    print(f"Output file: {OUTPUT_PATH}")
    print("")
    print("Top 10 teams by guaranteed compensation:")
    print(
        df.groupby("team_name")["guaranteed_compensation"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
        .to_string()
    )
    print("")


if __name__ == "__main__":
    main()