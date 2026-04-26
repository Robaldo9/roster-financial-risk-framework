import pandas as pd


INPUT_PATH = "data/processed/mlspa_2025_fall_salary_clean.csv"
OUTPUT_PATH = "data/processed/real_mls_risk_dataset.csv"
EXCLUDED_TEAM_NAMES = [
    "Without a Club",
    "Retired",
    "MLS Pool",
]

def assign_position_group(position):
    position = str(position).lower()

    if "goalkeeper" in position:
        return "Goalkeeper"

    if "back" in position:
        return "Defender"

    if "midfield" in position:
        return "Midfielder"

    if "wing" in position:
        return "Winger"

    if "forward" in position:
        return "Forward"

    return "Other"


def assign_injury_risk_score(position_group):
    risk_map = {
        "Goalkeeper": 0.10,
        "Defender": 0.15,
        "Midfielder": 0.18,
        "Winger": 0.22,
        "Forward": 0.23,
        "Other": 0.17,
    }

    return risk_map[position_group]


def assign_roster_status_proxy(guaranteed_compensation):
    if guaranteed_compensation >= 3_000_000:
        return "Star / DP-Level Compensation"

    if guaranteed_compensation >= 1_500_000:
        return "High-Cost Senior Player"

    if guaranteed_compensation >= 700_000:
        return "Senior Roster Contributor"

    if guaranteed_compensation >= 200_000:
        return "Squad Player"

    return "Low-Cost / Developmental Player"


def assign_contract_years_proxy(roster_status_proxy):
    if roster_status_proxy == "Star / DP-Level Compensation":
        return 3

    if roster_status_proxy == "High-Cost Senior Player":
        return 2

    if roster_status_proxy == "Senior Roster Contributor":
        return 2

    return 1


def estimate_market_value_proxy(guaranteed_compensation, roster_status_proxy):
    multiplier_map = {
        "Low-Cost / Developmental Player": 4.0,
        "Squad Player": 2.7,
        "Senior Roster Contributor": 2.2,
        "High-Cost Senior Player": 1.8,
        "Star / DP-Level Compensation": 1.5,
    }

    multiplier = multiplier_map[roster_status_proxy]

    return guaranteed_compensation * multiplier


def assign_performance_risk_score(row):
    salary = row["guaranteed_compensation"]
    team_average_salary = row["team_average_guaranteed_compensation"]

    if salary >= team_average_salary * 3:
        return 0.24

    if salary >= team_average_salary * 1.5:
        return 0.19

    if salary >= team_average_salary:
        return 0.15

    return 0.12


def classify_financial_risk(risk_to_salary_ratio):
    if risk_to_salary_ratio >= 0.42:
        return "High Risk"

    if risk_to_salary_ratio >= 0.30:
        return "Medium Risk"

    return "Low Risk"


def validate_input(df):
    required_columns = [
        "player_name",
        "team_name",
        "position",
        "base_salary",
        "guaranteed_compensation",
        "source_page",
    ]

    missing_columns = [
        column for column in required_columns if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    if df.empty:
        raise ValueError("Input dataset is empty.")

    if df["team_name"].nunique() < 30:
        raise ValueError("Too few teams. Input dataset may be incomplete.")

    if len(df) < 900:
        raise ValueError("Too few players. Input dataset may be incomplete.")


def validate_output(df):
    required_columns = [
        "player_id",
        "team_name",
        "player_name",
        "position",
        "position_group",
        "base_salary",
        "guaranteed_compensation",
        "roster_status_proxy",
        "contract_years_remaining_proxy",
        "estimated_market_value_proxy",
        "injury_risk_score",
        "performance_risk_score",
        "payroll_share",
        "total_contract_liability_proxy",
        "expected_injury_exposure",
        "expected_performance_exposure",
        "total_expected_risk_exposure",
        "risk_adjusted_roster_value_proxy",
        "payroll_efficiency_ratio",
        "risk_adjusted_roi",
        "risk_to_salary_ratio",
        "financial_risk_rating",
        "source_page",
    ]

    missing_columns = [
        column for column in required_columns if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing output columns: {missing_columns}")

    if df["total_expected_risk_exposure"].isna().any():
        raise ValueError("Risk exposure contains missing values.")

    if df["payroll_share"].isna().any():
        raise ValueError("Payroll share contains missing values.")


def main():
    df = pd.read_csv(INPUT_PATH)

    validate_input(df)

    df = df.copy()

    df = df[~df["team_name"].isin(EXCLUDED_TEAM_NAMES)].copy()

    df = df.dropna(subset=["guaranteed_compensation"])

    df["player_id"] = range(1, len(df) + 1)

    df["position_group"] = df["position"].apply(assign_position_group)

    df["injury_risk_score"] = df["position_group"].apply(
        assign_injury_risk_score
    )

    df["roster_status_proxy"] = df["guaranteed_compensation"].apply(
        assign_roster_status_proxy
    )

    df["contract_years_remaining_proxy"] = df["roster_status_proxy"].apply(
        assign_contract_years_proxy
    )

    df["team_total_guaranteed_compensation"] = df.groupby("team_name")[
        "guaranteed_compensation"
    ].transform("sum")

    df["team_average_guaranteed_compensation"] = df.groupby("team_name")[
        "guaranteed_compensation"
    ].transform("mean")

    df["performance_risk_score"] = df.apply(
        assign_performance_risk_score,
        axis=1,
    )

    df["estimated_market_value_proxy"] = df.apply(
        lambda row: estimate_market_value_proxy(
            row["guaranteed_compensation"],
            row["roster_status_proxy"],
        ),
        axis=1,
    )

    df["payroll_share"] = (
        df["guaranteed_compensation"]
        / df["team_total_guaranteed_compensation"]
    )

    df["total_contract_liability_proxy"] = (
        df["guaranteed_compensation"]
        * df["contract_years_remaining_proxy"]
    )

    df["expected_injury_exposure"] = (
        df["guaranteed_compensation"]
        * df["injury_risk_score"]
    )

    df["expected_performance_exposure"] = (
        df["guaranteed_compensation"]
        * df["performance_risk_score"]
    )

    df["total_expected_risk_exposure"] = (
        df["expected_injury_exposure"]
        + df["expected_performance_exposure"]
    )

    df["risk_adjusted_roster_value_proxy"] = (
        df["estimated_market_value_proxy"]
        - df["total_expected_risk_exposure"]
    )

    df["payroll_efficiency_ratio"] = (
        df["estimated_market_value_proxy"]
        / df["guaranteed_compensation"]
    )

    df["risk_adjusted_roi"] = (
        df["risk_adjusted_roster_value_proxy"]
        / df["guaranteed_compensation"]
    )

    df["risk_to_salary_ratio"] = (
        df["total_expected_risk_exposure"]
        / df["guaranteed_compensation"]
    )

    df["financial_risk_rating"] = df["risk_to_salary_ratio"].apply(
        classify_financial_risk
    )

    final_columns = [
        "player_id",
        "team_name",
        "player_name",
        "position",
        "position_group",
        "base_salary",
        "guaranteed_compensation",
        "roster_status_proxy",
        "contract_years_remaining_proxy",
        "estimated_market_value_proxy",
        "injury_risk_score",
        "performance_risk_score",
        "payroll_share",
        "total_contract_liability_proxy",
        "expected_injury_exposure",
        "expected_performance_exposure",
        "total_expected_risk_exposure",
        "risk_adjusted_roster_value_proxy",
        "payroll_efficiency_ratio",
        "risk_adjusted_roi",
        "risk_to_salary_ratio",
        "financial_risk_rating",
        "source_page",
    ]

    df = df[final_columns]

    df = df.sort_values(
        by=["team_name", "total_expected_risk_exposure"],
        ascending=[True, False],
    )

    validate_output(df)

    df.to_csv(OUTPUT_PATH, index=False)

    print("")
    print("PHASE 2 COMPLETE: REAL MLS RISK DATASET")
    print("---------------------------------------")
    print(f"Rows: {len(df)}")
    print(f"Teams: {df['team_name'].nunique()}")
    print(f"Output file: {OUTPUT_PATH}")
    print("")
    print("Top 10 player financial risk exposures:")
    print(
        df[
            [
                "team_name",
                "player_name",
                "position",
                "guaranteed_compensation",
                "total_expected_risk_exposure",
                "payroll_share",
            ]
        ]
        .sort_values(
            by="total_expected_risk_exposure",
            ascending=False,
        )
        .head(10)
        .to_string(index=False)
    )
    print("")
    print("Top 10 teams by expected risk exposure:")
    print(
        df.groupby("team_name")["total_expected_risk_exposure"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
        .to_string()
    )
    print("")


if __name__ == "__main__":
    main()