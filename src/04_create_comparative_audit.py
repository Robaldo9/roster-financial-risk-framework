import pandas as pd


RISK_DATASET_PATH = "data/processed/real_mls_risk_dataset.csv"
TEAM_STRESS_SUMMARY_PATH = "reports/real_mls_team_stress_summary.csv"

COMPARATIVE_AUDIT_OUTPUT_PATH = "reports/real_mls_comparative_audit.csv"
TOP_PLAYER_RISK_OUTPUT_PATH = "reports/top_25_player_risk_exposures.csv"
PAYROLL_EFFICIENCY_OUTPUT_PATH = "reports/team_payroll_efficiency.csv"


def validate_inputs(roster, stress_summary):
    required_roster_columns = [
        "player_id",
        "team_name",
        "player_name",
        "position",
        "position_group",
        "guaranteed_compensation",
        "total_contract_liability_proxy",
        "expected_injury_exposure",
        "expected_performance_exposure",
        "total_expected_risk_exposure",
        "estimated_market_value_proxy",
        "risk_adjusted_roster_value_proxy",
        "payroll_share",
        "risk_to_salary_ratio",
        "financial_risk_rating",
    ]

    required_stress_columns = [
        "team_name",
        "team_payroll",
        "team_total_risk_exposure",
        "team_contract_liability",
        "average_dead_capital",
        "percentile_90_dead_capital",
        "percentile_95_dead_capital",
        "worst_case_dead_capital",
        "average_injured_players",
        "worst_case_injured_players",
        "average_dead_capital_to_payroll",
        "percentile_95_dead_capital_to_payroll",
        "risk_exposure_to_payroll",
        "contract_liability_to_payroll",
    ]

    missing_roster_columns = [
        column for column in required_roster_columns if column not in roster.columns
    ]

    missing_stress_columns = [
        column for column in required_stress_columns if column not in stress_summary.columns
    ]

    if missing_roster_columns:
        raise ValueError(f"Missing roster columns: {missing_roster_columns}")

    if missing_stress_columns:
        raise ValueError(f"Missing stress summary columns: {missing_stress_columns}")

    if roster["team_name"].nunique() != stress_summary["team_name"].nunique():
        raise ValueError(
            "Team count mismatch between roster dataset and stress summary."
        )


def build_team_base_audit(roster):
    team_audit = (
        roster.groupby("team_name")
        .agg(
            players_analyzed=("player_id", "count"),
            total_guaranteed_payroll=("guaranteed_compensation", "sum"),
            average_player_compensation=("guaranteed_compensation", "mean"),
            median_player_compensation=("guaranteed_compensation", "median"),
            total_contract_liability_proxy=("total_contract_liability_proxy", "sum"),
            total_expected_injury_exposure=("expected_injury_exposure", "sum"),
            total_expected_performance_exposure=("expected_performance_exposure", "sum"),
            total_expected_risk_exposure=("total_expected_risk_exposure", "sum"),
            total_estimated_market_value_proxy=("estimated_market_value_proxy", "sum"),
            total_risk_adjusted_roster_value_proxy=(
                "risk_adjusted_roster_value_proxy",
                "sum",
            ),
        )
        .reset_index()
    )

    team_audit["payroll_efficiency_ratio"] = (
        team_audit["total_estimated_market_value_proxy"]
        / team_audit["total_guaranteed_payroll"]
    )

    team_audit["risk_adjusted_roster_value_ratio"] = (
        team_audit["total_risk_adjusted_roster_value_proxy"]
        / team_audit["total_estimated_market_value_proxy"]
    )

    team_audit["risk_exposure_to_payroll"] = (
        team_audit["total_expected_risk_exposure"]
        / team_audit["total_guaranteed_payroll"]
    )

    team_audit["contract_liability_to_payroll"] = (
        team_audit["total_contract_liability_proxy"]
        / team_audit["total_guaranteed_payroll"]
    )

    team_audit["injury_exposure_to_payroll"] = (
        team_audit["total_expected_injury_exposure"]
        / team_audit["total_guaranteed_payroll"]
    )

    team_audit["performance_exposure_to_payroll"] = (
        team_audit["total_expected_performance_exposure"]
        / team_audit["total_guaranteed_payroll"]
    )

    return team_audit


def add_salary_concentration_metrics(roster, team_audit):
    concentration_rows = []

    for team_name, team_roster in roster.groupby("team_name"):
        team_roster = team_roster.sort_values(
            by="guaranteed_compensation",
            ascending=False,
        )

        team_payroll = team_roster["guaranteed_compensation"].sum()
        team_total_risk_exposure = team_roster["total_expected_risk_exposure"].sum()

        top_1_payroll_share = (
            team_roster.head(1)["guaranteed_compensation"].sum() / team_payroll
        )

        top_3_payroll_share = (
            team_roster.head(3)["guaranteed_compensation"].sum() / team_payroll
        )

        top_5_payroll_share = (
            team_roster.head(5)["guaranteed_compensation"].sum() / team_payroll
        )

        top_3_risk_exposure_share = (
            team_roster.head(3)["total_expected_risk_exposure"].sum()
            / team_total_risk_exposure
        )

        top_paid_player = team_roster.iloc[0]["player_name"]
        top_paid_player_compensation = team_roster.iloc[0][
            "guaranteed_compensation"
        ]

        concentration_rows.append(
            {
                "team_name": team_name,
                "top_1_payroll_share": top_1_payroll_share,
                "top_3_payroll_share": top_3_payroll_share,
                "top_5_payroll_share": top_5_payroll_share,
                "top_3_risk_exposure_share": top_3_risk_exposure_share,
                "top_paid_player": top_paid_player,
                "top_paid_player_compensation": top_paid_player_compensation,
            }
        )

    concentration_df = pd.DataFrame(concentration_rows)

    team_audit = team_audit.merge(
        concentration_df,
        on="team_name",
        how="left",
    )

    return team_audit


def add_monte_carlo_metrics(team_audit, stress_summary):
    selected_columns = [
        "team_name",
        "average_dead_capital",
        "percentile_75_dead_capital",
        "percentile_90_dead_capital",
        "percentile_95_dead_capital",
        "worst_case_dead_capital",
        "average_injured_players",
        "percentile_95_injured_players",
        "worst_case_injured_players",
        "average_dead_capital_to_payroll",
        "percentile_95_dead_capital_to_payroll",
        "worst_case_dead_capital_to_payroll",
    ]

    team_audit = team_audit.merge(
        stress_summary[selected_columns],
        on="team_name",
        how="left",
    )

    return team_audit


def add_rankings(team_audit):
    team_audit["payroll_rank"] = team_audit["total_guaranteed_payroll"].rank(
        ascending=False,
        method="dense",
    )

    team_audit["expected_risk_exposure_rank"] = team_audit[
        "total_expected_risk_exposure"
    ].rank(
        ascending=False,
        method="dense",
    )

    team_audit["downside_risk_rank"] = team_audit[
        "percentile_95_dead_capital_to_payroll"
    ].rank(
        ascending=False,
        method="dense",
    )

    team_audit["payroll_efficiency_rank"] = team_audit[
        "payroll_efficiency_ratio"
    ].rank(
        ascending=False,
        method="dense",
    )

    team_audit["salary_concentration_rank"] = team_audit[
        "top_3_payroll_share"
    ].rank(
        ascending=False,
        method="dense",
    )

    return team_audit


def add_executive_risk_score(team_audit):
    team_audit["executive_risk_score"] = (
        team_audit["percentile_95_dead_capital_to_payroll"] * 0.40
        + team_audit["top_3_payroll_share"] * 0.35
        + team_audit["risk_exposure_to_payroll"] * 0.25
    )

    team_audit["executive_risk_rating"] = team_audit[
        "executive_risk_score"
    ].apply(classify_executive_risk)

    return team_audit


def classify_executive_risk(score):
    if score >= 0.42:
        return "High Executive Risk"

    if score >= 0.32:
        return "Moderate Executive Risk"

    return "Controlled Executive Risk"


def build_top_player_risk_table(roster):
    top_players = roster.sort_values(
        by="total_expected_risk_exposure",
        ascending=False,
    ).head(25)

    columns = [
        "team_name",
        "player_name",
        "position",
        "position_group",
        "guaranteed_compensation",
        "payroll_share",
        "injury_risk_score",
        "performance_risk_score",
        "expected_injury_exposure",
        "expected_performance_exposure",
        "total_expected_risk_exposure",
        "risk_to_salary_ratio",
        "financial_risk_rating",
    ]

    return top_players[columns]


def build_payroll_efficiency_table(team_audit):
    columns = [
        "team_name",
        "players_analyzed",
        "total_guaranteed_payroll",
        "total_estimated_market_value_proxy",
        "total_risk_adjusted_roster_value_proxy",
        "payroll_efficiency_ratio",
        "risk_adjusted_roster_value_ratio",
        "risk_exposure_to_payroll",
        "contract_liability_to_payroll",
        "top_3_payroll_share",
        "percentile_95_dead_capital_to_payroll",
        "executive_risk_score",
        "executive_risk_rating",
    ]

    payroll_efficiency = team_audit[columns].sort_values(
        by="payroll_efficiency_ratio",
        ascending=False,
    )

    return payroll_efficiency


def validate_outputs(team_audit, top_player_risk, payroll_efficiency):
    if team_audit.empty:
        raise ValueError("Comparative audit is empty.")

    if top_player_risk.empty:
        raise ValueError("Top player risk table is empty.")

    if payroll_efficiency.empty:
        raise ValueError("Payroll efficiency table is empty.")

    if team_audit["team_name"].nunique() < 30:
        raise ValueError("Comparative audit contains too few teams.")

    if team_audit["executive_risk_score"].isna().any():
        raise ValueError("Executive risk score contains missing values.")


def main():
    roster = pd.read_csv(RISK_DATASET_PATH)
    stress_summary = pd.read_csv(TEAM_STRESS_SUMMARY_PATH)

    validate_inputs(roster, stress_summary)

    team_audit = build_team_base_audit(roster)

    team_audit = add_salary_concentration_metrics(
        roster=roster,
        team_audit=team_audit,
    )

    team_audit = add_monte_carlo_metrics(
        team_audit=team_audit,
        stress_summary=stress_summary,
    )

    team_audit = add_rankings(team_audit)

    team_audit = add_executive_risk_score(team_audit)

    team_audit = team_audit.sort_values(
        by="executive_risk_score",
        ascending=False,
    )

    top_player_risk = build_top_player_risk_table(roster)

    payroll_efficiency = build_payroll_efficiency_table(team_audit)

    validate_outputs(
        team_audit=team_audit,
        top_player_risk=top_player_risk,
        payroll_efficiency=payroll_efficiency,
    )

    team_audit.to_csv(COMPARATIVE_AUDIT_OUTPUT_PATH, index=False)
    top_player_risk.to_csv(TOP_PLAYER_RISK_OUTPUT_PATH, index=False)
    payroll_efficiency.to_csv(PAYROLL_EFFICIENCY_OUTPUT_PATH, index=False)

    print("")
    print("PHASE 4 COMPLETE: COMPARATIVE AUDIT")
    print("-----------------------------------")
    print(f"Teams audited: {team_audit['team_name'].nunique()}")
    print(f"Output file 1: {COMPARATIVE_AUDIT_OUTPUT_PATH}")
    print(f"Output file 2: {TOP_PLAYER_RISK_OUTPUT_PATH}")
    print(f"Output file 3: {PAYROLL_EFFICIENCY_OUTPUT_PATH}")
    print("")
    print("Top 10 teams by executive risk score:")
    print(
        team_audit[
            [
                "team_name",
                "total_guaranteed_payroll",
                "top_3_payroll_share",
                "risk_exposure_to_payroll",
                "percentile_95_dead_capital_to_payroll",
                "executive_risk_score",
                "executive_risk_rating",
            ]
        ]
        .head(10)
        .to_string(index=False)
    )
    print("")
    print("Top 10 player financial risk exposures:")
    print(
        top_player_risk[
            [
                "team_name",
                "player_name",
                "position",
                "guaranteed_compensation",
                "total_expected_risk_exposure",
            ]
        ]
        .head(10)
        .to_string(index=False)
    )
    print("")


if __name__ == "__main__":
    main()