import numpy as np
import pandas as pd


INPUT_PATH = "data/processed/real_mls_risk_dataset.csv"

MONTE_CARLO_OUTPUT_PATH = "reports/real_mls_team_monte_carlo_results.csv"
SUMMARY_OUTPUT_PATH = "reports/real_mls_team_stress_summary.csv"

SEASON_LENGTH_MONTHS = 10
MONTE_CARLO_RUNS = 1000
RANDOM_SEED = 42


def validate_input(df):
    required_columns = [
        "team_name",
        "player_name",
        "guaranteed_compensation",
        "injury_risk_score",
        "total_expected_risk_exposure",
        "total_contract_liability_proxy",
    ]

    missing_columns = [
        column for column in required_columns if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    if df.empty:
        raise ValueError("Input risk dataset is empty.")

    if df["team_name"].nunique() < 30:
        raise ValueError("Too few teams. Risk dataset may be incomplete.")

    if len(df) < 900:
        raise ValueError("Too few players. Risk dataset may be incomplete.")


def simulate_single_team_season(team_roster):
    total_dead_capital = 0.0
    injured_players = 0

    for _, player in team_roster.iterrows():
        injury_happens = np.random.random() < player["injury_risk_score"]

        if injury_happens:
            months_missed = np.random.randint(1, 7)

            monthly_salary_cost = (
                player["guaranteed_compensation"] / SEASON_LENGTH_MONTHS
            )

            dead_salary_cost = monthly_salary_cost * months_missed

            total_dead_capital += dead_salary_cost
            injured_players += 1

    return total_dead_capital, injured_players


def run_team_simulations(team_name, team_roster):
    results = []

    team_payroll = team_roster["guaranteed_compensation"].sum()
    team_total_risk_exposure = team_roster["total_expected_risk_exposure"].sum()
    team_contract_liability = team_roster["total_contract_liability_proxy"].sum()

    for simulation_id in range(1, MONTE_CARLO_RUNS + 1):
        dead_capital, injured_players = simulate_single_team_season(team_roster)

        dead_capital_to_payroll = dead_capital / team_payroll

        results.append(
            {
                "team_name": team_name,
                "simulation_id": simulation_id,
                "team_payroll": team_payroll,
                "team_total_risk_exposure": team_total_risk_exposure,
                "team_contract_liability": team_contract_liability,
                "dead_capital": dead_capital,
                "dead_capital_to_payroll": dead_capital_to_payroll,
                "injured_players": injured_players,
            }
        )

    return results


def build_team_summary(monte_carlo_results):
    summary = (
        monte_carlo_results.groupby("team_name")
        .agg(
            team_payroll=("team_payroll", "first"),
            team_total_risk_exposure=("team_total_risk_exposure", "first"),
            team_contract_liability=("team_contract_liability", "first"),
            average_dead_capital=("dead_capital", "mean"),
            median_dead_capital=("dead_capital", "median"),
            percentile_75_dead_capital=("dead_capital", lambda x: x.quantile(0.75)),
            percentile_90_dead_capital=("dead_capital", lambda x: x.quantile(0.90)),
            percentile_95_dead_capital=("dead_capital", lambda x: x.quantile(0.95)),
            worst_case_dead_capital=("dead_capital", "max"),
            average_injured_players=("injured_players", "mean"),
            percentile_95_injured_players=("injured_players", lambda x: x.quantile(0.95)),
            worst_case_injured_players=("injured_players", "max"),
        )
        .reset_index()
    )

    summary["average_dead_capital_to_payroll"] = (
        summary["average_dead_capital"] / summary["team_payroll"]
    )

    summary["percentile_95_dead_capital_to_payroll"] = (
        summary["percentile_95_dead_capital"] / summary["team_payroll"]
    )

    summary["worst_case_dead_capital_to_payroll"] = (
        summary["worst_case_dead_capital"] / summary["team_payroll"]
    )

    summary["risk_exposure_to_payroll"] = (
        summary["team_total_risk_exposure"] / summary["team_payroll"]
    )

    summary["contract_liability_to_payroll"] = (
        summary["team_contract_liability"] / summary["team_payroll"]
    )

    summary = summary.sort_values(
        by="percentile_95_dead_capital_to_payroll",
        ascending=False,
    )

    return summary


def validate_output(monte_carlo_results, team_summary):
    if monte_carlo_results.empty:
        raise ValueError("Monte Carlo results are empty.")

    if team_summary.empty:
        raise ValueError("Team stress summary is empty.")

    expected_rows_minimum = 30 * MONTE_CARLO_RUNS

    if len(monte_carlo_results) < expected_rows_minimum:
        raise ValueError(
            f"Monte Carlo results contain too few rows: {len(monte_carlo_results)}"
        )

    if team_summary["team_name"].nunique() < 30:
        raise ValueError("Team summary contains too few teams.")

    if team_summary["percentile_95_dead_capital"].isna().any():
        raise ValueError("Percentile 95 dead capital contains missing values.")


def main():
    np.random.seed(RANDOM_SEED)

    roster = pd.read_csv(INPUT_PATH)

    validate_input(roster)

    all_results = []

    for team_name, team_roster in roster.groupby("team_name"):
        team_results = run_team_simulations(
            team_name=team_name,
            team_roster=team_roster,
        )

        all_results.extend(team_results)

    monte_carlo_results = pd.DataFrame(all_results)

    team_summary = build_team_summary(monte_carlo_results)

    validate_output(monte_carlo_results, team_summary)

    monte_carlo_results.to_csv(MONTE_CARLO_OUTPUT_PATH, index=False)
    team_summary.to_csv(SUMMARY_OUTPUT_PATH, index=False)

    print("")
    print("PHASE 3 COMPLETE: MONTE CARLO STRESS TEST")
    print("-----------------------------------------")
    print(f"Teams simulated: {team_summary['team_name'].nunique()}")
    print(f"Simulations per team: {MONTE_CARLO_RUNS}")
    print(f"Monte Carlo rows: {len(monte_carlo_results)}")
    print(f"Output file 1: {MONTE_CARLO_OUTPUT_PATH}")
    print(f"Output file 2: {SUMMARY_OUTPUT_PATH}")
    print("")
    print("Top 10 teams by 95th percentile dead capital to payroll:")
    print(
        team_summary[
            [
                "team_name",
                "team_payroll",
                "percentile_95_dead_capital",
                "percentile_95_dead_capital_to_payroll",
                "average_injured_players",
            ]
        ]
        .head(10)
        .to_string(index=False)
    )
    print("")


if __name__ == "__main__":
    main()