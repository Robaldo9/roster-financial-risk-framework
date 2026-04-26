from pathlib import Path

import pandas as pd
import plotly.graph_objects as go


COMPARATIVE_AUDIT_PATH = Path("reports/real_mls_comparative_audit.csv")
TOP_PLAYER_RISK_PATH = Path("reports/top_25_player_risk_exposures.csv")
MONTE_CARLO_PATH = Path("reports/real_mls_team_monte_carlo_results.csv")

OUTPUT_FOLDER = Path("reports/final_dashboard")
DASHBOARD_OUTPUT_PATH = OUTPUT_FOLDER / "MLS_Roster_Financial_Risk_Dashboard.html"
SUMMARY_OUTPUT_PATH = OUTPUT_FOLDER / "dashboard_data_summary.csv"
METHODOLOGY_OUTPUT_PATH = OUTPUT_FOLDER / "dashboard_methodology.txt"


RISK_COLOR_MAP = {
    "High Executive Risk": "#DC2626",
    "Moderate Executive Risk": "#F59E0B",
    "Controlled Executive Risk": "#059669",
    "High Risk": "#DC2626",
    "Medium Risk": "#F59E0B",
    "Low Risk": "#059669",
}


TEAM_COLORS = [
    "#2563EB",
    "#DC2626",
    "#059669",
    "#F59E0B",
    "#7C3AED",
    "#0891B2",
]


DEAD_CAPITAL_BANDS = [
    "0-1M",
    "1-2M",
    "2-3M",
    "3-5M",
    "5-10M",
    "10-20M",
    "20M+",
]


def money_millions(value):
    return f"${value / 1_000_000:,.1f}M"


def validate_inputs(comparative_audit, top_players, monte_carlo):
    required_audit_columns = [
        "team_name",
        "total_guaranteed_payroll",
        "top_3_payroll_share",
        "risk_exposure_to_payroll",
        "percentile_95_dead_capital_to_payroll",
        "percentile_95_dead_capital",
        "payroll_efficiency_ratio",
        "executive_risk_score",
        "executive_risk_rating",
    ]

    required_player_columns = [
        "team_name",
        "player_name",
        "position",
        "guaranteed_compensation",
        "total_expected_risk_exposure",
        "financial_risk_rating",
    ]

    required_monte_carlo_columns = [
        "team_name",
        "simulation_id",
        "dead_capital",
        "dead_capital_to_payroll",
    ]

    for column in required_audit_columns:
        if column not in comparative_audit.columns:
            raise ValueError(f"Missing comparative audit column: {column}")

    for column in required_player_columns:
        if column not in top_players.columns:
            raise ValueError(f"Missing top player column: {column}")

    for column in required_monte_carlo_columns:
        if column not in monte_carlo.columns:
            raise ValueError(f"Missing Monte Carlo column: {column}")

    if comparative_audit["team_name"].nunique() != 30:
        raise ValueError("Dashboard expects exactly 30 MLS clubs after filtering.")

    if top_players.empty:
        raise ValueError("Top player risk file is empty.")

    if monte_carlo.empty:
        raise ValueError("Monte Carlo file is empty.")


def assign_dead_capital_band(dead_capital):
    dead_capital_millions = dead_capital / 1_000_000

    if dead_capital_millions < 1:
        return "0-1M"
    if dead_capital_millions < 2:
        return "1-2M"
    if dead_capital_millions < 3:
        return "2-3M"
    if dead_capital_millions < 5:
        return "3-5M"
    if dead_capital_millions < 10:
        return "5-10M"
    if dead_capital_millions < 20:
        return "10-20M"

    return "20M+"


def build_kpi_summary(comparative_audit, top_players):
    sorted_audit = comparative_audit.sort_values(
        by="executive_risk_score",
        ascending=False,
    )

    highest_risk_team = sorted_audit.iloc[0]

    highest_payroll_team = comparative_audit.sort_values(
        by="total_guaranteed_payroll",
        ascending=False,
    ).iloc[0]

    top_risk_player = top_players.sort_values(
        by="total_expected_risk_exposure",
        ascending=False,
    ).iloc[0]

    summary = {
        "clubs_analyzed": comparative_audit["team_name"].nunique(),
        "total_payroll": comparative_audit["total_guaranteed_payroll"].sum(),
        "highest_risk_team": highest_risk_team["team_name"],
        "highest_risk_score": highest_risk_team["executive_risk_score"],
        "highest_payroll_team": highest_payroll_team["team_name"],
        "highest_payroll": highest_payroll_team["total_guaranteed_payroll"],
        "top_risk_player": top_risk_player["player_name"],
        "top_risk_player_team": top_risk_player["team_name"],
        "top_player_exposure": top_risk_player["total_expected_risk_exposure"],
        "highest_p95_dead_capital": highest_risk_team[
            "percentile_95_dead_capital"
        ],
    }

    return summary


def create_executive_risk_chart(comparative_audit):
    chart_df = (
        comparative_audit.sort_values(
            by="executive_risk_score",
            ascending=False,
        )
        .head(15)
        .sort_values(
            by="executive_risk_score",
            ascending=True,
        )
    )

    colors = [
        RISK_COLOR_MAP.get(rating, "#64748B")
        for rating in chart_df["executive_risk_rating"]
    ]

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=chart_df["executive_risk_score"],
            y=chart_df["team_name"],
            orientation="h",
            marker=dict(color=colors),
            text=chart_df["executive_risk_score"].round(3),
            textposition="inside",
            insidetextanchor="end",
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Executive Risk Score: %{x:.3f}<br>"
                "<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title="Executive Risk Score by MLS Club",
        height=430,
        margin=dict(l=140, r=70, t=60, b=50),
        xaxis_title="Executive Risk Score",
        yaxis_title="",
        template="plotly_white",
        showlegend=False,
        font=dict(family="Arial", size=12, color="#1E3A5F"),
    )

    fig.update_xaxes(showgrid=True, gridcolor="#E5E7EB")
    fig.update_yaxes(showgrid=False)

    return fig


def create_payroll_vs_downside_chart(comparative_audit):
    chart_df = comparative_audit.copy()

    fig = go.Figure()

    for rating, group in chart_df.groupby("executive_risk_rating"):
        fig.add_trace(
            go.Scatter(
                x=group["total_guaranteed_payroll"] / 1_000_000,
                y=group["percentile_95_dead_capital"] / 1_000_000,
                mode="markers",
                name=rating,
                text=group["team_name"],
                marker=dict(
                    size=group["top_3_payroll_share"] * 55,
                    color=RISK_COLOR_MAP.get(rating, "#64748B"),
                    opacity=0.78,
                    line=dict(width=1, color="#111827"),
                ),
                hovertemplate=(
                    "<b>%{text}</b><br>"
                    "Payroll: $%{x:.1f}M<br>"
                    "95th Percentile Dead Capital: $%{y:.1f}M<br>"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title="Payroll Size vs Downside Dead Capital Risk",
        height=430,
        margin=dict(l=70, r=40, t=60, b=60),
        xaxis_title="Payroll ($M)",
        yaxis_title="95th Percentile Dead Capital ($M)",
        template="plotly_white",
        font=dict(family="Arial", size=12, color="#1E3A5F"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.30,
            xanchor="center",
            x=0.5,
        ),
    )

    fig.update_xaxes(showgrid=True, gridcolor="#E5E7EB")
    fig.update_yaxes(showgrid=True, gridcolor="#E5E7EB")

    return fig


def create_top_player_risk_chart(top_players):
    chart_df = (
        top_players.sort_values(
            by="total_expected_risk_exposure",
            ascending=False,
        )
        .head(10)
        .copy()
    )

    chart_df["player_label"] = (
        chart_df["player_name"]
        + " | "
        + chart_df["team_name"]
    )

    chart_df = chart_df.sort_values(
        by="total_expected_risk_exposure",
        ascending=True,
    )

    colors = [
        RISK_COLOR_MAP.get(rating, "#64748B")
        for rating in chart_df["financial_risk_rating"]
    ]

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=chart_df["total_expected_risk_exposure"] / 1_000_000,
            y=chart_df["player_label"],
            orientation="h",
            marker=dict(color=colors),
            text=[
                f"${value / 1_000_000:.2f}M"
                for value in chart_df["total_expected_risk_exposure"]
            ],
            textposition="inside",
            insidetextanchor="end",
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Expected Risk Exposure: $%{x:.2f}M<br>"
                "<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title="Top 10 Player Financial Risk Exposures",
        height=430,
        margin=dict(l=210, r=70, t=60, b=50),
        xaxis_title="Expected Risk Exposure ($M)",
        yaxis_title="",
        template="plotly_white",
        showlegend=False,
        font=dict(family="Arial", size=12, color="#1E3A5F"),
    )

    fig.update_xaxes(showgrid=True, gridcolor="#E5E7EB")
    fig.update_yaxes(showgrid=False)

    return fig


def create_monte_carlo_distribution_chart(comparative_audit, monte_carlo):
    focus_teams = (
        comparative_audit.sort_values(
            by="executive_risk_score",
            ascending=False,
        )
        .head(5)["team_name"]
        .tolist()
    )

    mc = monte_carlo[monte_carlo["team_name"].isin(focus_teams)].copy()

    mc["dead_capital_band"] = mc["dead_capital"].apply(assign_dead_capital_band)

    distribution = (
        mc.groupby(["team_name", "dead_capital_band"])
        .agg(simulation_count=("simulation_id", "count"))
        .reset_index()
    )

    total_simulations = (
        mc.groupby("team_name")
        .agg(total_simulations=("simulation_id", "count"))
        .reset_index()
    )

    distribution = distribution.merge(
        total_simulations,
        on="team_name",
        how="left",
    )

    distribution["simulation_share_pct"] = (
        distribution["simulation_count"]
        / distribution["total_simulations"]
        * 100
    )

    band_rank = {
        band: index
        for index, band in enumerate(DEAD_CAPITAL_BANDS, start=1)
    }

    distribution["band_rank"] = distribution["dead_capital_band"].map(band_rank)

    all_rows = []

    for team in focus_teams:
        for band in DEAD_CAPITAL_BANDS:
            existing = distribution[
                (distribution["team_name"] == team)
                & (distribution["dead_capital_band"] == band)
            ]

            if existing.empty:
                all_rows.append(
                    {
                        "team_name": team,
                        "dead_capital_band": band,
                        "band_rank": band_rank[band],
                        "simulation_count": 0,
                        "simulation_share_pct": 0.0,
                    }
                )
            else:
                all_rows.append(existing.iloc[0].to_dict())

    distribution = pd.DataFrame(all_rows)

    distribution = distribution.sort_values(
        by=["band_rank", "team_name"],
        ascending=[True, True],
    )

    fig = go.Figure()

    color_map = {
        team: TEAM_COLORS[index % len(TEAM_COLORS)]
        for index, team in enumerate(focus_teams)
    }

    for team in focus_teams:
        group = distribution[distribution["team_name"] == team]

        fig.add_trace(
            go.Bar(
                x=group["dead_capital_band"],
                y=group["simulation_share_pct"],
                name=team,
                marker=dict(color=color_map[team]),
                hovertemplate=(
                    f"<b>{team}</b><br>"
                    "Dead Capital Band: %{x}<br>"
                    "Share of Simulations: %{y:.1f}%<br>"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title="Monte Carlo Dead Capital Distribution: Top 5 Risk Teams",
        height=430,
        margin=dict(l=70, r=30, t=60, b=80),
        xaxis_title="Dead Capital Band",
        yaxis_title="Share of Simulated Seasons (%)",
        template="plotly_white",
        barmode="group",
        font=dict(family="Arial", size=12, color="#1E3A5F"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.35,
            xanchor="center",
            x=0.5,
        ),
    )

    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=True, gridcolor="#E5E7EB")

    return fig


def write_methodology_file():
    methodology = (
        "Source: MLSPA 2025 Fall Salary Release.\n"
        "Guaranteed compensation is used as a proxy for economic payroll exposure.\n"
        "Injury risk, performance risk, contract years remaining, and estimated market value are modeled assumptions.\n"
        "The model does not claim to replicate official MLS budget charges, DP/TAM/GAM accounting, private medical data, insurance terms, or internal club valuations.\n"
        "Monte Carlo simulation runs 1,000 season scenarios per club to estimate injury-driven dead capital exposure.\n"
    )

    METHODOLOGY_OUTPUT_PATH.write_text(methodology, encoding="utf-8")


def build_html_dashboard(
    summary,
    executive_fig,
    payroll_fig,
    player_fig,
    monte_carlo_fig,
):
    executive_html = executive_fig.to_html(
        full_html=False,
        include_plotlyjs="cdn",
        config={"displayModeBar": False},
    )

    payroll_html = payroll_fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        config={"displayModeBar": False},
    )

    player_html = player_fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        config={"displayModeBar": False},
    )

    monte_carlo_html = monte_carlo_fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        config={"displayModeBar": False},
    )

    html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>MLS Roster Financial Risk Dashboard</title>
    <style>
        body {{
            margin: 0;
            padding: 0;
            background: #F3F4F6;
            font-family: Arial, Helvetica, sans-serif;
            color: #111827;
        }}

        .page {{
            max-width: 1500px;
            margin: 0 auto;
            padding: 32px;
        }}

        .hero {{
            background: #0F172A;
            color: white;
            padding: 28px 32px;
            border-radius: 18px;
            margin-bottom: 24px;
        }}

        .hero h1 {{
            margin: 0;
            font-size: 34px;
            letter-spacing: -0.5px;
        }}

        .hero p {{
            margin: 10px 0 0 0;
            max-width: 1100px;
            line-height: 1.5;
            color: #CBD5E1;
            font-size: 15px;
        }}

        .kpi-grid {{
            display: grid;
            grid-template-columns: repeat(5, 1fr);
            gap: 16px;
            margin-bottom: 24px;
        }}

        .kpi-card {{
            background: white;
            border-radius: 16px;
            padding: 18px;
            box-shadow: 0 8px 20px rgba(15, 23, 42, 0.08);
            border: 1px solid #E5E7EB;
        }}

        .kpi-label {{
            font-size: 12px;
            color: #6B7280;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 10px;
        }}

        .kpi-value {{
            font-size: 22px;
            font-weight: 800;
            color: #111827;
            line-height: 1.2;
        }}

        .grid {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 22px;
        }}

        .chart-card {{
            background: white;
            border-radius: 18px;
            padding: 16px;
            box-shadow: 0 8px 20px rgba(15, 23, 42, 0.08);
            border: 1px solid #E5E7EB;
            overflow: hidden;
        }}

        .methodology {{
            margin-top: 24px;
            background: white;
            border-radius: 16px;
            padding: 18px 22px;
            font-size: 12px;
            color: #4B5563;
            line-height: 1.5;
            border: 1px solid #E5E7EB;
        }}

        .methodology strong {{
            color: #111827;
        }}

        @media (max-width: 1100px) {{
            .kpi-grid {{
                grid-template-columns: repeat(2, 1fr);
            }}

            .grid {{
                grid-template-columns: 1fr;
            }}
        }}
    </style>
</head>
<body>
    <div class="page">
        <section class="hero">
            <h1>MLS Roster Financial Risk Dashboard</h1>
            <p>
                A Python-based financial risk model using MLSPA 2025 Fall salary data to evaluate payroll exposure,
                salary concentration, player-level risk, and injury-driven downside roster risk across MLS clubs.
            </p>
        </section>

        <section class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">Clubs Analyzed</div>
                <div class="kpi-value">{summary["clubs_analyzed"]}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Total Payroll</div>
                <div class="kpi-value">{money_millions(summary["total_payroll"])}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Highest Risk Team</div>
                <div class="kpi-value">{summary["highest_risk_team"]}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Top Player Exposure</div>
                <div class="kpi-value">{summary["top_risk_player"]}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Top Player Risk</div>
                <div class="kpi-value">{money_millions(summary["top_player_exposure"])}</div>
            </div>
        </section>

        <section class="grid">
            <div class="chart-card">{executive_html}</div>
            <div class="chart-card">{payroll_html}</div>
            <div class="chart-card">{player_html}</div>
            <div class="chart-card">{monte_carlo_html}</div>
        </section>

        <section class="methodology">
            <strong>Methodology Note:</strong>
            Source: MLSPA 2025 Fall Salary Release. Guaranteed compensation is used as a proxy for payroll exposure.
            Injury risk, performance risk, contract years, and market value are modeled assumptions.
            This model does not replicate official MLS budget charges, DP/TAM/GAM accounting, private medical data,
            insurance terms, or internal club valuations. Monte Carlo simulation runs 1,000 season scenarios per club
            to estimate injury-driven dead capital exposure.
        </section>
    </div>
</body>
</html>
"""

    DASHBOARD_OUTPUT_PATH.write_text(html, encoding="utf-8")


def main():
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    comparative_audit = pd.read_csv(COMPARATIVE_AUDIT_PATH)
    top_players = pd.read_csv(TOP_PLAYER_RISK_PATH)
    monte_carlo = pd.read_csv(MONTE_CARLO_PATH)

    validate_inputs(
        comparative_audit=comparative_audit,
        top_players=top_players,
        monte_carlo=monte_carlo,
    )

    summary = build_kpi_summary(
        comparative_audit=comparative_audit,
        top_players=top_players,
    )

    summary_df = pd.DataFrame([summary])
    summary_df.to_csv(SUMMARY_OUTPUT_PATH, index=False)

    executive_fig = create_executive_risk_chart(comparative_audit)
    payroll_fig = create_payroll_vs_downside_chart(comparative_audit)
    player_fig = create_top_player_risk_chart(top_players)
    monte_carlo_fig = create_monte_carlo_distribution_chart(
        comparative_audit=comparative_audit,
        monte_carlo=monte_carlo,
    )

    build_html_dashboard(
        summary=summary,
        executive_fig=executive_fig,
        payroll_fig=payroll_fig,
        player_fig=player_fig,
        monte_carlo_fig=monte_carlo_fig,
    )

    write_methodology_file()

    print("")
    print("PHASE 5 COMPLETE: FINAL HTML DASHBOARD")
    print("--------------------------------------")
    print(f"Dashboard file: {DASHBOARD_OUTPUT_PATH}")
    print(f"Summary file: {SUMMARY_OUTPUT_PATH}")
    print(f"Methodology file: {METHODOLOGY_OUTPUT_PATH}")
    print("")
    print("Open the dashboard with:")
    print(f"open {DASHBOARD_OUTPUT_PATH}")
    print("")


if __name__ == "__main__":
    main()