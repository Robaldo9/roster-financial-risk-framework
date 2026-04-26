# Roster Financial Engineering & Risk Mitigation Framework

## Applied MLS Case Study using MLSPA 2025 Fall Salary Data

This project is a Python-based financial risk framework that evaluates MLS rosters as portfolios of high-value human assets.

The model uses real salary data from the MLSPA 2025 Fall Salary Release to analyze payroll exposure, salary concentration, player-level financial risk, and downside dead capital exposure across MLS clubs.

The final output is an executive dashboard that compares clubs by roster financial risk, payroll concentration, player-level exposure, and Monte Carlo downside simulation.

---

## Business Problem

Professional soccer clubs commit millions of dollars to player salaries, but injuries, performance decline, and salary concentration can convert payroll into dead capital.

Traditional roster analysis often focuses on sporting performance. This project focuses on the financial risk behind roster construction.

The core question is:

> Which MLS clubs carry the highest financial exposure under salary concentration and injury-driven downside risk?

---

## Data Source

The project uses the MLSPA 2025 Fall Salary Release.

The raw PDF includes:

- Player first name
- Player last name
- Team name
- Position
- PA base salary
- Guaranteed compensation

Guaranteed compensation is used as a proxy for economic payroll exposure.

---

## Methodology

The project follows a five-step pipeline:

1. Extract player salary data from the MLSPA PDF.
2. Build a risk-ready roster dataset.
3. Run Monte Carlo simulations for injury-driven dead capital exposure.
4. Create a comparative club audit.
5. Generate an executive HTML dashboard.

---

## Key Model Assumptions

The following variables are modeled assumptions:

- Injury risk score
- Performance risk score
- Contract years remaining proxy
- Estimated market value proxy
- Risk-adjusted roster value proxy

These are not official MLS values.

The model does not claim to replicate:

- Official MLS budget charges
- DP, TAM, GAM, U22, or Homegrown accounting
- Private medical data
- Insurance coverage
- Internal club valuations
- Internal roster decision-making

---

## Core Metrics

### Total Guaranteed Payroll

Total guaranteed compensation committed to a club roster.

### Top 3 Payroll Share

Percentage of total payroll concentrated in the three highest-paid players.

### Expected Injury Exposure

Estimated salary exposure tied to modeled injury risk.

### Expected Performance Exposure

Estimated salary exposure tied to modeled performance volatility.

### Total Expected Risk Exposure

Combined expected injury and performance exposure.

### Payroll Efficiency Ratio

Estimated market value proxy divided by guaranteed compensation.

### 95th Percentile Dead Capital

A severe but plausible downside threshold from the Monte Carlo simulation.

### Executive Risk Score

A composite score designed to rank clubs by executive-level financial risk.

Formula:

```text
Executive Risk Score =
40% × 95th Percentile Dead Capital to Payroll
+ 35% × Top 3 Payroll Share
+ 25% × Risk Exposure to Payroll