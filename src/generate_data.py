from pathlib import Path

import numpy as np
import pandas as pd


# ==========================
# CONFIGURACIÓN GENERAL
# ==========================

RANDOM_SEED = 42
N_LEADS = 1500

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = BASE_DIR / "data" / "raw"

RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

np.random.seed(RANDOM_SEED)


# ==========================
# FUNCIONES AUXILIARES
# ==========================

def sigmoid(x):
    """Transforma un valor numérico en una probabilidad entre 0 y 1."""
    return 1 / (1 + np.exp(-x))


def assign_risk_level(row):
    """
    Clasifica el nivel de riesgo del lead/inversor.
    Es una regla ficticia de negocio.
    """

    risk_score = 0

    if row["expected_return"] > 18:
        risk_score += 30

    if row["investment_experience_years"] < 2:
        risk_score += 25

    if row["available_capital"] < 10000:
        risk_score += 20

    if row["risk_tolerance_score"] > 75:
        risk_score += 20

    if row["investment_horizon_months"] < 12:
        risk_score += 15

    if row["previous_investments"] >= 5:
        risk_score -= 15

    if risk_score >= 60:
        return "High Risk"
    elif risk_score >= 30:
        return "Medium Risk"
    else:
        return "Low Risk"


def calculate_investment_probability(row):
    """
    Calcula una probabilidad ficticia de inversión.
    No es un modelo real, solo una simulación para generar datos.
    """

    score = -2.2

    score += 0.000025 * row["available_capital"]
    score += 0.12 * row["investment_experience_years"]
    score += 0.18 * row["previous_investments"]
    score += 0.035 * row["risk_tolerance_score"]
    score += 0.35 * row["meetings_attended"]
    score += 0.08 * row["emails_opened"]
    score += 0.05 * row["website_visits"]

    if row["pitch_deck_downloaded"] == 1:
        score += 1.1

    if row["days_since_first_contact"] > 90:
        score -= 0.8

    if row["expected_return"] > 22:
        score -= 0.5

    if row["risk_level"] == "High Risk":
        score -= 0.4
    elif row["risk_level"] == "Low Risk":
        score += 0.25

    return sigmoid(score)


# ==========================
# GENERACIÓN DE DATOS
# ==========================

def generate_investment_leads(n_leads: int) -> pd.DataFrame:
    """Genera un dataset ficticio de leads de inversión."""

    lead_ids = [f"LEAD_{i:05d}" for i in range(1, n_leads + 1)]

    countries = ["Spain", "Germany", "France", "Italy", "United Kingdom", "Netherlands"]
    sectors = ["Technology", "Healthcare", "Energy", "Real Estate", "Finance", "Retail"]
    investor_types = ["Individual", "Business Angel", "Family Office", "VC Analyst", "SME"]

    age = np.random.normal(loc=42, scale=11, size=n_leads).astype(int)
    age = np.clip(age, 21, 75)

    annual_income = np.random.normal(loc=75000, scale=35000, size=n_leads)
    annual_income = np.clip(annual_income, 18000, 300000).round(2)

    available_capital = annual_income * np.random.uniform(0.08, 0.65, size=n_leads)
    available_capital = np.clip(available_capital, 1000, 250000).round(2)

    investment_experience_years = np.random.poisson(lam=4, size=n_leads)
    investment_experience_years = np.clip(investment_experience_years, 0, 30)

    previous_investments = np.random.poisson(lam=3, size=n_leads)
    previous_investments = np.clip(previous_investments, 0, 25)

    risk_tolerance_score = np.random.randint(1, 101, size=n_leads)

    expected_return = np.random.normal(loc=13, scale=6, size=n_leads)
    expected_return = np.clip(expected_return, 2, 35).round(2)

    investment_horizon_months = np.random.choice(
        [6, 12, 18, 24, 36, 48, 60],
        size=n_leads,
        p=[0.08, 0.18, 0.16, 0.22, 0.18, 0.10, 0.08]
    )

    meetings_attended = np.random.poisson(lam=1.2, size=n_leads)
    meetings_attended = np.clip(meetings_attended, 0, 8)

    emails_opened = np.random.poisson(lam=5, size=n_leads)
    emails_opened = np.clip(emails_opened, 0, 25)

    website_visits = np.random.poisson(lam=6, size=n_leads)
    website_visits = np.clip(website_visits, 0, 35)

    pitch_deck_downloaded = np.random.choice(
        [1, 0],
        size=n_leads,
        p=[0.38, 0.62]
    )

    days_since_first_contact = np.random.randint(1, 181, size=n_leads)

    leads = pd.DataFrame({
        "lead_id": lead_ids,
        "age": age,
        "country": np.random.choice(countries, size=n_leads),
        "investor_type": np.random.choice(investor_types, size=n_leads),
        "annual_income": annual_income,
        "available_capital": available_capital,
        "investment_experience_years": investment_experience_years,
        "previous_investments": previous_investments,
        "risk_tolerance_score": risk_tolerance_score,
        "expected_return": expected_return,
        "investment_horizon_months": investment_horizon_months,
        "sector_interest": np.random.choice(sectors, size=n_leads),
        "meetings_attended": meetings_attended,
        "emails_opened": emails_opened,
        "website_visits": website_visits,
        "pitch_deck_downloaded": pitch_deck_downloaded,
        "days_since_first_contact": days_since_first_contact
    })

    leads["risk_level"] = leads.apply(assign_risk_level, axis=1)

    leads["investment_probability"] = leads.apply(
        calculate_investment_probability,
        axis=1
    )

    leads["invested"] = leads["investment_probability"].apply(
        lambda probability: np.random.choice([1, 0], p=[probability, 1 - probability])
    )

    leads["investment_probability"] = leads["investment_probability"].round(4)

    return leads


# ==========================
# FUNCIÓN PRINCIPAL
# ==========================

def main():
    print("Generating fictional investment lead dataset...")

    leads = generate_investment_leads(N_LEADS)

    output_path = RAW_DATA_DIR / "investment_leads.csv"
    leads.to_csv(output_path, index=False)

    print("Data generation completed.")
    print(f"Rows: {leads.shape[0]}")
    print(f"Columns: {leads.shape[1]}")
    print(f"Investment rate: {leads['invested'].mean():.2%}")
    print(f"File saved in: {output_path}")


if __name__ == "__main__":
    main()