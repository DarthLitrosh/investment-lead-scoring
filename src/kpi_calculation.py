from pathlib import Path

import pandas as pd


# ==========================
# CONFIGURACIÓN DE RUTAS
# ==========================

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"
REPORTS_DIR = BASE_DIR / "reports"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================
# CARGA DE DATOS
# ==========================

def load_dataset() -> pd.DataFrame:
    """Carga el dataset limpio de leads de inversión."""

    file_path = PROCESSED_DATA_DIR / "investment_leads_clean.csv"

    if not file_path.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo {file_path}. "
            "Ejecuta primero src/clean_data.py."
        )

    return pd.read_csv(file_path)


# ==========================
# KPIS GENERALES
# ==========================

def calculate_general_kpis(dataset: pd.DataFrame) -> pd.DataFrame:
    """Calcula KPIs generales de negocio."""

    total_leads = dataset["lead_id"].nunique()
    invested_leads = dataset[dataset["invested"] == 1]["lead_id"].nunique()
    conversion_rate = invested_leads / total_leads

    avg_available_capital = dataset["available_capital"].mean()
    total_potential_capital = dataset["available_capital"].sum()

    avg_risk_tolerance = dataset["risk_tolerance_score"].mean()
    avg_expected_return = dataset["expected_return"].mean()
    avg_engagement_score = dataset["engagement_score"].mean()

    high_risk_leads = dataset[
        dataset["risk_level"] == "High Risk"
    ]["lead_id"].nunique()

    high_risk_rate = high_risk_leads / total_leads

    hot_leads = dataset[
        dataset["lead_temperature"] == "Hot"
    ]["lead_id"].nunique()

    hot_lead_rate = hot_leads / total_leads

    pitch_deck_download_rate = dataset["pitch_deck_downloaded"].mean()

    kpis = pd.DataFrame({
        "kpi": [
            "total_leads",
            "invested_leads",
            "conversion_rate",
            "total_potential_capital",
            "avg_available_capital",
            "avg_risk_tolerance_score",
            "avg_expected_return",
            "avg_engagement_score",
            "high_risk_leads",
            "high_risk_rate",
            "hot_leads",
            "hot_lead_rate",
            "pitch_deck_download_rate"
        ],
        "value": [
            total_leads,
            invested_leads,
            round(conversion_rate, 4),
            round(total_potential_capital, 2),
            round(avg_available_capital, 2),
            round(avg_risk_tolerance, 2),
            round(avg_expected_return, 2),
            round(avg_engagement_score, 2),
            high_risk_leads,
            round(high_risk_rate, 4),
            hot_leads,
            round(hot_lead_rate, 4),
            round(pitch_deck_download_rate, 4)
        ]
    })

    return kpis


# ==========================
# KPIS AGRUPADOS
# ==========================

def calculate_kpis_by_sector(dataset: pd.DataFrame) -> pd.DataFrame:
    """Calcula KPIs por sector de interés."""

    sector_kpis = dataset.groupby("sector_interest").agg(
        total_leads=("lead_id", "nunique"),
        invested_leads=("invested", "sum"),
        avg_available_capital=("available_capital", "mean"),
        total_potential_capital=("available_capital", "sum"),
        avg_risk_tolerance_score=("risk_tolerance_score", "mean"),
        avg_expected_return=("expected_return", "mean"),
        avg_engagement_score=("engagement_score", "mean")
    ).reset_index()

    sector_kpis["conversion_rate"] = (
        sector_kpis["invested_leads"] / sector_kpis["total_leads"]
    ).round(4)

    numeric_columns = [
        "avg_available_capital",
        "total_potential_capital",
        "avg_risk_tolerance_score",
        "avg_expected_return",
        "avg_engagement_score"
    ]

    for column in numeric_columns:
        sector_kpis[column] = sector_kpis[column].round(2)

    sector_kpis = sector_kpis.sort_values(
        by="conversion_rate",
        ascending=False
    )

    return sector_kpis


def calculate_kpis_by_risk(dataset: pd.DataFrame) -> pd.DataFrame:
    """Calcula KPIs por nivel de riesgo."""

    risk_kpis = dataset.groupby("risk_level").agg(
        total_leads=("lead_id", "nunique"),
        invested_leads=("invested", "sum"),
        avg_available_capital=("available_capital", "mean"),
        avg_investment_experience=("investment_experience_years", "mean"),
        avg_previous_investments=("previous_investments", "mean"),
        avg_expected_return=("expected_return", "mean"),
        avg_engagement_score=("engagement_score", "mean")
    ).reset_index()

    risk_kpis["conversion_rate"] = (
        risk_kpis["invested_leads"] / risk_kpis["total_leads"]
    ).round(4)

    numeric_columns = [
        "avg_available_capital",
        "avg_investment_experience",
        "avg_previous_investments",
        "avg_expected_return",
        "avg_engagement_score"
    ]

    for column in numeric_columns:
        risk_kpis[column] = risk_kpis[column].round(2)

    risk_order = {
        "Low Risk": 1,
        "Medium Risk": 2,
        "High Risk": 3
    }

    risk_kpis["risk_order"] = risk_kpis["risk_level"].map(risk_order)
    risk_kpis = risk_kpis.sort_values("risk_order").drop(columns=["risk_order"])

    return risk_kpis


def calculate_kpis_by_investor_type(dataset: pd.DataFrame) -> pd.DataFrame:
    """Calcula KPIs por tipo de inversor."""

    investor_type_kpis = dataset.groupby("investor_type").agg(
        total_leads=("lead_id", "nunique"),
        invested_leads=("invested", "sum"),
        avg_available_capital=("available_capital", "mean"),
        total_potential_capital=("available_capital", "sum"),
        avg_previous_investments=("previous_investments", "mean"),
        avg_engagement_score=("engagement_score", "mean")
    ).reset_index()

    investor_type_kpis["conversion_rate"] = (
        investor_type_kpis["invested_leads"] / investor_type_kpis["total_leads"]
    ).round(4)

    numeric_columns = [
        "avg_available_capital",
        "total_potential_capital",
        "avg_previous_investments",
        "avg_engagement_score"
    ]

    for column in numeric_columns:
        investor_type_kpis[column] = investor_type_kpis[column].round(2)

    investor_type_kpis = investor_type_kpis.sort_values(
        by="total_potential_capital",
        ascending=False
    )

    return investor_type_kpis


def calculate_kpis_by_country(dataset: pd.DataFrame) -> pd.DataFrame:
    """Calcula KPIs por país."""

    country_kpis = dataset.groupby("country").agg(
        total_leads=("lead_id", "nunique"),
        invested_leads=("invested", "sum"),
        avg_available_capital=("available_capital", "mean"),
        total_potential_capital=("available_capital", "sum"),
        avg_engagement_score=("engagement_score", "mean")
    ).reset_index()

    country_kpis["conversion_rate"] = (
        country_kpis["invested_leads"] / country_kpis["total_leads"]
    ).round(4)

    numeric_columns = [
        "avg_available_capital",
        "total_potential_capital",
        "avg_engagement_score"
    ]

    for column in numeric_columns:
        country_kpis[column] = country_kpis[column].round(2)

    country_kpis = country_kpis.sort_values(
        by="total_leads",
        ascending=False
    )

    return country_kpis


# ==========================
# GUARDADO DE REPORTES
# ==========================

def save_reports(
    general_kpis: pd.DataFrame,
    sector_kpis: pd.DataFrame,
    risk_kpis: pd.DataFrame,
    investor_type_kpis: pd.DataFrame,
    country_kpis: pd.DataFrame
) -> None:
    """Guarda los reportes de KPIs en la carpeta reports."""

    general_kpis.to_csv(REPORTS_DIR / "business_kpis.csv", index=False)
    sector_kpis.to_csv(REPORTS_DIR / "kpi_by_sector.csv", index=False)
    risk_kpis.to_csv(REPORTS_DIR / "kpi_by_risk.csv", index=False)
    investor_type_kpis.to_csv(REPORTS_DIR / "kpi_by_investor_type.csv", index=False)
    country_kpis.to_csv(REPORTS_DIR / "kpi_by_country.csv", index=False)


# ==========================
# FUNCIÓN PRINCIPAL
# ==========================

def main():
    print("Loading clean investment leads dataset...")

    dataset = load_dataset()

    print("Calculating business KPIs...")

    general_kpis = calculate_general_kpis(dataset)
    sector_kpis = calculate_kpis_by_sector(dataset)
    risk_kpis = calculate_kpis_by_risk(dataset)
    investor_type_kpis = calculate_kpis_by_investor_type(dataset)
    country_kpis = calculate_kpis_by_country(dataset)

    save_reports(
        general_kpis=general_kpis,
        sector_kpis=sector_kpis,
        risk_kpis=risk_kpis,
        investor_type_kpis=investor_type_kpis,
        country_kpis=country_kpis
    )

    print("Business KPI reports created successfully.")
    print(f"Files saved in: {REPORTS_DIR}")

    print("\nGeneral KPIs:")
    print(general_kpis.to_string(index=False))


if __name__ == "__main__":
    main()