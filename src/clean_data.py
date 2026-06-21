from pathlib import Path

import numpy as np
import pandas as pd


# ==========================
# CONFIGURACIÓN DE RUTAS
# ==========================

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"

PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)


# ==========================
# CARGA DE DATOS
# ==========================

def load_raw_data() -> pd.DataFrame:
    """Carga el dataset ficticio de leads de inversión."""

    file_path = RAW_DATA_DIR / "investment_leads.csv"

    if not file_path.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo {file_path}. "
            "Ejecuta primero src/generate_data.py."
        )

    return pd.read_csv(file_path)


# ==========================
# LIMPIEZA DE DATOS
# ==========================

def clean_leads(leads: pd.DataFrame) -> pd.DataFrame:
    """Limpia y prepara el dataset de leads."""

    leads = leads.copy()

    # Eliminar duplicados
    leads = leads.drop_duplicates(subset=["lead_id"])

    # Limpiar columnas de texto
    text_columns = [
        "country",
        "investor_type",
        "sector_interest",
        "risk_level"
    ]

    for column in text_columns:
        leads[column] = leads[column].astype(str).str.strip()

    # Asegurar tipos numéricos
    integer_columns = [
        "age",
        "investment_experience_years",
        "previous_investments",
        "risk_tolerance_score",
        "investment_horizon_months",
        "meetings_attended",
        "emails_opened",
        "website_visits",
        "pitch_deck_downloaded",
        "days_since_first_contact",
        "invested"
    ]

    float_columns = [
        "annual_income",
        "available_capital",
        "expected_return",
        "investment_probability"
    ]

    for column in integer_columns:
        leads[column] = leads[column].astype(int)

    for column in float_columns:
        leads[column] = leads[column].astype(float)

    # Rellenar posibles valores nulos
    leads = leads.fillna({
        "annual_income": leads["annual_income"].median(),
        "available_capital": leads["available_capital"].median(),
        "expected_return": leads["expected_return"].median(),
        "investment_probability": leads["investment_probability"].median()
    })

    return leads


# ==========================
# CREACIÓN DE VARIABLES
# ==========================

def create_features(leads: pd.DataFrame) -> pd.DataFrame:
    """Crea variables adicionales útiles para análisis y modelos."""

    leads = leads.copy()

    # Score de interacción comercial del lead
    leads["engagement_score"] = (
        leads["meetings_attended"] * 4
        + leads["emails_opened"] * 1
        + leads["website_visits"] * 1
        + leads["pitch_deck_downloaded"] * 6
    )

    # Clasificación de temperatura del lead
    leads["lead_temperature"] = pd.cut(
        leads["engagement_score"],
        bins=[-1, 8, 18, np.inf],
        labels=["Cold", "Warm", "Hot"]
    )

    # Banda de capital disponible
    leads["capital_band"] = pd.cut(
        leads["available_capital"],
        bins=[0, 10000, 30000, 75000, np.inf],
        labels=["Low Capital", "Medium Capital", "High Capital", "Very High Capital"]
    )

    # Banda de experiencia inversora
    leads["experience_band"] = pd.cut(
        leads["investment_experience_years"],
        bins=[-1, 1, 5, 10, np.inf],
        labels=["No/Low Experience", "Medium Experience", "High Experience", "Expert"]
    )

    # Banda de retorno esperado
    leads["expected_return_band"] = pd.cut(
        leads["expected_return"],
        bins=[0, 8, 15, 22, np.inf],
        labels=["Conservative", "Moderate", "Ambitious", "Very Ambitious"]
    )

    # Lead reciente o antiguo
    leads["contact_recency"] = pd.cut(
        leads["days_since_first_contact"],
        bins=[0, 30, 90, np.inf],
        labels=["Recent", "Medium", "Old"]
    )

    return leads


# ==========================
# VALIDACIONES BÁSICAS
# ==========================

def validate_dataset(leads: pd.DataFrame) -> None:
    """Muestra validaciones básicas del dataset limpio."""

    print("Dataset validation:")
    print(f"Rows: {leads.shape[0]}")
    print(f"Columns: {leads.shape[1]}")
    print(f"Duplicated leads: {leads['lead_id'].duplicated().sum()}")
    print(f"Missing values: {leads.isna().sum().sum()}")
    print(f"Investment rate: {leads['invested'].mean():.2%}")
    print("\nRisk level distribution:")
    print(leads["risk_level"].value_counts())


# ==========================
# FUNCIÓN PRINCIPAL
# ==========================

def main():
    print("Loading raw investment leads data...")

    leads = load_raw_data()

    print("Cleaning data...")

    leads = clean_leads(leads)

    print("Creating business features...")

    leads = create_features(leads)

    validate_dataset(leads)

    output_path = PROCESSED_DATA_DIR / "investment_leads_clean.csv"
    leads.to_csv(output_path, index=False)

    print("\nClean dataset created successfully.")
    print(f"File saved in: {output_path}")


if __name__ == "__main__":
    main()