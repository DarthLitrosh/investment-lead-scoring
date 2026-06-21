from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


# ==========================
# CONFIGURACIÓN
# ==========================

st.set_page_config(
    page_title="Investment Lead Scoring Dashboard",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "processed" / "investment_leads_clean.csv"
MODEL_RESULTS_PATH = BASE_DIR / "reports" / "model_results.csv"


# ==========================
# CARGA DE DATOS
# ==========================

@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        st.error(
            "No se encontró el dataset limpio. "
            "Ejecuta primero: python src/generate_data.py y python src/clean_data.py"
        )
        st.stop()

    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_model_results():
    if MODEL_RESULTS_PATH.exists():
        return pd.read_csv(MODEL_RESULTS_PATH)
    return None


df = load_data()
model_results = load_model_results()


# ==========================
# TÍTULO
# ==========================

st.title("Investment Lead Scoring Dashboard")
st.markdown(
    """
    Dashboard ficticio para analizar potenciales inversores, estimar conversión,
    visualizar riesgo y comparar resultados de modelos de clasificación.
    """
)


# ==========================
# FILTROS
# ==========================

st.sidebar.header("Filtros")

selected_country = st.sidebar.multiselect(
    "País",
    options=sorted(df["country"].unique()),
    default=sorted(df["country"].unique())
)

selected_sector = st.sidebar.multiselect(
    "Sector de interés",
    options=sorted(df["sector_interest"].unique()),
    default=sorted(df["sector_interest"].unique())
)

selected_risk = st.sidebar.multiselect(
    "Nivel de riesgo",
    options=sorted(df["risk_level"].unique()),
    default=sorted(df["risk_level"].unique())
)

filtered_df = df[
    (df["country"].isin(selected_country)) &
    (df["sector_interest"].isin(selected_sector)) &
    (df["risk_level"].isin(selected_risk))
]


# ==========================
# KPIS PRINCIPALES
# ==========================

total_leads = filtered_df["lead_id"].nunique()
invested_leads = filtered_df["invested"].sum()
conversion_rate = invested_leads / total_leads if total_leads > 0 else 0
total_potential_capital = filtered_df["available_capital"].sum()
avg_available_capital = filtered_df["available_capital"].mean()
high_risk_leads = filtered_df[filtered_df["risk_level"] == "High Risk"]["lead_id"].nunique()

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("Total leads", f"{total_leads:,}")
col2.metric("Conversion rate", f"{conversion_rate:.2%}")
col3.metric("Capital potencial", f"€{total_potential_capital:,.0f}")
col4.metric("Capital medio", f"€{avg_available_capital:,.0f}")
col5.metric("High risk leads", f"{high_risk_leads:,}")


# ==========================
# GRÁFICOS PRINCIPALES
# ==========================

st.subheader("Análisis de conversión y riesgo")

col1, col2 = st.columns(2)

with col1:
    sector_conversion = (
        filtered_df.groupby("sector_interest")
        .agg(
            total_leads=("lead_id", "nunique"),
            invested_leads=("invested", "sum")
        )
        .reset_index()
    )
    sector_conversion["conversion_rate"] = (
        sector_conversion["invested_leads"] / sector_conversion["total_leads"]
    )

    fig_sector = px.bar(
        sector_conversion,
        x="sector_interest",
        y="conversion_rate",
        title="Tasa de conversión por sector",
        labels={
            "sector_interest": "Sector",
            "conversion_rate": "Conversion rate"
        }
    )
    fig_sector.update_layout(yaxis_tickformat=".0%")
    st.plotly_chart(fig_sector, use_container_width=True)

with col2:
    risk_distribution = (
        filtered_df["risk_level"]
        .value_counts()
        .reset_index()
    )
    risk_distribution.columns = ["risk_level", "total_leads"]

    fig_risk = px.pie(
        risk_distribution,
        names="risk_level",
        values="total_leads",
        title="Distribución por nivel de riesgo"
    )
    st.plotly_chart(fig_risk, use_container_width=True)


st.subheader("Perfil de leads")

col1, col2 = st.columns(2)

with col1:
    investor_type_capital = (
        filtered_df.groupby("investor_type")
        .agg(total_potential_capital=("available_capital", "sum"))
        .reset_index()
        .sort_values("total_potential_capital", ascending=False)
    )

    fig_capital = px.bar(
        investor_type_capital,
        x="investor_type",
        y="total_potential_capital",
        title="Capital potencial por tipo de inversor",
        labels={
            "investor_type": "Tipo de inversor",
            "total_potential_capital": "Capital potencial"
        }
    )
    st.plotly_chart(fig_capital, use_container_width=True)

with col2:
    engagement_conversion = (
        filtered_df.groupby("lead_temperature")
        .agg(
            total_leads=("lead_id", "nunique"),
            invested_leads=("invested", "sum")
        )
        .reset_index()
    )
    engagement_conversion["conversion_rate"] = (
        engagement_conversion["invested_leads"] / engagement_conversion["total_leads"]
    )

    fig_engagement = px.bar(
        engagement_conversion,
        x="lead_temperature",
        y="conversion_rate",
        title="Conversión por temperatura del lead",
        labels={
            "lead_temperature": "Temperatura del lead",
            "conversion_rate": "Conversion rate"
        }
    )
    fig_engagement.update_layout(yaxis_tickformat=".0%")
    st.plotly_chart(fig_engagement, use_container_width=True)


# ==========================
# RESULTADOS DE MODELOS
# ==========================

st.subheader("Comparación de modelos de clasificación")

if model_results is not None:
    st.dataframe(model_results, use_container_width=True)

    fig_models = px.bar(
        model_results,
        x="model",
        y="f1_score",
        title="Comparación de modelos por F1-score",
        labels={
            "model": "Modelo",
            "f1_score": "F1-score"
        }
    )
    st.plotly_chart(fig_models, use_container_width=True)
else:
    st.info(
        "Todavía no hay resultados de modelos. "
        "Ejecuta: python src/train_models.py"
    )


# ==========================
# TABLA DE LEADS PRIORITARIOS
# ==========================

st.subheader("Top leads por probabilidad simulada de inversión")

top_leads = (
    filtered_df.sort_values("investment_probability", ascending=False)
    .head(20)
    [
        [
            "lead_id",
            "country",
            "investor_type",
            "sector_interest",
            "available_capital",
            "risk_level",
            "lead_temperature",
            "investment_probability",
            "invested"
        ]
    ]
)

st.dataframe(top_leads, use_container_width=True)


# ==========================
# NOTA FINAL
# ==========================

st.caption(
    "Proyecto ficticio con datos sintéticos. No representa asesoramiento financiero real."
)