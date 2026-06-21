from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from models.euclidean_classifier import EuclideanClassifier
from models.gaussian_bayes_classifier import GaussianBayesClassifier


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
    """Carga el dataset limpio."""

    file_path = PROCESSED_DATA_DIR / "investment_leads_clean.csv"

    if not file_path.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo {file_path}. "
            "Ejecuta primero src/clean_data.py."
        )

    return pd.read_csv(file_path)


# ==========================
# PREPARACIÓN DE DATOS
# ==========================

def prepare_features(dataset: pd.DataFrame):
    """
    Selecciona variables predictoras y variable objetivo.

    Usamos variables numéricas para que los clasificadores propios
    funcionen de forma sencilla y clara.
    """

    feature_columns = [
        "age",
        "annual_income",
        "available_capital",
        "investment_experience_years",
        "previous_investments",
        "risk_tolerance_score",
        "expected_return",
        "investment_horizon_months",
        "meetings_attended",
        "emails_opened",
        "website_visits",
        "pitch_deck_downloaded",
        "days_since_first_contact",
        "engagement_score"
    ]

    target_column = "invested"

    X = dataset[feature_columns]
    y = dataset[target_column]

    return X, y, feature_columns


def split_and_scale_data(X, y):
    """Divide los datos en entrenamiento/test y aplica escalado."""

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test


# ==========================
# EVALUACIÓN
# ==========================

def evaluate_model(model_name, y_test, y_pred) -> dict:
    """Calcula métricas de evaluación para un modelo."""

    return {
        "model": model_name,
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1_score": round(f1_score(y_test, y_pred), 4)
    }


def save_confusion_matrix(model_name, y_test, y_pred):
    """Guarda la matriz de confusión como imagen."""

    matrix = confusion_matrix(y_test, y_pred)

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["No Invested", "Invested"]
    )

    display.plot(values_format="d")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()

    filename = model_name.lower().replace(" ", "_") + "_confusion_matrix.png"
    output_path = REPORTS_DIR / filename

    plt.savefig(output_path)
    plt.close()


# ==========================
# ENTRENAMIENTO DE MODELOS
# ==========================

def train_and_evaluate_models(X_train, X_test, y_train, y_test) -> pd.DataFrame:
    """Entrena modelos propios y modelos de comparación."""

    models = {
        "Euclidean Classifier": EuclideanClassifier(),
        "Gaussian Bayes Classifier": GaussianBayesClassifier(regularization=1e-4),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=6,
            random_state=42
        )
    }

    results = []

    for model_name, model in models.items():
        print(f"Training {model_name}...")

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        model_results = evaluate_model(model_name, y_test, y_pred)
        results.append(model_results)

        save_confusion_matrix(model_name, y_test, y_pred)

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(by="f1_score", ascending=False)

    return results_df


# ==========================
# FUNCIÓN PRINCIPAL
# ==========================

def main():
    print("Loading clean dataset...")

    dataset = load_dataset()

    print("Preparing features...")

    X, y, feature_columns = prepare_features(dataset)

    print("Selected features:")
    for feature in feature_columns:
        print(f"- {feature}")

    print("\nSplitting and scaling data...")

    X_train, X_test, y_train, y_test = split_and_scale_data(X, y)

    print("Training and evaluating models...\n")

    results_df = train_and_evaluate_models(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test
    )

    output_path = REPORTS_DIR / "model_results.csv"
    results_df.to_csv(output_path, index=False)

    print("\nModel comparison:")
    print(results_df.to_string(index=False))

    print(f"\nResults saved in: {output_path}")
    print(f"Confusion matrices saved in: {REPORTS_DIR}")


if __name__ == "__main__":
    main()