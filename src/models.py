"""Módulo de entrenamiento, validación y predicción de modelos de demanda eléctrica."""

from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error


AVAILABLE_MODELS: Dict[str, Any] = {
    "Regresión Lineal": lambda: LinearRegression(),
    "Ridge Regression": lambda: Ridge(alpha=1.0, random_state=42),
    "Random Forest": lambda: RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1,
    ),
    "Gradient Boosting": lambda: GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=4,
        random_state=42,
    ),
}


def compute_metrics(y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
    """Calcula métricas de error de regresión (MAE, RMSE y MAPE en porcentaje).

    Args:
        y_true: Valores reales de demanda eléctrica.
        y_pred: Valores predichos por el modelo.

    Returns:
        Diccionario con MAE, RMSE y MAPE (%).
    """
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)

    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    rmse = float(np.sqrt(mean_squared_error(y_true_arr, y_pred_arr)))

    # Evitar división por cero si hubiese algún registro nulo o cero
    non_zero = y_true_arr != 0
    if np.any(non_zero):
        mape = float(
            np.mean(np.abs((y_true_arr[non_zero] - y_pred_arr[non_zero]) / y_true_arr[non_zero]))
            * 100.0
        )
    else:
        mape = float("nan")

    return {
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "MAPE (%)": round(mape, 3),
    }


def train_and_evaluate_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    selected_models: List[str] | None = None,
) -> Tuple[Dict[str, Any], pd.DataFrame, Dict[str, np.ndarray]]:
    """Entrena y valida uno o varios modelos predictivos seleccionados.

    Args:
        X_train: Características de entrenamiento.
        X_test: Características de validación.
        y_train: Demanda real de entrenamiento.
        y_test: Demanda real de validación.
        selected_models: Lista con los nombres de los modelos a entrenar.
            Si es None, entrena todos los modelos disponibles.

    Returns:
        Tupla compuesta por:
        - trained_models: diccionario {nombre_modelo: objeto_modelo_entrenado}.
        - metrics_df: DataFrame ordenado por MAPE (%) ascendente.
        - predictions: diccionario {nombre_modelo: array_predicciones_test}.

    Raises:
        ValueError: Si se solicita un modelo no soportado o la lista está vacía.
    """
    if selected_models is None:
        selected_models = list(AVAILABLE_MODELS.keys())

    if not selected_models:
        raise ValueError("Debes seleccionar al menos un modelo para entrenar.")

    trained_models: Dict[str, Any] = {}
    predictions: Dict[str, np.ndarray] = {}
    metrics_rows: List[Dict[str, Any]] = []

    for model_name in selected_models:
        if model_name not in AVAILABLE_MODELS:
            raise ValueError(
                f"Modelo '{model_name}' no reconocido. "
                f"Opciones válidas: {list(AVAILABLE_MODELS.keys())}"
            )

        model = AVAILABLE_MODELS[model_name]()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        trained_models[model_name] = model
        predictions[model_name] = y_pred

        model_metrics = compute_metrics(y_test, y_pred)
        metrics_rows.append({"Modelo": model_name, **model_metrics})

    metrics_df = pd.DataFrame(metrics_rows).sort_values(by="MAPE (%)").reset_index(drop=True)
    return trained_models, metrics_df, predictions