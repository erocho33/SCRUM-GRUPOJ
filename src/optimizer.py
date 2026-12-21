"""Módulo de optimización de hiperparámetros para modelos predictivos (#48).

Pertenece a la Historia de Usuario #5 (Optimizador de modelos predictivos).
Utiliza validación cruzada temporal (``TimeSeriesSplit``) y búsqueda en rejilla
(``GridSearchCV``) para encontrar los mejores hiperparámetros de cada modelo.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

from src.models import AVAILABLE_MODELS, compute_metrics


DEFAULT_PARAM_GRIDS: Dict[str, Dict[str, List[Any]]] = {
    "Regresión Lineal": {
        "fit_intercept": [True, False],
    },
    "Ridge Regression": {
        "alpha": [0.1, 1.0, 10.0, 50.0],
    },
    "Random Forest": {
        "n_estimators": [50, 100],
        "max_depth": [6, 10, None],
    },
    "Gradient Boosting": {
        "n_estimators": [50, 100],
        "learning_rate": [0.05, 0.1],
        "max_depth": [3, 4],
    },
}


def optimize_model(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    *,
    param_grid: Optional[Dict[str, List[Any]]] = None,
    cv_splits: int = 3,
) -> Dict[str, Any]:
    """Optimiza los hiperparámetros de un modelo concreto usando ``TimeSeriesSplit``.

    Args:
        model_name: Nombre del modelo (clave de ``AVAILABLE_MODELS``).
        X_train: Características de entrenamiento.
        y_train: Serie objetivo de entrenamiento.
        X_test: Características de validación.
        y_test: Serie objetivo de validación.
        param_grid: Rejilla opcional de hiperparámetros. Si es None, usa la por defecto.
        cv_splits: Número de particiones temporales para ``TimeSeriesSplit``.

    Returns:
        Diccionario con ``best_model``, ``best_params``, ``metrics`` y ``predictions``.

    Raises:
        ValueError: Si ``model_name`` no está soportado o ``cv_splits < 2``.
    """
    if model_name not in AVAILABLE_MODELS:
        raise ValueError(
            f"Modelo '{model_name}' no reconocido. Opciones: {list(AVAILABLE_MODELS.keys())}"
        )
    if cv_splits < 2:
        raise ValueError("cv_splits debe ser al menos 2.")

    base_estimator = AVAILABLE_MODELS[model_name]()
    grid = param_grid if param_grid is not None else DEFAULT_PARAM_GRIDS.get(model_name, {})

    max_splits = min(cv_splits, max(2, len(X_train) // 5))
    tscv = TimeSeriesSplit(n_splits=max_splits)

    search = GridSearchCV(
        estimator=base_estimator,
        param_grid=grid,
        cv=tscv,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    y_pred = best_model.predict(X_test)
    metrics = compute_metrics(y_test, y_pred)

    return {
        "best_model": best_model,
        "best_params": dict(search.best_params_),
        "metrics": metrics,
        "predictions": y_pred,
    }


def optimize_all_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    selected_models: Optional[List[str]] = None,
    *,
    cv_splits: int = 3,
) -> Tuple[Dict[str, Any], pd.DataFrame, Dict[str, Dict[str, Any]]]:
    """Optimiza los hiperparámetros de todos los modelos seleccionados y los ordena por MAPE (%)."""
    models_to_run = selected_models if selected_models is not None else list(AVAILABLE_MODELS.keys())
    if not models_to_run:
        raise ValueError("Debes seleccionar al menos un modelo para optimizar.")

    best_models: Dict[str, Any] = {}
    best_params_map: Dict[str, Dict[str, Any]] = {}
    rows: List[Dict[str, Any]] = []

    for name in models_to_run:
        res = optimize_model(
            name,
            X_train,
            y_train,
            X_test,
            y_test,
            cv_splits=cv_splits,
        )
        best_models[name] = res["best_model"]
        best_params_map[name] = res["best_params"]
        rows.append(
            {
                "Modelo": name,
                **res["metrics"],
                "Hiperparámetros": str(res["best_params"]),
            }
        )

    results_df = pd.DataFrame(rows).sort_values(by="MAPE (%)").reset_index(drop=True)
    return best_models, results_df, best_params_map
