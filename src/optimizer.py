"""Módulo de optimización de hiperparámetros y ventanas temporales incrementales (#48).

Pertenece a la Historia de Usuario #5 (Optimizador de modelos predictivos).
Implementa:
- Separación cronológica en tres subconjuntos disjuntos (entrenamiento, validación y test)
  mediante ventanas temporales incrementales configurables.
- Optimización de hiperparámetros con búsqueda en rejilla (``GridSearchCV`` con
  ``TimeSeriesSplit`` y búsqueda sobre ventanas incrementales entrenamiento/validación/test).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, ParameterGrid, TimeSeriesSplit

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

ESTIMATOR_CLASS_TO_GRID: Dict[str, str] = {
    "LinearRegression": "Regresión Lineal",
    "Ridge": "Ridge Regression",
    "RandomForestRegressor": "Random Forest",
    "GradientBoostingRegressor": "Gradient Boosting",
}


def generate_incremental_windows(
    df: pd.DataFrame,
    train_size: int,
    val_size: int,
    test_size: int,
    step_size: Optional[int] = None,
) -> Dict[str, Any]:
    """Divide un DataFrame ordenado cronológicamente en ventanas temporales incrementales.

    En cada incremento se generan tres subconjuntos disjuntos respetando el orden temporal:
    - Entrenamiento: ``[0 : train_end)`` (crece en cada incremento).
    - Validación: ``[train_end : train_end + val_size)`` (tamaño fijo).
    - Test: ``[train_end + val_size : train_end + val_size + test_size)`` (tamaño fijo).

    Args:
        df: DataFrame preprocesado y ordenado cronológicamente.
        train_size: Tamaño inicial de la ventana de entrenamiento (número de filas).
        val_size: Tamaño fijo de la ventana de validación (número de filas).
        test_size: Tamaño fijo de la ventana de test (número de filas).
        step_size: Incremento de filas entre ventanas sucesivas (por defecto ``test_size``).

    Returns:
        Diccionario con ``n_incrementos``, ``resumen_incrementos``, ``windows`` y ``mensaje``.

    Raises:
        ValueError: Si algún tamaño es <= 0 o no hay suficientes filas para un incremento.
    """
    if df is None or df.empty:
        raise ValueError("El dataset está vacío; no se pueden generar ventanas temporales.")
    if train_size <= 0 or val_size <= 0 or test_size <= 0:
        raise ValueError("Los tamaños de entrenamiento, validación y test deben ser mayores que 0.")

    step = step_size if step_size is not None else test_size
    if step <= 0:
        raise ValueError("El tamaño de paso (step_size) debe ser mayor que 0.")

    min_required = train_size + val_size + test_size
    if len(df) < min_required:
        raise ValueError(
            f"Datos insuficientes para realizar la separación incremental: "
            f"se requieren al menos {min_required} filas "
            f"(train={train_size}, val={val_size}, test={test_size}), "
            f"pero el dataset solo tiene {len(df)}."
        )

    windows: List[Dict[str, pd.DataFrame]] = []
    resumen: List[Dict[str, int]] = []

    train_end = train_size
    increment_idx = 1
    while train_end + val_size + test_size <= len(df):
        val_end = train_end + val_size
        test_end = val_end + test_size

        train_df = df.iloc[:train_end]
        val_df = df.iloc[train_end:val_end]
        test_df = df.iloc[val_end:test_end]

        windows.append({"train": train_df, "val": val_df, "test": test_df})
        resumen.append(
            {
                "incremento": increment_idx,
                "filas_train": int(len(train_df)),
                "filas_val": int(len(val_df)),
                "filas_test": int(len(test_df)),
            }
        )
        train_end += step
        increment_idx += 1

    return {
        "n_incrementos": len(windows),
        "resumen_incrementos": resumen,
        "windows": windows,
        "mensaje": (
            f"Separación temporal incremental completada correctamente: "
            f"{len(windows)} incremento(s) generado(s)."
        ),
    }


def _resolve_estimator_and_grid(
    model_or_name: Union[str, Any],
    param_grid: Optional[Dict[str, List[Any]]] = None,
) -> Tuple[str, Any, Dict[str, List[Any]]]:
    """Resuelve el nombre, estimador base y rejilla de hiperparámetros."""
    if isinstance(model_or_name, str):
        if model_or_name not in AVAILABLE_MODELS:
            raise ValueError(
                f"Modelo '{model_or_name}' no reconocido. Opciones: {list(AVAILABLE_MODELS.keys())}"
            )
        estimator = AVAILABLE_MODELS[model_or_name]()
        default_grid = DEFAULT_PARAM_GRIDS.get(model_or_name, {})
        return model_or_name, estimator, (param_grid if param_grid is not None else default_grid)

    if model_or_name is None or not callable(getattr(model_or_name, "fit", None)):
        raise ValueError("El objeto proporcionado no es un modelo entrenable válido.")

    cls_name = type(model_or_name).__name__
    mapped_name = ESTIMATOR_CLASS_TO_GRID.get(cls_name, cls_name)
    default_grid = DEFAULT_PARAM_GRIDS.get(mapped_name, {})
    return mapped_name, clone(model_or_name), (param_grid if param_grid is not None else default_grid)


def optimize_model_incremental(
    model_or_name: Union[str, Any],
    df_features: pd.DataFrame,
    *,
    date_col: str = "fecha",
    target_col: str = "demanda",
    train_size: int = 240,
    val_size: int = 72,
    test_size: int = 72,
    step_size: Optional[int] = None,
    param_grid: Optional[Dict[str, List[Any]]] = None,
    windows: Optional[List[Dict[str, pd.DataFrame]]] = None,
) -> Dict[str, Any]:
    """Optimiza hiperparámetros usando ventanas incrementales (train/val) y evalúa en test.

    Args:
        model_or_name: Nombre del modelo en ``AVAILABLE_MODELS`` o estimador ya creado/cargado.
        df_features: DataFrame con características temporales generadas por ``build_features``.
        date_col: Nombre de la columna de fecha/hora.
        target_col: Nombre de la columna objetivo.
        train_size: Filas iniciales de entrenamiento.
        val_size: Filas fijas de validación por incremento.
        test_size: Filas fijas de test por incremento.
        step_size: Paso entre incrementos (por defecto ``test_size``).
        param_grid: Rejilla opcional de hiperparámetros.
        windows: Ventanas ya separadas (``train``, ``val`` y ``test``). Si se pasan,
            no se usan los tamaños en filas.

    Returns:
        Diccionario con ``model_name``, ``best_model``, ``best_params``, ``metricas_test``,
        ``metricas_por_incremento``, ``n_incrementos`` y ``resumen_incrementos``.
    """
    model_name, base_estimator, grid = _resolve_estimator_and_grid(model_or_name, param_grid)
    if windows:
        split_info = {
            "n_incrementos": len(windows),
            "resumen_incrementos": [
                {
                    "incremento": numero,
                    "filas_train": len(win["train"]),
                    "filas_val": len(win["val"]),
                    "filas_test": len(win["test"]),
                }
                for numero, win in enumerate(windows, start=1)
            ],
            "windows": windows,
            "mensaje": f"Se usan {len(windows)} incremento(s) ya separados.",
        }
    else:
        split_info = generate_incremental_windows(
            df_features,
            train_size=train_size,
            val_size=val_size,
            test_size=test_size,
            step_size=step_size,
        )

    feature_cols = [c for c in df_features.columns if c not in (date_col, target_col)]
    if not feature_cols:
        raise ValueError("No se encontraron columnas predictoras en el DataFrame.")

    candidates = list(ParameterGrid(grid)) if grid else [{}]
    best_params: Dict[str, Any] = {}
    best_val_mae = float("inf")

    for params in candidates:
        val_maes: List[float] = []
        for win in split_info["windows"]:
            est = clone(base_estimator)
            if params:
                est.set_params(**params)
            est.fit(win["train"][feature_cols], win["train"][target_col])
            y_val_pred = est.predict(win["val"][feature_cols])
            val_metrics = compute_metrics(win["val"][target_col], y_val_pred)
            val_maes.append(val_metrics["MAE"])

        mean_val_mae = float(np.mean(val_maes))
        if mean_val_mae < best_val_mae:
            best_val_mae = mean_val_mae
            best_params = dict(params)

    # Evaluación en el conjunto de test de cada incremento usando train + val con los mejores hiperparámetros
    test_metrics_per_increment: List[Dict[str, Any]] = []
    all_y_true: List[np.ndarray] = []
    all_y_pred: List[np.ndarray] = []

    for idx, win in enumerate(split_info["windows"], start=1):
        est = clone(base_estimator)
        if best_params:
            est.set_params(**best_params)
        train_val = pd.concat([win["train"], win["val"]], axis=0)
        est.fit(train_val[feature_cols], train_val[target_col])
        y_test_pred = est.predict(win["test"][feature_cols])
        inc_metrics = compute_metrics(win["test"][target_col], y_test_pred)
        test_metrics_per_increment.append({"incremento": idx, **inc_metrics})
        all_y_true.append(win["test"][target_col].to_numpy(dtype=float))
        all_y_pred.append(np.asarray(y_test_pred, dtype=float))

    # Modelo final ajustado con los mejores hiperparámetros sobre todo el histórico
    final_model = clone(base_estimator)
    if best_params:
        final_model.set_params(**best_params)
    final_model.fit(df_features[feature_cols], df_features[target_col])

    general_metrics = compute_metrics(
        pd.Series(np.concatenate(all_y_true)),
        np.concatenate(all_y_pred),
    )

    return {
        "model_name": model_name,
        "best_model": final_model,
        "best_params": best_params,
        "metricas_test": general_metrics,
        "metricas_por_incremento": test_metrics_per_increment,
        "n_incrementos": split_info["n_incrementos"],
        "resumen_incrementos": split_info["resumen_incrementos"],
        "mensaje": split_info["mensaje"],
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
