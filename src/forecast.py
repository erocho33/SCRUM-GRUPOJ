"""Módulo de generación de curvas de demanda prevista (#43).

Pertenece a la Historia de Usuario #4 (Visualizador de demanda).
Permite generar la serie temporal predicha por un modelo elegido, alineando
características y devolviendo un DataFrame listo para graficar frente a la demanda real.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Union
import numpy as np
import pandas as pd

from src.features import build_features
from src.models import compute_metrics


def generate_forecast_curve(
    model: Any,
    X: pd.DataFrame,
    dates: Optional[Union[pd.Series, Sequence[Any]]] = None,
    y_real: Optional[Union[pd.Series, np.ndarray, Sequence[float]]] = None,
) -> pd.DataFrame:
    """Genera la curva de demanda prevista usando el modelo seleccionado.

    Args:
        model: Estimador entrenado con método ``predict``.
        X: DataFrame de variables predictoras.
        dates: Serie o secuencia opcional de fechas asociadas a cada fila de ``X``.
        y_real: Serie opcional de demanda real para comparar con la predicción.

    Returns:
        DataFrame con columnas ``fecha`` (si se aporta), ``demanda_prevista`` y,
        si se aporta ``y_real``, ``demanda_real`` y ``error_absoluto``.

    Raises:
        ValueError: Si el modelo no es válido o ``X`` está vacío.
    """
    if model is None or not callable(getattr(model, "predict", None)):
        raise ValueError("El modelo proporcionado no es válido (falta el método 'predict').")
    if X is None or len(X) == 0:
        raise ValueError("El conjunto de características X no puede estar vacío.")

    X_aligned = X
    expected_features = list(getattr(model, "feature_names_in_", []))
    if expected_features and all(col in X.columns for col in expected_features):
        X_aligned = X[expected_features]

    y_pred = np.asarray(model.predict(X_aligned), dtype=float)

    data: Dict[str, Any] = {}
    if dates is not None:
        if len(dates) != len(y_pred):
            raise ValueError("La longitud de 'dates' debe coincidir con la de 'X'.")
        data["fecha"] = pd.to_datetime(list(dates))
    else:
        data["indice"] = np.arange(len(y_pred))

    data["demanda_prevista"] = np.round(y_pred, 2)

    if y_real is not None:
        y_real_arr = np.asarray(y_real, dtype=float)
        if len(y_real_arr) != len(y_pred):
            raise ValueError("La longitud de 'y_real' debe coincidir con la de 'X'.")
        data["demanda_real"] = np.round(y_real_arr, 2)
        data["error_absoluto"] = np.round(np.abs(y_real_arr - y_pred), 2)

    return pd.DataFrame(data)


def forecast_from_dataframe(
    model: Any,
    df_clean: pd.DataFrame,
    *,
    date_col: str = "fecha",
    target_col: str = "demanda",
    horizon: str = "corto",
) -> pd.DataFrame:
    """Genera la curva prevista directamente a partir de un DataFrame limpio."""
    work_df = df_clean.copy()
    work_date_col = date_col
    if date_col == "hora" and "fecha" not in work_df.columns:
        work_df = work_df.rename(columns={"hora": "fecha"})
        work_date_col = "fecha"

    df_feat = build_features(
        work_df,
        date_col=work_date_col,
        target_col=target_col,
        horizon=horizon,
    )
    if df_feat.empty:
        raise ValueError("No hay suficientes registros tras generar características.")

    feature_cols = [c for c in df_feat.columns if c not in (work_date_col, target_col)]
    return generate_forecast_curve(
        model,
        df_feat[feature_cols],
        dates=df_feat[work_date_col],
        y_real=df_feat[target_col] if target_col in df_feat.columns else None,
    )


def summarize_forecast_curve(curve_df: pd.DataFrame) -> Dict[str, float]:
    """Calcula estadísticas resumen de la curva prevista (y métricas si hay real)."""
    if curve_df.empty or "demanda_prevista" not in curve_df.columns:
        raise ValueError("El DataFrame de la curva prevista no es válido.")

    preds = curve_df["demanda_prevista"].to_numpy(dtype=float)
    summary: Dict[str, float] = {
        "n_puntos": float(len(preds)),
        "prevista_min": round(float(np.min(preds)), 2),
        "prevista_max": round(float(np.max(preds)), 2),
        "prevista_media": round(float(np.mean(preds)), 2),
    }

    if "demanda_real" in curve_df.columns:
        metrics = compute_metrics(curve_df["demanda_real"], preds)
        summary.update(metrics)

    return summary
