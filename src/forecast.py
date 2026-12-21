"""Módulo de generación de curvas de demanda prevista (#43).

Pertenece a la Historia de Usuario #4 (Visualizador de demanda).
Permite generar la curva de demanda prevista por el modelo elegido junto con
la demanda real instantánea y la demanda programada sobre la ventana temporal
del CSV cargado, soportando cambio de granularidad del eje temporal.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Union
import numpy as np
import pandas as pd

from src.features import build_features
from src.models import compute_metrics


VALID_GRANULARITIES: Dict[str, Optional[str]] = {
    "original": None,
    "15min": "15min",
    "1h": "1h",
    "6h": "6h",
    "1d": "1D",
    "1w": "1W",
}


def generate_forecast_curve(
    model: Any,
    X: pd.DataFrame,
    dates: Optional[Union[pd.Series, Sequence[Any]]] = None,
    y_real: Optional[Union[pd.Series, np.ndarray, Sequence[float]]] = None,
    y_programada: Optional[Union[pd.Series, np.ndarray, Sequence[float]]] = None,
) -> pd.DataFrame:
    """Genera la curva de demanda prevista usando el modelo seleccionado.

    Args:
        model: Estimador entrenado con método ``predict``.
        X: DataFrame de variables predictoras.
        dates: Serie o secuencia opcional de fechas asociadas a cada fila de ``X``.
        y_real: Serie opcional de demanda real instantánea para contrastar.
        y_programada: Serie opcional de demanda programada para contrastar las 3 curvas.

    Returns:
        DataFrame con ``fecha`` (o ``indice``), ``demanda_prevista`` y, cuando se
        proporcionan, ``demanda_real``, ``demanda_programada`` y ``error_absoluto``.

    Raises:
        ValueError: Si el modelo no es válido, ``X`` está vacío o las longitudes no coinciden.
    """
    if model is None or not callable(getattr(model, "predict", None)):
        raise ValueError("El modelo proporcionado no es válido (falta el método 'predict').")
    if X is None or len(X) == 0:
        raise ValueError("El conjunto de características X no puede estar vacío.")

    X_aligned = X
    raw_expected = getattr(model, "feature_names_in_", None)
    expected_features = list(raw_expected) if raw_expected is not None else []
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

    if y_programada is not None:
        y_prog_arr = np.asarray(y_programada, dtype=float)
        if len(y_prog_arr) != len(y_pred):
            raise ValueError("La longitud de 'y_programada' debe coincidir con la de 'X'.")
        data["demanda_programada"] = np.round(y_prog_arr, 2)

    return pd.DataFrame(data)


def resample_forecast_curve(
    curve_df: pd.DataFrame,
    granularity: str = "original",
) -> pd.DataFrame:
    """Ajusta la granularidad del eje temporal de las curvas de demanda.

    Args:
        curve_df: DataFrame devuelto por ``generate_forecast_curve`` con columna ``fecha``.
        granularity: Una de ``'original'``, ``'15min'``, ``'1h'``, ``'6h'``, ``'1D'``, ``'1W'``.

    Returns:
        DataFrame agregado por media en la frecuencia elegida.
    """
    if curve_df.empty:
        raise ValueError("El DataFrame de curvas está vacío.")

    key = granularity.strip().lower()
    if key not in VALID_GRANULARITIES:
        raise ValueError(
            f"Granularidad '{granularity}' no soportada. "
            f"Opciones válidas: {list(VALID_GRANULARITIES.keys())}"
        )

    rule = VALID_GRANULARITIES[key]
    if rule is None:
        return curve_df.copy()

    if "fecha" not in curve_df.columns:
        raise ValueError("Se requiere la columna 'fecha' para cambiar la granularidad temporal.")

    df = curve_df.copy()
    df["fecha"] = pd.to_datetime(df["fecha"])
    numeric_cols = [
        c for c in df.columns if c != "fecha" and pd.api.types.is_numeric_dtype(df[c])
    ]
    resampled = (
        df.set_index("fecha")[numeric_cols]
        .resample(rule)
        .mean()
        .dropna(how="all")
        .round(2)
        .reset_index()
    )
    if "demanda_real" in resampled.columns and "demanda_prevista" in resampled.columns:
        resampled["error_absoluto"] = np.round(
            np.abs(resampled["demanda_real"] - resampled["demanda_prevista"]), 2
        )
    return resampled


def forecast_from_dataframe(
    model: Any,
    df_clean: pd.DataFrame,
    *,
    date_col: str = "fecha",
    target_col: str = "demanda",
    programmed_col: Optional[str] = "programada",
    horizon: str = "corto",
    start_date: Optional[Union[str, pd.Timestamp]] = None,
    end_date: Optional[Union[str, pd.Timestamp]] = None,
    granularity: str = "original",
) -> pd.DataFrame:
    """Genera la curva prevista directamente a partir de un DataFrame limpio.

    Incluye automáticamente la demanda programada si ``programmed_col`` existe en el
    DataFrame, permite acotar la ventana temporal y ajustar la granularidad.
    """
    work_df = df_clean.copy()
    work_df.columns = [c.strip().lower() for c in work_df.columns]
    work_date_col = date_col.strip().lower()
    work_target_col = target_col.strip().lower()
    work_prog_col = programmed_col.strip().lower() if programmed_col else None

    if work_date_col == "hora" and "fecha" not in work_df.columns:
        work_df = work_df.rename(columns={"hora": "fecha"})
        work_date_col = "fecha"

    df_feat = build_features(
        work_df,
        date_col=work_date_col,
        target_col=work_target_col,
        horizon=horizon,
    )
    if df_feat.empty:
        raise ValueError("No hay suficientes registros tras generar características.")

    if start_date is not None:
        df_feat = df_feat[df_feat[work_date_col] >= pd.to_datetime(start_date)]
    if end_date is not None:
        df_feat = df_feat[df_feat[work_date_col] <= pd.to_datetime(end_date)]
    if df_feat.empty:
        raise ValueError("No hay registros dentro de la ventana temporal seleccionada.")

    excluded = {work_date_col, work_target_col}
    if work_prog_col and work_prog_col in df_feat.columns:
        excluded.add(work_prog_col)
    if "prevista" in df_feat.columns:
        excluded.add("prevista")

    feature_cols = [c for c in df_feat.columns if c not in excluded]
    y_prog = (
        pd.to_numeric(df_feat[work_prog_col], errors="coerce")
        if work_prog_col and work_prog_col in df_feat.columns
        else None
    )

    curve = generate_forecast_curve(
        model,
        df_feat[feature_cols],
        dates=df_feat[work_date_col],
        y_real=df_feat[work_target_col] if work_target_col in df_feat.columns else None,
        y_programada=y_prog,
    )
    return resample_forecast_curve(curve, granularity=granularity)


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
