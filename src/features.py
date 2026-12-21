"""Módulo de ingeniería de características para series temporales de demanda eléctrica."""

from typing import List, Optional
import numpy as np
import pandas as pd


def add_calendar_features(df: pd.DataFrame, date_col: str = "fecha") -> pd.DataFrame:
    """Añade variables de calendario a partir de la columna temporal."""
    data = df.copy()
    dt = pd.to_datetime(data[date_col])

    data["hora"] = dt.dt.hour
    data["dia_semana"] = dt.dt.day_of_week
    data["dia_mes"] = dt.dt.day
    data["mes"] = dt.dt.month
    data["es_fin_semana"] = (dt.dt.day_of_week >= 5).astype(int)

    # Codificación cíclica de la hora para capturar continuidad entre las 23:00 y las 00:00
    data["hora_sin"] = np.sin(2 * np.pi * data["hora"] / 24.0)
    data["hora_cos"] = np.cos(2 * np.pi * data["hora"] / 24.0)

    return data


def add_lag_and_rolling_features(
    df: pd.DataFrame,
    target_col: str = "demanda",
    lags: Optional[List[int]] = None,
    windows: Optional[List[int]] = None,
) -> pd.DataFrame:
    """Genera rezagos (lags) y estadísticas móviles sin fuga de datos (shift(1))."""
    data = df.copy()

    if lags is None:
        lags = [1, 2, 3, 24]
    if windows is None:
        windows = [3, 6, 24]

    for lag in lags:
        if lag < len(data):
            data[f"lag_{lag}"] = data[target_col].shift(lag)

    shifted = data[target_col].shift(1)
    for window in windows:
        if window < len(data):
            data[f"rolling_mean_{window}"] = shifted.rolling(window=window).mean()
            data[f"rolling_std_{window}"] = shifted.rolling(window=window).std()

    return data


def build_features(
    df: pd.DataFrame,
    date_col: str = "fecha",
    target_col: str = "demanda",
    horizon: str = "corto",
) -> pd.DataFrame:
    """Pipeline completo de ingeniería de características según el horizonte elegido.

    Args:
        df: DataFrame limpio procedente de `data_loader.load_demand_csv`.
        date_col: Nombre de la columna de fecha/hora.
        target_col: Nombre de la columna objetivo.
        horizon: 'corto' (intradiario/24h) o 'medio' (semanal/multi-día).

    Returns:
        DataFrame con todas las variables predictoras y sin filas NaN.
    """
    data = add_calendar_features(df, date_col=date_col)

    if horizon == "medio":
        lags = [24, 48, 72, 168]
        windows = [24, 72, 168]
    else:
        lags = [1, 2, 3, 24]
        windows = [3, 6, 24]

    data = add_lag_and_rolling_features(
        data,
        target_col=target_col,
        lags=lags,
        windows=windows,
    )

    return data.dropna().reset_index(drop=True)