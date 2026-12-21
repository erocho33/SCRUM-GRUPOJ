"""Módulo de carga y preprocesado de series temporales de demanda eléctrica."""

from pathlib import Path
from typing import Tuple, Union
import pandas as pd


def load_demand_csv(
    file_source: Union[str, Path, object],
    date_col: str = "fecha",
    target_col: str = "demanda",
) -> pd.DataFrame:
    """Carga un CSV de demanda eléctrica, valida columnas y limpia la serie temporal.

    Args:
        file_source: Ruta al archivo CSV o buffer subido desde la interfaz (Streamlit).
        date_col: Nombre esperado de la columna temporal.
        target_col: Nombre esperado de la columna de consumo eléctrico (MW).

    Returns:
        DataFrame ordenado cronológicamente, sin duplicados ni nulos en demanda.

    Raises:
        ValueError: Si faltan columnas obligatorias o el archivo está vacío.
    """
    # Detección automática de separador (coma o punto y coma, habitual en CSV de REE)
    df = pd.read_csv(file_source, sep=None, engine="python")

    if df.empty:
        raise ValueError("El archivo CSV proporcionado está vacío.")

    # Normalizar nombres de columnas (minúsculas y sin espacios extra)
    df.columns = [col.strip().lower() for col in df.columns]
    date_col = date_col.lower()
    target_col = target_col.lower()

    if date_col not in df.columns or target_col not in df.columns:
        raise ValueError(
            f"El CSV debe contener las columnas '{date_col}' y '{target_col}'. "
            f"Columnas detectadas: {list(df.columns)}"
        )

    # Conversión de fechas y limpieza de valores no válidos
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).sort_values(by=date_col)
    df = df.drop_duplicates(subset=[date_col], keep="last")

    # Asegurar que la demanda sea numérica e interpolar posibles huecos puntuales
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df[target_col] = df[target_col].interpolate(method="linear").bfill().ffill()

    if df[target_col].isna().any():
        raise ValueError("No se pudieron limpiar todos los valores nulos de demanda.")

    df = df.reset_index(drop=True)
    return df


def create_time_features(
    df: pd.DataFrame,
    date_col: str = "fecha",
    target_col: str = "demanda",
) -> pd.DataFrame:
    """Genera variables predictoras (calendario, rezagos y medias móviles).

    Args:
        df: DataFrame limpio devuelto por `load_demand_csv`.
        date_col: Nombre de la columna de fecha/hora.
        target_col: Nombre de la columna objetivo.

    Returns:
        DataFrame con características listas para entrenar modelos de ML.
    """
    data = df.copy()
    dt = data[date_col]

    # Variables de calendario
    data["hora"] = dt.dt.hour
    data["dia_semana"] = dt.dt.day_of_week
    data["mes"] = dt.dt.month
    data["es_fin_semana"] = (dt.dt.day_of_week >= 5).astype(int)

    # Rezagos (lags) y estadísticas móviles para capturar inercia de la serie
    data["lag_1"] = data[target_col].shift(1)
    data["lag_24"] = data[target_col].shift(24)
    data["rolling_mean_3"] = data[target_col].shift(1).rolling(window=3).mean()
    data["rolling_mean_24"] = data[target_col].shift(1).rolling(window=24).mean()

    # Eliminar las primeras filas con NaN generados por los desplazamientos
    data = data.dropna().reset_index(drop=True)
    return data


def split_train_test(
    df: pd.DataFrame,
    date_col: str = "fecha",
    target_col: str = "demanda",
    test_ratio: float = 0.2,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Divide la serie temporal en entrenamiento y validación respetando el orden cronológico.

    Args:
        df: DataFrame con características creadas por `create_time_features`.
        date_col: Nombre de la columna temporal.
        target_col: Nombre de la columna objetivo.
        test_ratio: Proporción de datos finales reservados para validación (por defecto 20%).

    Returns:
        Tupla (X_train, X_test, y_train, y_test, dates_test).
    """
    if not 0.05 <= test_ratio <= 0.5:
        raise ValueError("test_ratio debe estar entre 0.05 y 0.5.")

    split_idx = int(len(df) * (1 - test_ratio))
    feature_cols = [col for col in df.columns if col not in (date_col, target_col)]

    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]

    X_train = train_df[feature_cols]
    y_train = train_df[target_col]
    X_test = test_df[feature_cols]
    y_test = test_df[target_col]
    dates_test = test_df[date_col]

    return X_train, X_test, y_train, y_test, dates_test
