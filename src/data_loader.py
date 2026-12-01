"""Módulo de carga, validación y partición de series temporales de demanda eléctrica."""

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
    df = pd.read_csv(file_source, sep=None, engine="python")

    if df.empty:
        raise ValueError("El archivo CSV proporcionado está vacío.")

    df.columns = [col.strip().lower() for col in df.columns]
    date_col = date_col.lower()
    target_col = target_col.lower()

    if date_col not in df.columns or target_col not in df.columns:
        raise ValueError(
            f"El CSV debe contener las columnas '{date_col}' y '{target_col}'. "
            f"Columnas detectadas: {list(df.columns)}"
        )

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).sort_values(by=date_col)
    df = df.drop_duplicates(subset=[date_col], keep="last")

    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df[target_col] = df[target_col].interpolate(method="linear").bfill().ffill()

    if df[target_col].isna().any():
        raise ValueError("No se pudieron limpiar todos los valores nulos de demanda.")

    return df.reset_index(drop=True)


def split_train_test(
    df: pd.DataFrame,
    date_col: str = "fecha",
    target_col: str = "demanda",
    test_ratio: float = 0.2,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Divide la serie temporal en entrenamiento y validación respetando el orden cronológico.

    Args:
        df: DataFrame con características creadas por `features.build_features`.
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