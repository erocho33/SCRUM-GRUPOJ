"""Datos de prueba compartidos por todos los tests."""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def csv_demanda(tmp_path):
    """Crea un CSV pequeño de demanda horaria (10 días) y devuelve su ruta."""
    fechas = pd.date_range("2026-01-01", periods=240, freq="h")
    horas = np.arange(240)
    demanda = 25000 + 3000 * np.sin(2 * np.pi * horas / 24)
    df = pd.DataFrame({"fecha": fechas, "demanda": demanda})
    ruta = tmp_path / "demanda.csv"
    df.to_csv(ruta, index=False)
    return ruta


@pytest.fixture
def df_demanda(csv_demanda):
    """El mismo CSV ya cargado y limpio con load_demand_csv."""
    from src.data_loader import load_demand_csv
    return load_demand_csv(csv_demanda)
