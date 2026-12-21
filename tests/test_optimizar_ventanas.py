"""Prueba de la optimización con las ventanas en días (pantalla Optimizar)."""

import numpy as np
import pandas as pd

from src.features import build_features
from src.optimizer import optimize_model_incremental
from src.ventanas import crear_ventanas_incrementales


def test_optimizar_con_ventanas_en_dias():
    fechas = pd.date_range("2026-01-01", periods=60 * 24, freq="h")
    demanda = 25000 + 3000 * np.sin(2 * np.pi * fechas.hour / 24)
    datos = build_features(pd.DataFrame({"fecha": fechas, "demanda": demanda}))
    incrementos = crear_ventanas_incrementales(datos, 14, 7, 7)
    ventanas = [
        {"train": i["entrenamiento"], "val": i["validacion"], "test": i["test"]}
        for i in incrementos
    ]

    resultado = optimize_model_incremental("Ridge Regression", datos, windows=ventanas)

    assert resultado["n_incrementos"] == len(incrementos)
    assert "alpha" in resultado["best_params"]
    assert resultado["metricas_test"]["MAPE (%)"] < 1.5
