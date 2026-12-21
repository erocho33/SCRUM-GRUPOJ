"""Pruebas unitarias del módulo src/models.py."""

import numpy as np
import pytest

from src.data_loader import split_train_test
from src.features import build_features
from src.models import compute_metrics, train_and_evaluate_models


def test_metricas_prediccion_perfecta():
    real = np.array([100.0, 200.0, 300.0])
    m = compute_metrics(real, real)
    assert m["MAE"] == 0
    assert m["RMSE"] == 0
    assert m["MAPE (%)"] == 0


def test_mape_se_calcula_bien():
    real = np.array([100.0, 200.0])
    pred = np.array([110.0, 180.0])  # errores del 10 % y del 10 %
    m = compute_metrics(real, pred)
    assert m["MAPE (%)"] == pytest.approx(10.0)


def test_entrena_modelos_y_ordena_por_mape(df_demanda):
    datos = build_features(df_demanda)
    X_train, X_test, y_train, y_test, _ = split_train_test(datos)
    modelos, metricas, predicciones = train_and_evaluate_models(
        X_train, X_test, y_train, y_test, ["Regresión Lineal", "Ridge Regression"]
    )
    assert len(modelos) == 2
    assert metricas["MAPE (%)"].is_monotonic_increasing
    assert len(predicciones["Ridge Regression"]) == len(y_test)


def test_modelo_desconocido_da_error(df_demanda):
    datos = build_features(df_demanda)
    X_train, X_test, y_train, y_test, _ = split_train_test(datos)
    with pytest.raises(ValueError):
        train_and_evaluate_models(X_train, X_test, y_train, y_test, ["Modelo inventado"])


def test_lista_vacia_da_error(df_demanda):
    datos = build_features(df_demanda)
    X_train, X_test, y_train, y_test, _ = split_train_test(datos)
    with pytest.raises(ValueError):
        train_and_evaluate_models(X_train, X_test, y_train, y_test, [])
