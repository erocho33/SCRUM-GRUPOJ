"""Pruebas unitarias para el módulo de información de modelos (src/model_info.py)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from src.model_info import format_model_info_text, get_feature_importances, get_model_info


def test_get_model_info_ridge_con_metadatos():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(30, 3))
    y = X @ np.array([3.0, -1.0, 0.5]) + 100.0
    model = Ridge(alpha=0.5, random_state=42).fit(X, y)

    info = get_model_info(
        model,
        metadata={
            "nombre_modelo": "Ridge Demanda",
            "paso_temporal": "1 hora (corto plazo)",
            "variable_observada": "demanda (MW)",
            "metricas": {"MAE": 0.1, "RMSE": 0.2, "MAPE (%)": 0.05},
            "caracteristicas": ["hora", "lag_1", "lag_24"],
        },
    )

    assert info["nombre_modelo"] == "Ridge Demanda"
    assert info["metodo_predictivo"] == "Ridge"
    assert info["hiperparametros"]["alpha"] == 0.5
    assert info["metrica_general"] == {"nombre": "MAPE (%)", "valor": 0.05}
    assert info["n_caracteristicas"] == 3
    assert set(info["importancia_variables"].keys()) == {"hora", "lag_1", "lag_24"}
    text = format_model_info_text(info)
    assert "Ridge Demanda" in text
    assert "Métrica general: MAPE (%): 0.05" in text


def test_get_model_info_dataframe_sin_metadatos_evita_error_numpy():
    """Comprueba que feature_names_in_ (array NumPy) no provoca error de verdad ambigua."""
    rng = np.random.default_rng(15)
    X = pd.DataFrame(rng.normal(size=(30, 3)), columns=["hora", "lag_1", "lag_24"])
    y = pd.Series(2.0 * X["hora"] + 3.0 * X["lag_1"] + 50.0)
    model = Ridge(alpha=1.0, random_state=42).fit(X, y)

    info = get_model_info(model)
    assert info["caracteristicas"] == ["hora", "lag_1", "lag_24"]
    assert info["n_caracteristicas"] == 3
    assert set(info["importancia_variables"].keys()) == {"hora", "lag_1", "lag_24"}


def test_get_feature_importances_random_forest():
    rng = np.random.default_rng(11)
    X = pd.DataFrame(rng.normal(size=(40, 2)), columns=["var_a", "var_b"])
    y = 5.0 * X["var_a"] + 0.1 * X["var_b"]
    rf = RandomForestRegressor(n_estimators=10, random_state=42).fit(X, y)

    imp = get_feature_importances(rf)
    assert set(imp.keys()) == {"var_a", "var_b"}
    assert imp["var_a"] > imp["var_b"]


def test_get_model_info_objeto_invalido():
    with pytest.raises(ValueError):
        get_model_info("no_es_un_modelo")
