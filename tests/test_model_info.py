"""Pruebas unitarias para el módulo de información de modelos (src/model_info.py)."""

import numpy as np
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
    assert info["n_caracteristicas"] == 3
    assert set(info["importancia_variables"].keys()) == {"hora", "lag_1", "lag_24"}
    assert "Ridge Demanda" in format_model_info_text(info)


def test_get_feature_importances_random_forest():
    rng = np.random.default_rng(11)
    X = rng.normal(size=(40, 2))
    y = 5.0 * X[:, 0] + 0.1 * X[:, 1]
    rf = RandomForestRegressor(n_estimators=10, random_state=42).fit(X, y)

    imp = get_feature_importances(rf, feature_names=["var_a", "var_b"])
    assert set(imp.keys()) == {"var_a", "var_b"}
    assert imp["var_a"] > imp["var_b"]


def test_get_model_info_objeto_invalido():
    with pytest.raises(ValueError):
        get_model_info("no_es_un_modelo")
