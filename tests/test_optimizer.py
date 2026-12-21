"""Pruebas unitarias para el módulo de optimización de hiperparámetros (src/optimizer.py)."""

import numpy as np
import pandas as pd
import pytest

from src.optimizer import optimize_all_models, optimize_model


def test_optimize_model_ridge():
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(50, 3)), columns=["f1", "f2", "f3"])
    y = pd.Series(2.0 * X["f1"] - 1.5 * X["f2"] + 50.0)

    res = optimize_model(
        "Ridge Regression",
        X.iloc[:40],
        y.iloc[:40],
        X.iloc[40:],
        y.iloc[40:],
        param_grid={"alpha": [0.1, 10.0]},
        cv_splits=3,
    )
    assert "alpha" in res["best_params"]
    assert res["metrics"]["MAE"] < 1.0
    assert len(res["predictions"]) == 10


def test_optimize_all_models_lineales():
    rng = np.random.default_rng(9)
    X = pd.DataFrame(rng.normal(size=(50, 2)), columns=["f1", "f2"])
    y = pd.Series(3.0 * X["f1"] + 100.0)

    best_models, results_df, best_params = optimize_all_models(
        X.iloc[:40],
        X.iloc[40:],
        y.iloc[:40],
        y.iloc[40:],
        selected_models=["Regresión Lineal", "Ridge Regression"],
        cv_splits=2,
    )
    assert set(best_models.keys()) == {"Regresión Lineal", "Ridge Regression"}
    assert len(results_df) == 2
    assert "MAPE (%)" in results_df.columns
    assert "Ridge Regression" in best_params


def test_optimize_model_invalido():
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
    y = pd.Series([1.0, 2.0, 3.0, 4.0])
    with pytest.raises(ValueError):
        optimize_model("ModeloInexistente", X, y, X, y)
