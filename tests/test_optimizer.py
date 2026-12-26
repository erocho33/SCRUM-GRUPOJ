"""Pruebas unitarias para el módulo de optimización de hiperparámetros (src/optimizer.py)."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from src.data_loader import load_demand_csv
from src.features import build_features
from src.optimizer import (
    generate_incremental_windows,
    optimize_all_models,
    optimize_model,
    optimize_model_incremental,
)


def test_generate_incremental_windows_tres_subconjuntos_disjuntos():
    df = pd.DataFrame({"x": np.arange(100), "y": np.arange(100) * 2.0})
    split = generate_incremental_windows(df, train_size=40, val_size=20, test_size=20)

    assert split["n_incrementos"] == 2
    assert split["resumen_incrementos"][0] == {
        "incremento": 1,
        "filas_train": 40,
        "filas_val": 20,
        "filas_test": 20,
    }
    assert split["resumen_incrementos"][1] == {
        "incremento": 2,
        "filas_train": 60,
        "filas_val": 20,
        "filas_test": 20,
    }
    # Comprobar orden cronológico estricto sin solapamiento
    w0 = split["windows"][0]
    assert w0["train"]["x"].max() < w0["val"]["x"].min()
    assert w0["val"]["x"].max() < w0["test"]["x"].min()


def test_generate_incremental_windows_datos_insuficientes_da_error():
    df = pd.DataFrame({"x": np.arange(30)})
    with pytest.raises(ValueError, match="Datos insuficientes"):
        generate_incremental_windows(df, train_size=20, val_size=10, test_size=10)


def test_optimize_model_incremental_con_datos_reales_ree():
    ree_csv = Path("data/demanda_ree.csv")
    df_clean = load_demand_csv(ree_csv)
    df_feat = build_features(df_clean.iloc[:600], date_col="fecha", target_col="demanda", horizon="corto")

    res = optimize_model_incremental(
        Ridge(),
        df_feat,
        train_size=300,
        val_size=72,
        test_size=72,
        param_grid={"alpha": [0.1, 1.0, 10.0]},
    )

    assert res["n_incrementos"] >= 2
    assert "alpha" in res["best_params"]
    assert res["metricas_test"]["MAPE (%)"] < 5.0
    assert len(res["metricas_por_incremento"]) == res["n_incrementos"]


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
