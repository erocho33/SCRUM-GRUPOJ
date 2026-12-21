"""Pruebas unitarias para el módulo de curva de demanda prevista (src/forecast.py)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from src.forecast import (
    forecast_from_dataframe,
    generate_forecast_curve,
    summarize_forecast_curve,
)


def test_generate_forecast_curve_con_fechas_y_real():
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [2.0, 4.0, 6.0, 8.0]})
    y = pd.Series([10.0, 20.0, 30.0, 40.0])
    model = LinearRegression().fit(X, y)
    dates = pd.date_range("2025-01-01", periods=4, freq="h")

    curve = generate_forecast_curve(model, X, dates=dates, y_real=y)
    assert list(curve.columns) == ["fecha", "demanda_prevista", "demanda_real", "error_absoluto"]
    assert len(curve) == 4
    np.testing.assert_allclose(curve["demanda_prevista"], [10.0, 20.0, 30.0, 40.0], atol=1e-6)

    summary = summarize_forecast_curve(curve)
    assert summary["MAE"] == 0.0
    assert summary["prevista_media"] == 25.0


def test_forecast_from_dataframe_pipeline_completo():
    dates = pd.date_range("2025-01-01", periods=60, freq="h")
    df = pd.DataFrame(
        {
            "fecha": dates,
            "demanda": 20000.0 + 500.0 * np.sin(np.arange(60) * 2 * np.pi / 24.0),
        }
    )
    from src.features import build_features

    feat = build_features(df, date_col="fecha", target_col="demanda", horizon="corto")
    feature_cols = [c for c in feat.columns if c not in ("fecha", "demanda")]
    model = LinearRegression().fit(feat[feature_cols], feat["demanda"])

    curve = forecast_from_dataframe(model, df, date_col="fecha", target_col="demanda")
    assert not curve.empty
    assert "fecha" in curve.columns
    assert "demanda_prevista" in curve.columns
    assert "demanda_real" in curve.columns


def test_generate_forecast_curve_errores():
    with pytest.raises(ValueError):
        generate_forecast_curve("invalido", pd.DataFrame({"a": [1]}))
    with pytest.raises(ValueError):
        generate_forecast_curve(LinearRegression(), pd.DataFrame())
