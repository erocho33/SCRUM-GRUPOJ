"""Pruebas unitarias para el módulo de curva de demanda prevista (src/forecast.py)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from src.features import build_features
from src.forecast import (
    forecast_from_dataframe,
    generate_forecast_curve,
    resample_forecast_curve,
    summarize_forecast_curve,
)


def test_generate_forecast_curve_tres_curvas():
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [2.0, 4.0, 6.0, 8.0]})
    y = pd.Series([10.0, 20.0, 30.0, 40.0])
    y_prog = pd.Series([11.0, 19.0, 31.0, 39.0])
    model = LinearRegression().fit(X, y)
    dates = pd.date_range("2025-01-01", periods=4, freq="h")

    curve = generate_forecast_curve(model, X, dates=dates, y_real=y, y_programada=y_prog)
    assert list(curve.columns) == [
        "fecha",
        "demanda_prevista",
        "demanda_real",
        "error_absoluto",
        "demanda_programada",
    ]
    assert len(curve) == 4
    np.testing.assert_allclose(curve["demanda_prevista"], [10.0, 20.0, 30.0, 40.0], atol=1e-6)

    summary = summarize_forecast_curve(curve)
    assert summary["MAE"] == 0.0
    assert summary["prevista_media"] == 25.0


def test_forecast_from_dataframe_con_programada_y_granularidad():
    dates = pd.date_range("2025-01-01", periods=72, freq="h")
    demanda = 20000.0 + 500.0 * np.sin(np.arange(72) * 2 * np.pi / 24.0)
    df = pd.DataFrame(
        {
            "Hora": dates,
            "Real": demanda,
            "Programada": demanda + 100.0,
        }
    )

    df_train = df.rename(columns={"Hora": "fecha", "Real": "demanda"})[["fecha", "demanda"]]
    feat = build_features(df_train, date_col="fecha", target_col="demanda", horizon="corto")
    feature_cols = [c for c in feat.columns if c not in ("fecha", "demanda")]
    model = LinearRegression().fit(feat[feature_cols], feat["demanda"])

    curve_hourly = forecast_from_dataframe(
        model,
        df,
        date_col="Hora",
        target_col="Real",
        programmed_col="Programada",
        granularity="1h",
    )
    assert {"fecha", "demanda_prevista", "demanda_real", "demanda_programada"}.issubset(
        set(curve_hourly.columns)
    )

    curve_daily = resample_forecast_curve(curve_hourly, granularity="1D")
    assert len(curve_daily) < len(curve_hourly)
    assert len(curve_daily) >= 2


def test_generate_forecast_curve_y_granularidad_errores():
    with pytest.raises(ValueError):
        generate_forecast_curve("invalido", pd.DataFrame({"a": [1]}))
    with pytest.raises(ValueError):
        generate_forecast_curve(LinearRegression(), pd.DataFrame())
    with pytest.raises(ValueError):
        resample_forecast_curve(
            pd.DataFrame({"fecha": pd.date_range("2025-01-01", periods=2, freq="h"), "demanda_prevista": [1, 2]}),
            granularity="invalida",
        )
