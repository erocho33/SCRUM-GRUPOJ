"""Pruebas unitarias del módulo src/features.py."""

from src.features import add_calendar_features, add_lag_and_rolling_features, build_features


def test_variables_de_calendario(df_demanda):
    datos = add_calendar_features(df_demanda)
    assert datos["hora"].between(0, 23).all()
    assert datos["dia_semana"].between(0, 6).all()
    assert set(datos["es_fin_semana"].unique()) <= {0, 1}


def test_lag_1_es_el_valor_anterior(df_demanda):
    datos = add_lag_and_rolling_features(df_demanda, lags=[1], windows=[3])
    assert datos["lag_1"].iloc[5] == df_demanda["demanda"].iloc[4]


def test_media_movil_no_usa_el_valor_actual(df_demanda):
    # Si usara el valor actual habría fuga de datos (data leakage)
    datos = add_lag_and_rolling_features(df_demanda, lags=[1], windows=[3])
    esperado = df_demanda["demanda"].iloc[2:5].mean()
    assert abs(datos["rolling_mean_3"].iloc[5] - esperado) < 1e-9


def test_build_features_horizonte_corto(df_demanda):
    datos = build_features(df_demanda, horizon="corto")
    assert "lag_1" in datos.columns
    assert datos.isna().sum().sum() == 0


def test_build_features_horizonte_medio(df_demanda):
    datos = build_features(df_demanda, horizon="medio")
    assert "lag_168" in datos.columns
    assert "lag_1" not in datos.columns
