"""Pruebas unitarias del módulo src/data_loader.py."""

import pandas as pd
import pytest

from src.data_loader import create_time_features, load_demand_csv, split_train_test


def test_carga_csv_correcto(csv_demanda):
    df = load_demand_csv(csv_demanda)
    assert len(df) == 240
    assert "fecha" in df.columns
    assert "demanda" in df.columns


def test_carga_csv_con_punto_y_coma(tmp_path):
    ruta = tmp_path / "ree.csv"
    ruta.write_text("fecha;demanda\n2026-01-01 00:00;25000\n2026-01-01 01:00;24000\n")
    df = load_demand_csv(ruta)
    assert len(df) == 2


def test_csv_sin_columnas_obligatorias_da_error(tmp_path):
    ruta = tmp_path / "malo.csv"
    ruta.write_text("dia,consumo\n2026-01-01,25000\n")
    with pytest.raises(ValueError):
        load_demand_csv(ruta)


def test_quita_duplicados_y_ordena(tmp_path):
    ruta = tmp_path / "desordenado.csv"
    ruta.write_text(
        "fecha,demanda\n"
        "2026-01-01 02:00,300\n"
        "2026-01-01 00:00,100\n"
        "2026-01-01 00:00,150\n"
        "2026-01-01 01:00,200\n"
    )
    df = load_demand_csv(ruta)
    assert len(df) == 3
    assert df["fecha"].is_monotonic_increasing
    assert df["demanda"].iloc[0] == 150  # se queda con el último duplicado


def test_rellena_huecos_de_demanda(tmp_path):
    ruta = tmp_path / "hueco.csv"
    ruta.write_text("fecha,demanda\n2026-01-01 00:00,100\n2026-01-01 01:00,\n2026-01-01 02:00,300\n")
    df = load_demand_csv(ruta)
    assert df["demanda"].isna().sum() == 0
    assert df["demanda"].iloc[1] == 200  # interpolación lineal


def test_create_time_features_no_deja_nulos(df_demanda):
    datos = create_time_features(df_demanda)
    for col in ["hora", "dia_semana", "mes", "lag_1", "lag_24", "rolling_mean_24"]:
        assert col in datos.columns
    assert datos.isna().sum().sum() == 0


def test_split_respeta_el_orden_temporal(df_demanda):
    datos = create_time_features(df_demanda)
    X_train, X_test, y_train, y_test, fechas_test = split_train_test(datos, test_ratio=0.2)
    assert len(X_train) + len(X_test) == len(datos)
    assert X_train.index.max() < X_test.index.min()
    assert "demanda" not in X_train.columns


def test_split_con_ratio_invalido_da_error(df_demanda):
    datos = create_time_features(df_demanda)
    with pytest.raises(ValueError):
        split_train_test(datos, test_ratio=0.9)
