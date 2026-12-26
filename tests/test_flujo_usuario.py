"""Pruebas funcionales: el flujo completo que sigue el usuario en la aplicación.

Cada test reproduce las acciones del usuario (cargar CSV, entrenar, guardar,
cargar, predecir, reentrenar) y comprueba el resultado esperado.
"""

import numpy as np
import pandas as pd
import pytest

from src.data_loader import load_demand_csv, split_train_test
from src.features import build_features
from src.model_io import ModelLoadError, load_model, save_model
from src.model_lifecycle import ModelRetrainingError, retrain_model_from_csv
from src.models import train_and_evaluate_models


def entrenar_desde_csv(ruta_csv, nombre="Ridge Regression"):
    """Acciones del usuario: cargar CSV -> preparar datos -> entrenar un modelo."""
    df = load_demand_csv(ruta_csv)
    datos = build_features(df)
    X_train, X_test, y_train, y_test, _ = split_train_test(datos)
    modelos, metricas, predicciones = train_and_evaluate_models(
        X_train, X_test, y_train, y_test, [nombre]
    )
    return modelos[nombre], metricas, X_test, y_test


def test_flujo_completo_cargar_entrenar_guardar_cargar_predecir(csv_demanda, tmp_path):
    modelo, metricas, X_test, y_test = entrenar_desde_csv(csv_demanda)
    # Resultado esperado: la serie de prueba es casi perfecta, el MAPE debe ser bajo
    assert metricas["MAPE (%)"].iloc[0] < 2.0

    ruta = save_model(modelo, tmp_path / "ridge.joblib", model_name="Ridge",
                      features=list(X_test.columns))
    modelo_cargado, meta = load_model(ruta)

    # El modelo recuperado de disco predice exactamente lo mismo que el original
    assert np.allclose(modelo.predict(X_test), modelo_cargado.predict(X_test))
    assert meta["caracteristicas"] == list(X_test.columns)


def test_prediccion_con_columnas_incorrectas_da_error(csv_demanda):
    modelo, _, X_test, _ = entrenar_desde_csv(csv_demanda)
    X_mal = X_test.drop(columns=[X_test.columns[0]])  # falta una variable
    with pytest.raises(ValueError):
        modelo.predict(X_mal)


def test_cargar_archivo_que_no_es_csv_da_error(tmp_path):
    ruta = tmp_path / "imagen.csv"
    ruta.write_bytes(bytes(range(256)))  # contenido binario, no es un CSV válido
    with pytest.raises(Exception):
        load_demand_csv(ruta)


def test_csv_con_demanda_no_numerica_se_limpia(tmp_path):
    ruta = tmp_path / "texto.csv"
    ruta.write_text(
        "fecha,demanda\n2026-01-01 00:00,100\n2026-01-01 01:00,error\n2026-01-01 02:00,300\n"
    )
    df = load_demand_csv(ruta)
    assert pd.api.types.is_numeric_dtype(df["demanda"])
    assert df["demanda"].isna().sum() == 0


def test_cargar_modelo_desde_csv_en_vez_de_modelo_da_error(csv_demanda):
    with pytest.raises(ModelLoadError):
        load_model(csv_demanda)  # el usuario elige un .csv en lugar de un modelo


def test_reentrenar_modelo_con_nuevo_csv(csv_demanda, tmp_path):
    modelo, metricas, X_test, _ = entrenar_desde_csv(csv_demanda)
    ruta_modelo = save_model(modelo, tmp_path / "base.joblib",
                             metrics=metricas.iloc[0].drop("Modelo").to_dict())
    resultado = retrain_model_from_csv(
        csv_demanda,
        model_path=ruta_modelo,
        state_file=tmp_path / "activo.json",
        output_path=tmp_path / "reentrenado.joblib",
    )
    assert hasattr(resultado["retrained_model"], "predict")
    assert (tmp_path / "reentrenado.joblib").exists()


def test_reentrenar_con_csv_inexistente_da_error(tmp_path):
    with pytest.raises(ModelRetrainingError):
        retrain_model_from_csv(tmp_path / "no_existe.csv", state_file=tmp_path / "activo.json")


RUTA_DATOS_REE = "data/demanda_ree.csv"


@pytest.mark.skipif(not __import__("os").path.exists(RUTA_DATOS_REE), reason="falta el dataset de REE")
def test_entrenar_con_datos_reales_de_ree():
    # Acción del usuario: cargar el CSV real descargado de REE y entrenar
    modelo, metricas, X_test, y_test = entrenar_desde_csv(RUTA_DATOS_REE, "Regresión Lineal")
    # Resultado esperado: predicciones para todo el periodo de validación y un error razonable
    assert len(modelo.predict(X_test)) == len(y_test)
    assert metricas["MAPE (%)"].iloc[0] < 5.0
