"""Pruebas unitarias del módulo src/model_io.py (guardar y cargar modelos)."""

import pytest
from sklearn.linear_model import LinearRegression

from src.model_io import (
    ModelLoadError,
    ModelSerializationError,
    list_saved_models,
    load_model,
    save_model,
)


def modelo_entrenado():
    modelo = LinearRegression()
    modelo.fit([[1], [2], [3]], [2, 4, 6])
    return modelo


def test_guardar_y_cargar_joblib(tmp_path):
    ruta = save_model(modelo_entrenado(), tmp_path / "lineal.joblib",
                      model_name="Lineal", metrics={"MAPE (%)": 1.2})
    modelo, meta = load_model(ruta)
    assert modelo.predict([[4]])[0] == pytest.approx(8.0)
    assert meta["nombre_modelo"] == "Lineal"
    assert meta["metricas"]["MAPE (%)"] == 1.2


def test_guardar_y_cargar_pickle(tmp_path):
    ruta = save_model(modelo_entrenado(), tmp_path / "lineal.pkl")
    modelo, meta = load_model(ruta)
    assert meta["formato_serializacion"] == "pickle"


def test_sin_extension_se_guarda_como_joblib(tmp_path):
    ruta = save_model(modelo_entrenado(), tmp_path / "modelo")
    assert ruta.suffix == ".joblib"


def test_no_guarda_objetos_sin_predict(tmp_path):
    with pytest.raises(ModelSerializationError):
        save_model("esto no es un modelo", tmp_path / "x.joblib")


def test_extension_no_soportada(tmp_path):
    with pytest.raises(ModelSerializationError):
        save_model(modelo_entrenado(), tmp_path / "modelo.txt")


def test_cargar_archivo_que_no_existe(tmp_path):
    with pytest.raises(ModelLoadError):
        load_model(tmp_path / "no_existe.joblib")


def test_cargar_archivo_vacio(tmp_path):
    ruta = tmp_path / "vacio.joblib"
    ruta.write_bytes(b"")
    with pytest.raises(ModelLoadError):
        load_model(ruta)


def test_cargar_archivo_corrupto(tmp_path):
    ruta = tmp_path / "roto.pkl"
    ruta.write_bytes(b"esto no es un pickle")
    with pytest.raises(ModelLoadError):
        load_model(ruta)


def test_listar_modelos_guardados(tmp_path):
    save_model(modelo_entrenado(), tmp_path / "a.joblib")
    save_model(modelo_entrenado(), tmp_path / "b.pkl")
    (tmp_path / "notas.txt").write_text("no es un modelo")
    assert len(list_saved_models(tmp_path)) == 2
