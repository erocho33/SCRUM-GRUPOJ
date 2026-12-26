"""Pruebas de integración de src/model_lifecycle.py (activar modelos)."""

import pytest
from sklearn.linear_model import LinearRegression

from src.model_io import save_model
from src.model_lifecycle import (
    ModelActivationError,
    activate_model,
    deactivate_model,
    get_active_model,
    get_active_model_info,
)


def guardar_modelo(ruta):
    modelo = LinearRegression()
    modelo.fit([[1], [2]], [1, 2])
    return save_model(modelo, ruta, model_name=ruta.stem)


def test_activar_un_modelo(tmp_path):
    estado = tmp_path / "state" / "activo.json"
    ruta = guardar_modelo(tmp_path / "m1.joblib")
    registro = activate_model(ruta, state_file=estado)
    assert estado.exists()
    assert registro["nombre_modelo"] == "m1"
    modelo, meta = get_active_model(state_file=estado)
    assert hasattr(modelo, "predict")


def test_activar_otro_guarda_historial(tmp_path):
    estado = tmp_path / "activo.json"
    activate_model(guardar_modelo(tmp_path / "m1.joblib"), state_file=estado)
    registro = activate_model(guardar_modelo(tmp_path / "m2.joblib"), state_file=estado)
    assert registro["nombre_modelo"] == "m2"
    assert registro["history"][-1]["nombre_modelo"] == "m1"


def test_activar_modelo_inexistente_da_error(tmp_path):
    with pytest.raises(ModelActivationError):
        activate_model(tmp_path / "no_existe.joblib", state_file=tmp_path / "activo.json")


def test_desactivar_modelo(tmp_path):
    estado = tmp_path / "activo.json"
    activate_model(guardar_modelo(tmp_path / "m1.joblib"), state_file=estado)
    assert deactivate_model(state_file=estado) is True
    assert get_active_model_info(state_file=estado) is None
    assert deactivate_model(state_file=estado) is False
