"""Pruebas de la separación en ventanas incrementales (src/ventanas.py)."""

import pandas as pd
import pytest

from src.ventanas import crear_ventanas_incrementales, resumen_ventanas


def crear_datos(dias):
    fechas = pd.date_range("2026-01-01", periods=dias * 24, freq="h")
    return pd.DataFrame({"fecha": fechas, "demanda": range(len(fechas))})


def test_numero_de_incrementos_y_tamanos():
    # 30+7+7 = 44 días para el primero y 60+7+7 = 74 para el segundo
    incrementos = crear_ventanas_incrementales(crear_datos(74))
    tabla = resumen_ventanas(incrementos)
    assert list(tabla["Entrenamiento"]) == [30 * 24, 60 * 24]
    assert list(tabla["Validación"]) == [7 * 24, 7 * 24]
    assert list(tabla["Test"]) == [7 * 24, 7 * 24]


def test_las_ventanas_van_en_orden_y_no_se_pisan():
    # Los datos entran desordenados a propósito
    datos = crear_datos(80).sample(frac=1, random_state=1)
    for inc in crear_ventanas_incrementales(datos):
        assert inc["entrenamiento"]["fecha"].max() < inc["validacion"]["fecha"].min()
        assert inc["validacion"]["fecha"].max() < inc["test"]["fecha"].min()


def test_se_pueden_cambiar_los_tamanos():
    incrementos = crear_ventanas_incrementales(crear_datos(20), 10, 3, 2)
    assert len(incrementos) == 1
    assert len(incrementos[0]["test"]) == 2 * 24


def test_pocos_datos_da_error_claro():
    with pytest.raises(ValueError, match="No hay datos suficientes"):
        crear_ventanas_incrementales(crear_datos(43))


def test_tamano_cero_da_error():
    with pytest.raises(ValueError, match="mayores que 0"):
        crear_ventanas_incrementales(crear_datos(60), dias_test=0)
