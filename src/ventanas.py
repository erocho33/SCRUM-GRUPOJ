"""Separación de los datos en ventanas temporales incrementales (tarea #47).

En cada incremento la ventana de entrenamiento crece y después vienen la de
validación y la de test, siempre en orden de fechas y nunca al azar:

    Incremento 1: [entrenamiento][validación][test]
    Incremento 2: [entrenamiento       ][validación][test]
"""

from typing import Dict, List

import pandas as pd


def crear_ventanas_incrementales(
    df: pd.DataFrame,
    dias_entrenamiento: int = 30,
    dias_validacion: int = 7,
    dias_test: int = 7,
    date_col: str = "fecha",
) -> List[Dict[str, pd.DataFrame]]:
    """Divide los datos en incrementos con entrenamiento, validación y test.

    Args:
        df: Datos ya preprocesados, con la columna de fecha.
        dias_entrenamiento: Días que crece el entrenamiento en cada incremento.
        dias_validacion: Días de validación, justo después del entrenamiento.
        dias_test: Días de test, justo después de la validación.
        date_col: Nombre de la columna de fecha.

    Returns:
        Lista de incrementos. Cada uno tiene "entrenamiento", "validacion" y "test".

    Raises:
        ValueError: Si un tamaño no es válido o no hay datos para un incremento.
    """
    tamanos = (dias_entrenamiento, dias_validacion, dias_test)
    if any(dias <= 0 for dias in tamanos):
        raise ValueError("Los tamaños de las ventanas tienen que ser mayores que 0.")
    if df.empty:
        raise ValueError("No hay datos para separar.")

    datos = df.sort_values(date_col).reset_index(drop=True)
    fechas = datos[date_col]
    inicio = fechas.iloc[0]
    # El último registro también cuenta, por eso se suma un paso de tiempo
    fin = fechas.iloc[-1] + fechas.diff().median() if len(datos) > 1 else inicio

    incrementos = []
    numero = 1
    while True:
        fin_entrenamiento = inicio + pd.Timedelta(days=dias_entrenamiento * numero)
        fin_validacion = fin_entrenamiento + pd.Timedelta(days=dias_validacion)
        fin_test = fin_validacion + pd.Timedelta(days=dias_test)
        if fin_test > fin:
            break

        incremento = {
            "entrenamiento": datos[fechas < fin_entrenamiento],
            "validacion": datos[(fechas >= fin_entrenamiento) & (fechas < fin_validacion)],
            "test": datos[(fechas >= fin_validacion) & (fechas < fin_test)],
        }
        # Si falta un trozo entero de datos, ese incremento no sirve
        if all(len(parte) > 0 for parte in incremento.values()):
            incrementos.append(incremento)
        numero += 1

    if not incrementos:
        dias_datos = (fin - inicio).total_seconds() / 86400
        raise ValueError(
            f"No hay datos suficientes: hacen falta al menos {sum(tamanos)} días "
            f"y el archivo tiene {dias_datos:.0f}."
        )
    return incrementos


def resumen_ventanas(incrementos: List[Dict[str, pd.DataFrame]]) -> pd.DataFrame:
    """Devuelve una tabla con las filas de cada conjunto en cada incremento."""
    return pd.DataFrame(
        [
            {
                "Incremento": numero,
                "Entrenamiento": len(incremento["entrenamiento"]),
                "Validación": len(incremento["validacion"]),
                "Test": len(incremento["test"]),
            }
            for numero, incremento in enumerate(incrementos, start=1)
        ]
    )
