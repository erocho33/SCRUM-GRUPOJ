"""Descarga la demanda eléctrica real de la API de REE (REData) y la guarda en un CSV horario.

La API da la demanda real cada 5 minutos y solo deja pedir un día por consulta,
así que se piden los días uno a uno y luego se hace la media de cada hora.

Uso: python scripts/descargar_datos_ree.py
"""

import json
import time
import urllib.request
from datetime import date, timedelta

import pandas as pd

URL = "https://apidatos.ree.es/es/datos/demanda/demanda-tiempo-real"
INICIO = date(2026, 6, 1)
FIN = date(2026, 11, 30)
SALIDA = "data/demanda_ree.csv"


def descargar_dia(dia):
    """Devuelve una lista de (fecha, demanda) con la demanda real de un día."""
    url = (
        f"{URL}?start_date={dia}T00:00&end_date={dia}T23:59&time_trunc=hour"
    )
    with urllib.request.urlopen(url, timeout=30) as respuesta:
        datos = json.load(respuesta)

    for serie in datos["included"]:
        if serie["attributes"]["title"] == "Real":
            return [
                (v["datetime"][:19], v["value"])
                for v in serie["attributes"]["values"]
            ]
    return []


def main():
    filas = []
    dia = INICIO
    while dia <= FIN:
        try:
            filas += descargar_dia(dia)
            print(f"{dia} ok")
        except Exception as error:
            print(f"{dia} error: {error}")
        dia += timedelta(days=1)
        time.sleep(0.5)  # para no saturar la API

    df = pd.DataFrame(filas, columns=["fecha", "demanda"])
    df["fecha"] = pd.to_datetime(df["fecha"])

    # pasar de datos cada 5 minutos a la media de cada hora
    df = df.set_index("fecha").resample("h").mean().round(1).reset_index()
    df = df.dropna()

    df.to_csv(SALIDA, index=False)
    print(f"Guardadas {len(df)} horas en {SALIDA}")


if __name__ == "__main__":
    main()
