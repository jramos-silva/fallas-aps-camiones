"""Baja y lee los datos de Scania desde UCI."""
import os
import urllib.request
import zipfile

import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/421/aps+failure+at+scania+trucks.zip"
CARPETA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "datos")
ENTRENAMIENTO = "aps_failure_training_set.csv"
PRUEBA = "aps_failure_test_set.csv"
LINEAS_DE_LICENCIA = 20


def descargar():
    if all(os.path.exists(os.path.join(CARPETA, n)) for n in (ENTRENAMIENTO, PRUEBA)):
        return
    os.makedirs(CARPETA, exist_ok=True)
    destino = os.path.join(CARPETA, "aps.zip")
    urllib.request.urlretrieve(URL, destino)
    with zipfile.ZipFile(destino) as z:
        for nombre in (ENTRENAMIENTO, PRUEBA):
            z.extract(nombre, CARPETA)


def leer(nombre):
    # y = True cuando la falla era del APS; los 'na' quedan vacios
    df = pd.read_csv(os.path.join(CARPETA, nombre), skiprows=LINEAS_DE_LICENCIA, na_values="na")
    return df.drop(columns="class"), df["class"] == "pos"
