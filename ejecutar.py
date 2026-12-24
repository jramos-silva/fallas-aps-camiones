"""Entrena el modelo y lo compara con no revisar nunca y revisar todos."""
import os

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from fallas_aps.costo import costo_total, mejor_umbral
from fallas_aps.datos import ENTRENAMIENTO, PRUEBA, descargar, leer

SALIDA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultados")
SEMILLA = 42


def main():
    descargar()
    X, y = leer(ENTRENAMIENTO)
    X_prueba, y_prueba = leer(PRUEBA)

    modelo = HistGradientBoostingClassifier(random_state=SEMILLA)
    # el umbral sale solo del entrenamiento; la prueba no se toca
    pliegues = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    prob_validacion = cross_val_predict(modelo, X, y, cv=pliegues, method="predict_proba")[:, 1]
    umbral = mejor_umbral(y, prob_validacion)
    prob = modelo.fit(X, y).predict_proba(X_prueba)[:, 1]

    estrategias = {
        "No revisar nunca": np.zeros(len(y_prueba), dtype=bool),
        "Revisar todos": np.ones(len(y_prueba), dtype=bool),
        "Modelo, umbral 0,5": prob >= 0.5,
        f"Modelo, umbral por costo ({umbral:.4f})": prob >= umbral,
    }
    lineas = [f"Prueba: {len(y_prueba)} camiones, {int(y_prueba.sum())} con falla del APS.", "",
              "| Estrategia | Falsas alarmas | Fallas no detectadas | Costo |", "|---|---|---|---|"]
    for nombre, alertas in estrategias.items():
        falsas = int(np.sum(alertas & ~y_prueba))
        perdidas = int(np.sum(~alertas & y_prueba))
        lineas.append(f"| {nombre} | {falsas} | {perdidas} | {costo_total(y_prueba, alertas)} |")

    texto = "\n".join(lineas)
    os.makedirs(SALIDA, exist_ok=True)
    with open(os.path.join(SALIDA, "metricas.md"), "w", encoding="utf-8") as fh:
        fh.write(texto + "\n")
    print(texto)


if __name__ == "__main__":
    main()
