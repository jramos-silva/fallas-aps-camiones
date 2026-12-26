"""Que pasa con la decision si dejar pasar una falla no costara 50 veces una revision."""
import os

import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from ejecutar import SALIDA, SEMILLA, miles
from fallas_aps.costo import COSTO_REVISION_INNECESARIA, costo_total, mejor_umbral
from fallas_aps.datos import ENTRENAMIENTO, PRUEBA, descargar, leer
from fallas_aps.modelo import crear_modelo

PROPORCIONES = (5, 10, 25, 50, 100, 200)


def main():
    descargar()
    X, y = leer(ENTRENAMIENTO)
    X_prueba, y_prueba = leer(PRUEBA)

    modelo = crear_modelo(SEMILLA)
    pliegues = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    prob_validacion = cross_val_predict(modelo, X, y, cv=pliegues, method="predict_proba")[:, 1]
    prob = modelo.fit(X, y).predict_proba(X_prueba)[:, 1]
    umbral_base = mejor_umbral(y, prob_validacion)

    nadie = np.zeros(len(y_prueba), dtype=bool)
    lineas = ["| Una falla cuesta | Umbral | Camiones a revisar | Fallas no detectadas | Costo "
              "| Costo sin modelo | Costo dejando el umbral de 50 |",
              "|---|---|---|---|---|---|---|"]
    for veces in PROPORCIONES:
        falla = veces * COSTO_REVISION_INNECESARIA
        umbral = mejor_umbral(y, prob_validacion, falla)
        alertas = prob >= umbral
        sin_modelo = min(costo_total(y_prueba, nadie, falla), costo_total(y_prueba, ~nadie, falla))
        lineas.append(f"| {veces} revisiones | {umbral:.4f} | {miles(alertas.sum())} "
                      f"| {int(np.sum(~alertas & y_prueba))} "
                      f"| {miles(costo_total(y_prueba, alertas, falla))} | {miles(sin_modelo)} "
                      f"| {miles(costo_total(y_prueba, prob >= umbral_base, falla))} |")

    texto = "\n".join(lineas)
    os.makedirs(SALIDA, exist_ok=True)
    with open(os.path.join(SALIDA, "sensibilidad.md"), "w", encoding="utf-8") as fh:
        fh.write(texto + "\n")
    print(texto)


if __name__ == "__main__":
    main()
