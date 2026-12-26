"""Compara otros modelos y otras formas de tratar los vacios.

El ganador se elige por el costo en validacion cruzada; la prueba solo se reporta.
"""
import os

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from ejecutar import SALIDA, SEMILLA, miles
from fallas_aps.costo import costo_total, mejor_umbral
from fallas_aps.datos import ENTRENAMIENTO, PRUEBA, descargar, leer


def bosque(imputador):
    return make_pipeline(imputador, RandomForestClassifier(
        n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=SEMILLA))


def candidatos():
    mediana = SimpleImputer(strategy="median")
    return {
        "Boosting con valores por defecto": HistGradientBoostingClassifier(random_state=SEMILLA),
        "Boosting, vacíos con la mediana": make_pipeline(
            SimpleImputer(strategy="median"), HistGradientBoostingClassifier(random_state=SEMILLA)),
        "Boosting más lento y regularizado": HistGradientBoostingClassifier(
            learning_rate=0.03, max_iter=500, min_samples_leaf=50, l2_regularization=1.0,
            random_state=SEMILLA),
        "Random forest, mediana": bosque(mediana),
        "Random forest, mediana y marca de vacío": bosque(SimpleImputer(strategy="median", add_indicator=True)),
        "Random forest, vacíos como -1": bosque(SimpleImputer(strategy="constant", fill_value=-1)),
        "Regresión logística": make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True), FunctionTransformer(np.log1p),
            StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)),
    }


def main():
    descargar()
    X, y = leer(ENTRENAMIENTO)
    X_prueba, y_prueba = leer(PRUEBA)
    pliegues = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)

    filas = []
    for nombre, modelo in candidatos().items():
        validacion = cross_val_predict(modelo, X, y, cv=pliegues, method="predict_proba")[:, 1]
        umbral = mejor_umbral(y, validacion)
        alertas = modelo.fit(X, y).predict_proba(X_prueba)[:, 1] >= umbral
        filas.append((costo_total(y, validacion >= umbral), nombre, umbral,
                      int(np.sum(alertas & ~y_prueba)), int(np.sum(~alertas & y_prueba)),
                      costo_total(y_prueba, alertas)))
        print(nombre, filas[-1], flush=True)

    lineas = ["| Modelo | Costo en validación | Umbral | Falsas alarmas | Fallas no detectadas | Costo en prueba |",
              "|---|---|---|---|---|---|"]
    for validacion, nombre, umbral, falsas, perdidas, prueba in sorted(filas):
        lineas.append(f"| {nombre} | {miles(validacion)} | {umbral:.4f} | {miles(falsas)} "
                      f"| {perdidas} | {miles(prueba)} |")

    texto = "\n".join(lineas)
    os.makedirs(SALIDA, exist_ok=True)
    with open(os.path.join(SALIDA, "modelos.md"), "w", encoding="utf-8") as fh:
        fh.write(texto + "\n")
    print(texto)


if __name__ == "__main__":
    main()
