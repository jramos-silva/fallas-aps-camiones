"""Entrena el modelo y lo compara con no revisar nunca y revisar todos."""
import os

import matplotlib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from fallas_aps.costo import costo_total, mejor_umbral
from fallas_aps.datos import ENTRENAMIENTO, PRUEBA, descargar, leer

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SALIDA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultados")
SEMILLA = 42


def miles(valor):
    return f"{valor:,.0f}".replace(",", ".")


def graficar(reales, probabilidades, umbral):
    umbrales = np.logspace(-4, np.log10(0.9), 200)
    costos = [costo_total(reales, probabilidades >= u) for u in umbrales]
    fig, eje = plt.subplots(figsize=(8, 4.5))
    eje.plot(umbrales, costos, color="#1f4e79", linewidth=2)
    marcas = ((umbral, f"umbral elegido ({umbral:.4f})", "#2e7d32", "left"), (0.5, "umbral 0,5", "#c62828", "right"))
    for valor, nombre, color, lado in marcas:
        costo = costo_total(reales, probabilidades >= valor)
        eje.scatter([valor], [costo], color=color, zorder=3)
        eje.annotate(f"{nombre}\ncosto {miles(costo)}", (valor, costo), textcoords="offset points",
                     xytext=(0, 24), ha=lado, color=color)
    eje.set_xscale("log")
    eje.set_ylim(0, max(costos) * 1.15)
    eje.set_xlabel("Probabilidad de falla desde la que se revisa el camión (escala logarítmica)")
    eje.set_ylabel("Costo en validación cruzada")
    eje.set_title("El mismo modelo cuesta muy distinto según dónde se corta")
    eje.yaxis.set_major_formatter(lambda v, _: miles(v))
    eje.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(SALIDA, "costo_por_umbral.png"), dpi=150)
    plt.close(fig)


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
    graficar(y, prob_validacion, umbral)
    print(texto)


if __name__ == "__main__":
    main()
