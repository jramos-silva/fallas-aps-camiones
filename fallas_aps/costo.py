"""Lo que cuesta equivocarse."""
import numpy as np

COSTO_REVISION_INNECESARIA = 10   # revisar por las puras
COSTO_FALLA_NO_DETECTADA = 500    # se me paso una falla


def costo_total(reales, alertas, costo_falla=COSTO_FALLA_NO_DETECTADA):
    reales = np.asarray(reales, dtype=bool)
    alertas = np.asarray(alertas, dtype=bool)
    falsas_alarmas = np.sum(~reales & alertas)
    no_detectadas = np.sum(reales & ~alertas)
    return int(falsas_alarmas * COSTO_REVISION_INNECESARIA
               + no_detectadas * costo_falla)


def mejor_umbral(reales, probabilidades, costo_falla=COSTO_FALLA_NO_DETECTADA):
    """Probabilidad desde la que conviene revisar (la que sale mas barata)."""
    reales = np.asarray(reales, dtype=bool)
    probabilidades = np.asarray(probabilidades)
    orden = np.argsort(-probabilidades, kind="stable")
    p, y = probabilidades[orden], reales[orden]
    falsas = np.cumsum(~y)
    no_detectadas = y.sum() - np.cumsum(y)
    costos = falsas * COSTO_REVISION_INNECESARIA + no_detectadas * costo_falla
    # con probabilidades iguales no puedo cortar por la mitad
    cortes = np.flatnonzero(np.append(p[:-1] != p[1:], True))
    mejor = cortes[np.argmin(costos[cortes])]
    if y.sum() * costo_falla < costos[mejor]:
        return np.inf
    return float(p[mejor])
