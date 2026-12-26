"""El modelo del proyecto, el que gano en comparar.py."""
from sklearn.ensemble import HistGradientBoostingClassifier


def crear_modelo(semilla):
    return HistGradientBoostingClassifier(
        learning_rate=0.03, max_iter=500, min_samples_leaf=50, l2_regularization=1.0,
        random_state=semilla)
