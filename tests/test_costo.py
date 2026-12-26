import unittest

import numpy as np

from fallas_aps.costo import costo_total, mejor_umbral


class CostoTotal(unittest.TestCase):
    def test_cada_error_tiene_su_costo(self):
        self.assertEqual(costo_total([0, 0, 1, 1], [1, 0, 0, 1]), 10 + 500)

    def test_sin_errores_no_cuesta(self):
        self.assertEqual(costo_total([0, 1], [0, 1]), 0)


class MejorUmbral(unittest.TestCase):
    def test_separa_perfecto(self):
        self.assertEqual(mejor_umbral([0, 0, 1], [0.1, 0.2, 0.9]), 0.9)

    def test_conviene_una_falsa_alarma_antes_que_perder_una_falla(self):
        self.assertEqual(mejor_umbral([1, 0, 1], [0.9, 0.5, 0.3]), 0.3)

    def test_empates_van_juntos(self):
        self.assertEqual(mejor_umbral([1, 0], [0.5, 0.5]), 0.5)

    def test_sin_fallas_no_alerta(self):
        self.assertEqual(mejor_umbral([0, 0], [0.1, 0.2]), np.inf)

    def test_falla_barata_sube_el_umbral(self):
        reales, prob = [1, 0, 0, 1], [0.9, 0.5, 0.4, 0.3]
        self.assertEqual(mejor_umbral(reales, prob, costo_falla=500), 0.3)
        self.assertEqual(mejor_umbral(reales, prob, costo_falla=15), 0.9)


if __name__ == "__main__":
    unittest.main()
