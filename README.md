# ¿Reviso este camión o no?

[![CI](https://github.com/jramos-silva/fallas-aps-camiones/actions/workflows/ci.yml/badge.svg)](https://github.com/jramos-silva/fallas-aps-camiones/actions/workflows/ci.yml)

Los camiones Scania tienen un sistema de aire comprimido (APS) que alimenta, entre otras cosas, los frenos y los cambios. Con las lecturas de sus sensores quise decidir cuándo conviene mandar un camión a revisarlo.

Lo interesante es que equivocarse para un lado sale mucho más caro que para el otro: revisar un camión que no tenía nada cuesta 10, y dejar pasar una falla cuesta 500. Así que no me fijé en el porcentaje de aciertos, sino en el costo total.

En los 16.000 casos de prueba, el costo pasa de 156.250 (revisar todos, que sin modelo es lo mejor que se puede hacer) a 9.670. Se escapan 12 fallas de 375 y hay 367 revisiones de más. Ojo: son las unidades que define el dataset, no plata ahorrada en un taller real.

![Costo según el umbral de revisión](resultados/costo_por_umbral.png)

La curva sale de la validación cruzada sobre los 60.000 casos de entrenamiento, así que sus costos no son los de la tabla de más abajo, que es sobre la prueba.

## Los datos

[APS Failure at Scania Trucks](https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks), publicado por Scania en 2016 con licencia GPL v3. Son 60.000 casos para entrenar y 16.000 para probar, con 170 variables anonimizadas y muchos valores vacíos. Los casos negativos no son camiones sanos: son camiones con fallas en otra parte.

No subí los datos al repo, el script los descarga solo.

## Cómo lo hice

Usé `HistGradientBoostingClassifier` de scikit-learn, porque acepta valores vacíos y no tuve que rellenarlos, con un aprendizaje lento y regularizado. Más abajo está la comparación con otras opciones.

El modelo entrega una probabilidad de falla y hay que decidir desde qué valor se revisa. Probé los cortes posibles con validación cruzada (5 partes, solo con los datos de entrenamiento) y me quedé con el más barato: 0,0102. Los 16.000 de prueba no los toqué para decidir nada.

| Estrategia | Falsas alarmas | Fallas que se escapan | Costo |
|---|---|---|---|
| No revisar nunca | 0 | 375 | 187.500 |
| Revisar todos | 15.625 | 0 | 156.250 |
| Modelo, umbral 0,5 | 18 | 87 | 43.680 |
| Modelo, umbral 0,0102 | 367 | 12 | 9.670 |

Lo que más me llamó la atención: con el mismo modelo, cambiar solo el umbral baja el costo a menos de la cuarta parte.

## ¿Y si los costos fueran otros?

El 500 contra 10 lo define el dataset, así que probé otras proporciones. En cada una vuelvo a elegir el umbral con la validación cruzada y lo evalúo en la prueba.

| Dejar pasar una falla cuesta | Camiones a revisar | Fallas que se escapan | Costo | Mejor costo sin modelo | Costo si dejo el umbral de 50 |
|---|---|---|---|---|---|
| 5 revisiones | 409 | 47 | 3.160 | 18.750 | 4.270 |
| 10 revisiones | 492 | 34 | 4.910 | 37.500 | 4.870 |
| 25 revisiones | 683 | 15 | 6.980 | 93.750 | 6.670 |
| 50 revisiones (dataset) | 730 | 12 | 9.670 | 156.250 | 9.670 |
| 100 revisiones | 1.004 | 6 | 12.350 | 156.250 | 15.670 |
| 200 revisiones | 1.004 | 6 | 18.350 | 156.250 | 27.670 |

El modelo sirve en todo el rango, pero la decisión cambia harto: de revisar 409 camiones a revisar 1.004. Entre 10 y 50 da casi lo mismo dejar el umbral de 50; en los extremos conviene conocer bien la proporción. En 10 y 25, el umbral de 50 salió incluso un poco mejor en la prueba que el elegido, porque el umbral óptimo en validación no es exactamente el óptimo en datos nuevos.

## Probé otros modelos

También cambié la forma de tratar los vacíos. El ganador lo elijo por el costo en validación cruzada, no por el de la prueba.

| Modelo | Costo en validación | Umbral | Falsas alarmas | Fallas no detectadas | Costo en prueba |
|---|---|---|---|---|---|
| Boosting más lento y regularizado | 35.840 | 0.0102 | 367 | 12 | 9.670 |
| Regresión logística | 41.150 | 0.0305 | 421 | 18 | 13.210 |
| Random forest, vacíos como -1 | 41.210 | 0.0389 | 511 | 10 | 10.110 |
| Random forest, mediana | 41.540 | 0.0386 | 516 | 8 | 9.160 |
| Random forest, mediana y marca de vacío | 41.850 | 0.0355 | 542 | 9 | 9.920 |
| Boosting, vacíos con la mediana | 42.260 | 0.0077 | 362 | 17 | 12.120 |
| Boosting con valores por defecto | 42.700 | 0.0048 | 653 | 13 | 13.030 |

Gana el boosting más lento y regularizado, que quedó como el modelo del proyecto: en la prueba cuesta 9.670 contra 13.030 con los valores por defecto. Un random forest salió todavía más barato en la prueba (9.160), pero en validación era peor, y elegirlo por ese número sería usar la prueba para decidir. Es una sola partición y una sola semilla, así que las diferencias chicas no dicen mucho.

## Qué falta

El ganador del desafío IDA 2016 llegó a 9.920 con estos datos (sale en la descripción que viene con ellos), y mi mejor modelo queda en 9.670. Falta repetir la comparación con varias semillas y ajustar los parámetros de forma ordenada.

Como las variables son anónimas, puedo medir cuáles pesan más, pero no saber qué son.

## Para correrlo

Con Python 3.12:

```bash
pip install -r requirements.txt
python ejecutar.py                          # descarga, entrena y guarda resultados/metricas.md
python sensibilidad.py                      # otras proporciones de costo
python comparar.py                          # otros modelos (tarda varios minutos)
python -m unittest discover -s tests -t .   # pruebas
```

El costo y el umbral están en `fallas_aps/costo.py`, la carga de datos en `fallas_aps/datos.py`, el modelo en `fallas_aps/modelo.py` y la evaluación en `ejecutar.py`.

El código es MIT ([LICENSE](LICENSE)); los datos mantienen su propia licencia.
