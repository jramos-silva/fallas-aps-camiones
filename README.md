# ¿Reviso este camión o no?

[![CI](https://github.com/jramos-silva/fallas-aps-camiones/actions/workflows/ci.yml/badge.svg)](https://github.com/jramos-silva/fallas-aps-camiones/actions/workflows/ci.yml)

Los camiones Scania tienen un sistema de aire comprimido (APS) que alimenta, entre otras cosas, los frenos y los cambios. Con las lecturas de sus sensores quise decidir cuándo conviene mandar un camión a revisarlo.

Lo interesante es que equivocarse para un lado sale mucho más caro que para el otro: revisar un camión que no tenía nada cuesta 10, y dejar pasar una falla cuesta 500. Así que no me fijé en el porcentaje de aciertos, sino en el costo total.

En los 16.000 casos de prueba, el costo pasa de 156.250 (revisar todos, que sin modelo es lo mejor que se puede hacer) a 13.030. Se escapan 13 fallas de 375 y hay 653 revisiones de más. Ojo: son las unidades que define el dataset, no plata ahorrada en un taller real.

![Costo según el umbral de revisión](resultados/costo_por_umbral.png)

La curva sale de la validación cruzada sobre los 60.000 casos de entrenamiento, así que sus costos no son los de la tabla de más abajo, que es sobre la prueba.

## Los datos

[APS Failure at Scania Trucks](https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks), publicado por Scania en 2016 con licencia GPL v3. Son 60.000 casos para entrenar y 16.000 para probar, con 170 variables anonimizadas y muchos valores vacíos. Los casos negativos no son camiones sanos: son camiones con fallas en otra parte.

No subí los datos al repo, el script los descarga solo.

## Cómo lo hice

Usé `HistGradientBoostingClassifier` de scikit-learn, porque acepta valores vacíos y no tuve que rellenarlos.

El modelo entrega una probabilidad de falla y hay que decidir desde qué valor se revisa. Probé los cortes posibles con validación cruzada (5 partes, solo con los datos de entrenamiento) y me quedé con el más barato: 0,0048. Los 16.000 de prueba no los toqué para decidir nada.

| Estrategia | Falsas alarmas | Fallas que se escapan | Costo |
|---|---|---|---|
| No revisar nunca | 0 | 375 | 187.500 |
| Revisar todos | 15.625 | 0 | 156.250 |
| Modelo, umbral 0,5 | 29 | 102 | 51.290 |
| Modelo, umbral 0,0048 | 653 | 13 | 13.030 |

Lo que más me llamó la atención: con el mismo modelo, cambiar solo el umbral baja el costo a la cuarta parte.

## Qué falta

El ganador del desafío IDA 2016 llegó a 9.920 con estos datos (sale en la descripción que viene con ellos), así que hay margen. Quiero probar otros modelos, otras formas de tratar los vacíos y ver cuánto cambia la decisión si los costos fueran distintos.

Como las variables son anónimas, puedo medir cuáles pesan más, pero no saber qué son.

## Para correrlo

Con Python 3.12:

```bash
pip install -r requirements.txt
python ejecutar.py                          # descarga, entrena y guarda resultados/metricas.md
python -m unittest discover -s tests -t .   # pruebas
```

El costo y el umbral están en `fallas_aps/costo.py`, la carga de datos en `fallas_aps/datos.py` y la comparación en `ejecutar.py`.

El código es MIT ([LICENSE](LICENSE)); los datos mantienen su propia licencia.
