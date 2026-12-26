| Modelo | Costo en validación | Umbral | Falsas alarmas | Fallas no detectadas | Costo en prueba |
|---|---|---|---|---|---|
| Boosting más lento y regularizado | 35.840 | 0.0102 | 367 | 12 | 9.670 |
| Regresión logística | 41.150 | 0.0305 | 421 | 18 | 13.210 |
| Random forest, vacíos como -1 | 41.210 | 0.0389 | 511 | 10 | 10.110 |
| Random forest, mediana | 41.540 | 0.0386 | 516 | 8 | 9.160 |
| Random forest, mediana y marca de vacío | 41.850 | 0.0355 | 542 | 9 | 9.920 |
| Boosting, vacíos con la mediana | 42.260 | 0.0077 | 362 | 17 | 12.120 |
| Boosting con valores por defecto | 42.700 | 0.0048 | 653 | 13 | 13.030 |
