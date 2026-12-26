# Should I inspect this truck?

[![CI](https://github.com/jramos-silva/fallas-aps-camiones/actions/workflows/ci.yml/badge.svg)](https://github.com/jramos-silva/fallas-aps-camiones/actions/workflows/ci.yml)

Scania trucks have an air pressure system (APS) that feeds, among other things, the brakes and gear changes. Using its sensor readings, I wanted to decide when a truck is worth sending to inspection.

The interesting part is that one mistake is far more expensive than the other: inspecting a truck with no APS problem costs 10, while missing a failure costs 500. So I did not look at accuracy, but at total cost.

On the 16,000 test cases, cost drops from 156,250 (inspecting every truck, the best you can do without a model) to 9,670. The model misses 12 of 375 failures and asks for 367 unnecessary inspections. These are cost units defined by the dataset, not money saved in a real workshop.

![Cost by inspection threshold](resultados/costo_por_umbral.png)

The curve comes from cross-validation on the 60,000 training cases, so its costs differ from the table below, which is measured on the test set.

## Data

[APS Failure at Scania Trucks](https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks), published by Scania in 2016 under GPL v3. It has 60,000 training cases and 16,000 test cases, with 170 anonymized variables and many missing values. Negative cases are not healthy trucks: they are trucks with failures elsewhere.

The data is not in the repo; the script downloads it.

## Approach

I used scikit-learn's `HistGradientBoostingClassifier`, which handles missing values without imputation, with a slow learning rate and regularization. The comparison with other options is below.

The model returns a failure probability, and you have to decide from which value to inspect. I tried the possible cut-offs with 5-fold cross-validation on the training data only and kept the cheapest one: 0.0102. The test set was not used to choose it.

| Strategy | False alarms | Missed failures | Cost |
|---|---|---|---|
| Never inspect | 0 | 375 | 187,500 |
| Inspect every truck | 15,625 | 0 | 156,250 |
| Model, threshold 0.5 | 18 | 87 | 43,680 |
| Model, threshold 0.0102 | 367 | 12 | 9,670 |

With the same model, changing only the threshold cuts the cost to less than a quarter.

## What if the costs were different?

The 500 to 10 ratio comes from the dataset, so I tried others. For each one I chose the threshold again with cross-validation and evaluated it on the test set.

| A missed failure costs | Trucks to inspect | Missed failures | Cost | Best cost without a model | Cost keeping the 50x threshold |
|---|---|---|---|---|---|
| 5 inspections | 409 | 47 | 3,160 | 18,750 | 4,270 |
| 10 inspections | 492 | 34 | 4,910 | 37,500 | 4,870 |
| 25 inspections | 683 | 15 | 6,980 | 93,750 | 6,670 |
| 50 inspections (dataset) | 730 | 12 | 9,670 | 156,250 | 9,670 |
| 100 inspections | 1,004 | 6 | 12,350 | 156,250 | 15,670 |
| 200 inspections | 1,004 | 6 | 18,350 | 156,250 | 27,670 |

The model pays off across the whole range, but the decision changes a lot: from 409 to 1,004 trucks to inspect. Between 10 and 50, keeping the 50x threshold gives almost the same result; at the extremes it matters to know the real ratio. At 10 and 25 the 50x threshold even did slightly better on the test set, because the best threshold in validation is not exactly the best one on new data.

## Other models

I also changed how missing values are handled. The winner is chosen by cross-validation cost, not by test cost.

| Model | Validation cost | Threshold | False alarms | Missed failures | Test cost |
|---|---|---|---|---|---|
| Slower, regularized boosting | 35,840 | 0.0102 | 367 | 12 | 9,670 |
| Logistic regression | 41,150 | 0.0305 | 421 | 18 | 13,210 |
| Random forest, missing as -1 | 41,210 | 0.0389 | 511 | 10 | 10,110 |
| Random forest, median | 41,540 | 0.0386 | 516 | 8 | 9,160 |
| Random forest, median and missing flag | 41,850 | 0.0355 | 542 | 9 | 9,920 |
| Boosting, median | 42,260 | 0.0077 | 362 | 17 | 12,120 |
| Boosting, default settings | 42,700 | 0.0048 | 653 | 13 | 13,030 |

The slower, regularized boosting wins and is the project's model. One random forest was cheaper on the test set (9,160), but worse in validation, and picking it for that number would mean using the test set to decide. This is a single split and a single seed, so small differences do not say much.

## What is missing

The IDA 2016 challenge winner reached 9,920 on this data (according to the description that comes with it), and my best model is at 9,670. I still need to repeat the comparison with several seeds and tune the parameters systematically.

Since the variables are anonymous, I can measure which ones weigh more, but not know what they are.

## How to run it

With Python 3.12:

```bash
pip install -r requirements.txt
python ejecutar.py                          # download, train, save resultados/metricas.md
python sensibilidad.py                      # other cost ratios
python comparar.py                          # other models (takes several minutes)
python -m unittest discover -s tests -t .   # tests
```

The code is written in Spanish: cost and threshold are in `fallas_aps/costo.py`, data loading in `fallas_aps/datos.py`, the model in `fallas_aps/modelo.py` and the evaluation in `ejecutar.py`.

The code is MIT ([LICENSE](LICENSE)); the data keeps its own license.
