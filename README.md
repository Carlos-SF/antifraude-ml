# E-commerce Fraud Detection: From Model to Production

🇺🇸 **English** · 🇧🇷 [Português](README.pt-BR.md)

An end-to-end Machine Learning project: a model that decides **which orders the fraud team should
review**, given that the team can only review **10% of them**. The work covers the full lifecycle,
from honest evaluation to production monitoring, across three levels (junior, mid-level and senior).

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-F7931E?logo=scikitlearn&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-3.18-0194E2?logo=mlflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688?logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-4169E1?logo=postgresql&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-24%20tests%20passing-0A9EDC?logo=pytest&logoColor=white)

## Key results

| | |
|---|---|
| **8 out of 10 frauds** caught by reviewing only 10% of orders (random review would catch 1 in 10) | **0.757 AP** on the final test set, opened only once |
| Capacity-based queue: the team **always** gets 10% of orders. With a fixed threshold, the queue went over capacity on **half of the days** | Finding: measuring AP too early makes the model look **0.15 worse** than it is, because frauds take up to 4 days to be confirmed |
| **Automated** retraining based on a written rule (volume, AP with confidence interval, PSI) that never promotes a model by itself | **24 API contract tests**: invalid input, nulls, unseen categories, the queue and rollback |

## What each level covers

| Level | Focus | Main deliverables |
|---|---|---|
| [**Junior**](junior/) | Build and ship the model | 11 steps: time-based validation, imputation, feature engineering, leak-free encoding, scaling, regularization, 3 model families, threshold, MLflow Registry, API and monitoring |
| [**Mid-level**](pleno/) | Check whether improvements are real | feature selection (28 → 7), hyperparameter search, `class_weight` vs. SMOTE with calibration, and a repurchase model |
| [**Senior**](senior/) | Run it in production | label maturity, `/fila` (queue) endpoint in the API, a 2nd model (delivery delay) all the way to the registry, automated retraining trigger and `pytest` tests |

## How the system works

```
PostgreSQL (Data Warehouse)
      │  ml.pedidos, analytics.ds_entrega
      ▼
scikit-learn pipeline ── time-based validation (TimeSeriesSplit + gap) ──► MLflow Tracking (runs)
      │                                                                        │
      ▼                                                                        ▼
MLflow Model Registry  ◄──── @champion · @challenger · @candidato ──── gatilho_retreino.py
      │                                                              (PSI, volume, AP with CI)
      ▼
FastAPI   POST /predict    (score + decision from the version's threshold)
          POST /fila       (the day's top-k orders by score)
          POST /recarregar (swap or roll back the model just by moving the alias)
```

## Key decisions and why

- **The metric is AP, not accuracy.** Only 7% of orders are fraud. A model that never flags fraud is
  93% accurate and finds nothing.
- **Validation is always time-based.** The model trains on the past and is tested on the next period.
  Shuffling the rows would make the results look better than they are.
- **An improvement only counts if it beats the noise.** I compare models fold by fold: the difference
  must exceed 1 standard error **and** repeat in at least 4 of 5 folds. By this rule, the
  hyperparameter search (+0.007 ± 0.006) and SMOTE (which hurt both AP and calibration) were
  **rejected**.
- **The final test set is opened only once.** When the delivery-delay model dropped from 0.42 to 0.19
  on the test set, because the carrier that used to be late stopped being late, it was **not tuned
  afterwards**. It was registered as `@candidato` (candidate), not as champion.
- **No model goes to production by itself.** An automated retrain is registered as `@candidato_auto`.
  Promoting a model is a human decision.

## Selected figures

| Capacity-based queue vs. fixed threshold | Calibration: resampling breaks the score |
|---|---|
| ![queue](senior/3_figuras/2_fila.png) | ![calibration](pleno/2_figuras/3_calibracao.png) |

## Repository structure

```
├── junior/    README, report on the 11 steps, executed notebooks (.ipynb and .html), MLflow screenshots
├── pleno/     (mid-level) README with conclusions, tables, figures, executed notebook and code
└── senior/    README with decisions, code (scripts, API, tests, SQL), tables, figures and screenshots
```

Each folder has its own README, with fold-by-fold numbers and the ± for every conclusion. These
READMEs, the code comments and the figures are in Portuguese.

## How to reproduce

The code runs on top of the course environment,
[sudoers-ai/jornada_dados_ml](https://github.com/sudoers-ai/jornada_dados_ml). It uses Docker
Compose to start PostgreSQL with the data, JupyterLab, MLflow and the API.

1. Clone the course repository and start the environment (`make subir`).
2. Copy `senior/1_codigo/api/app.py` to `api/app.py` and `senior/1_codigo/tests/` to `tests/`.
3. Copy the scripts from `senior/1_codigo/` to `entregas/senior/` and run the commands listed in the
   [senior README](senior/README.md#onde-está-cada-coisa).

## About

Built during the **Jornada de Dados: Machine Learning** course by
[Sudoers](https://github.com/sudoers-ai). The data is synthetic (a fictional store, Liga Sudoers). The
base code for the environment and the guided steps comes from the course. The analyses, the
decisions, the `/fila` endpoint, the tests, the retraining trigger and the delivery-delay model are my
own work.

**Carlos Alberto da Silva Filho** · [GitHub](https://github.com/Carlos-SF)
