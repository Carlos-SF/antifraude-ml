# 🔸 Mid-Level Challenge — Jornada de Dados: Machine Learning

🇺🇸 **English** · 🇧🇷 [Português](README.pt-BR.md)

**Author:** Carlos Alberto da Silva Filho · **Date:** Dec 13, 2026
**Course repository:** https://github.com/sudoers-ai/jornada_dados_ml

## How I measured everything

* **Same yardstick as the course:** the model always trains on the past and is tested on the next
  period, in 5 rounds (the "folds").
* **Main metric: AP (Average Precision).** It ranges from 0 to 1 and shows whether the frauds are
  at the top of the list. Higher is better.
* **Every attempt was logged in MLflow**, in the `desafio_pleno` (89 runs) and
  `desafio_pleno_recompra` (4 runs) experiments, kept separate from the course runs.
* **When does a change "really win"?** I compare the two models fold by fold. The difference only
  counts if it's bigger than the noise (1 standard error) **and** the same model wins in at least 4
  of the 5 folds. The number after the **±** is that noise.

## Where to find everything

| Challenge item | Where |
|---|---|
| 1. Slim down | `1_tabelas/1_*.csv` and `2_figuras/1_enxugar.png` |
| 2. Search | `1_tabelas/2_*.csv` and `2_figuras/2_busca.png` |
| 3. Resample | `1_tabelas/3_reamostrar.csv` and `2_figuras/3_calibracao.png` |
| 4. Repurchase | `1_tabelas/4_*.csv` and `2_figuras/4_recompra.png` |
| MLflow screenshots | `3_prints_mlflow/` |
| Notebook with all outputs | `4_notebook_executado/` (the `.html` opens in a browser) |
| Code | `5_codigo/` |
| All runs, as tables | `6_resultados_mlflow/` (opens in Excel) |
| Final test | `1_tabelas/5_prova_no_teste.csv` |

---

## 1. Slim down: how many columns does the model really need?

The champion model uses 28 columns. I looked for the smallest group that gives the same result.

**First attempt (didn't work well):** I measured the importance of each column on its own and added
them from most to least important. It needed 19 columns. The problem: some columns say the same
thing (`valor_total`, `log_valor` and `valor_por_item`). When one is removed, another covers for
it, so each one looks useless on its own.

**Second attempt (the answer):** I started with all 28 and, at each step, removed the column that
was missed the least, measuring everything again. **7 columns** were left:

`qtd_outras_contas_no_dispositivo`, `qtd_pedidos_total`, `is_dispositivo_novo`, `is_madrugada`,
`log_valor`, `forma_pagamento`, `uf_compra`

(other accounts on the device, customer's total orders, new device, late-night purchase, log of the
order value, payment method and state)

| | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 | mean |
|---|---|---|---|---|---|---|
| 28 columns | 0.458 | 0.681 | 0.613 | 0.672 | 0.683 | 0.621 |
| 7 columns | 0.460 | 0.653 | 0.661 | 0.691 | 0.642 | 0.621 |
| difference | +0.002 | −0.028 | +0.048 | +0.019 | −0.041 | **−0.000 ± 0.016** |

**Conclusion:** on validation, the 7 columns tie with the 28. But on the final test, the smaller
model scored **0.717** against **0.757** for the full one. Tying on average doesn't mean being the
same: results vary a lot from one fold to another. So the 7-column model stays as a **backup**
(challenger), and the full model stays in production.

## 2. Search: is tuning the parameters worth it?

I tried 30 random forest parameter combinations (`RandomizedSearchCV` with `TimeSeriesSplit`), each
logged as a run. The best one was `n_estimators=147, max_depth=16, max_features="log2",
min_samples_leaf=1`.

| | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 | mean |
|---|---|---|---|---|---|---|
| current model | 0.458 | 0.681 | 0.613 | 0.672 | 0.683 | 0.621 |
| best from search | 0.443 | 0.687 | 0.623 | 0.683 | 0.707 | 0.628 |
| difference | −0.015 | +0.006 | +0.010 | +0.011 | +0.024 | **+0.007 ± 0.006** |

**Did it beat the noise? Barely, and it's not worth switching.**
* The gain (+0.007) clears the bar by a hair.
* It's 12 times smaller than the normal variation between folds (±0.085).
* Picking the best of 30 attempts always gives an edge that is partly luck.
* On the final test, the best from the search scored **below** the current model (0.748 vs. 0.757).

The course's parameters stay.

## 3. Resample: does making up for the lack of frauds help?

Only 7% of orders are fraud. I tried two ways of giving them more weight:
* **`class_weight="balanced"`:** the model gives more weight to each fraud.
* **SMOTE:** creates "synthetic" frauds similar to the real ones. It sits **inside** the pipeline,
  so it only uses each fold's training data.

Besides AP, I measured **calibration**, that is, whether the model's score matches the real chance
of fraud:
* **Brier score:** the error of the score. Lower is better.
* **Average score:** should be close to the real fraud rate (7%).

| model | treatment | AP | Brier | average score | real fraud |
|---|---|---|---|---|---|
| logistic | none | **0.573** | **0.042** | 7.2% | 7.0% |
| logistic | balanced | 0.568 | 0.091 | 22.2% | 7.0% |
| logistic | SMOTE | 0.552 | 0.084 | 19.3% | 7.0% |
| random forest | none | **0.617** | **0.042** | 7.2% | 7.0% |
| random forest | balanced | 0.592 | 0.044 | 11.3% | 7.0% |
| random forest | SMOTE | 0.588 | 0.045 | 11.1% | 7.0% |

Compared with "none", fold by fold:

| | AP difference | won in | real difference? |
|---|---|---|---|
| logistic balanced | −0.018 ± 0.012 | 1 of 5 | yes, **worse** |
| logistic SMOTE | −0.021 ± 0.014 | 1 of 5 | yes, **worse** |
| random forest balanced | −0.029 ± 0.021 | 2 of 5 | no |
| random forest SMOTE | −0.040 ± 0.024 | 2 of 5 | no |

**Conclusion:** resampling **didn't help in any case** and also **hurt the score**. Without any
treatment, the model says "7%" and the real fraud rate is 7%. With `balanced`, the logistic model
starts saying 22% for the same 7% rate. In other words, the score no longer means "chance of
fraud". It's not worth using.

## 4. Repurchase: can we predict who buys again next month?

I used the `ds_cliente_mes` table, built with the reference SQL from the
[`jornada_dados_modelagem_ds`](https://github.com/sudoers-ai/jornada_dados_modelagem_ds)
repository: one row per customer per month. The model trains on previous months and is tested on
the following month (May, June and July).

Since about 79% of customers come back, what matters to the business is finding **who doesn't
come back**.

| model | "doesn't come back" (AP) | AUC (0.5 = coin flip) |
|---|---|---|
| guess (the rate of customers who don't come back) | 0.211 | 0.500 |
| simple rule: purchases in the last 3 months | 0.208 ± 0.016 | 0.492 |
| logistic | 0.223 ± 0.037 | 0.502 |
| boosting | 0.224 ± 0.008 | 0.502 |
| random forest | 0.227 ± 0.012 | 0.515 |

**Conclusion:** **no model does better than guessing.** An AUC of 0.50 is the same as flipping a
coin. With what this table has (number of purchases and amount spent per month), repurchase can't
be predicted. Improving it would take other information, such as days since the last purchase,
returns, late deliveries and complaints. I didn't register the model, because there's nothing
useful to put in production.

---

## Final test (opened only once, after all decisions were made)

| | AP | frauds caught reviewing 10% |
|---|---|---|
| current model (28 columns) | **0.757** | 78.6% |
| slim (7 columns) | 0.717 | 75.2% |
| best from search | 0.748 | 79.5% |

## Summary

| Item | What happened | Decision |
|---|---|---|
| Slim down | 7 columns tie on validation (−0.000 ± 0.016) but lose 0.040 on the test | kept as backup |
| Search | gain of +0.007 ± 0.006, too small next to the normal variation (±0.085) | no switch |
| Resample | AP drops by 0.018 to 0.040 and the score loses its meaning | don't use |
| Repurchase | same as guessing (AUC 0.50) | data is missing |

<sub>Environment: Windows 10 + Docker Desktop. The notebook was generated by
`5_codigo/gerar_pleno.py` and run inside the `jupyter` container. The final test is in
`5_codigo/prova_teste_enxuto.py`. The MLflow screenshots were taken with Chrome. The tables,
figures and code comments are in Portuguese.</sub>
