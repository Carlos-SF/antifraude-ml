# 🔹 Junior Level Challenge — Jornada de Dados: Machine Learning

🇺🇸 **English** · 🇧🇷 [Português](README.pt-BR.md)

**Author:** Carlos Alberto da Silva Filho · **Date:** Dec 13, 2026
**Course repository:** https://github.com/sudoers-ai/jornada_dados_ml

**The problem:** Liga Sudoers' fraud team can only review **10% of orders**. The model picks
which ones.

**Main metric: AP (Average Precision).** It ranges from 0 to 1 and shows whether the frauds are at
the top of the list. Higher is better.

## Where to find everything

| What the challenge asks for | Where |
|---|---|
| 1. Complete the 11 steps (`make progresso` showing 11 of 11) | `1_placar_e_provas/make_progresso.txt` |
| Check of each step, item by item | `1_placar_e_provas/make_conferir_todas.txt` |
| Output of `make status` and `make prever` | `1_placar_e_provas/` |
| MLflow screenshots | `2_prints_mlflow/` |
| 2. "Try breaking it" in 3 steps | below and in the report |
| 3. Explanation for the business | below and in the report |
| Full report on the 11 steps (in Portuguese) | `relatorio_jornada_dados_ml.md` |
| The 11 notebooks with their outputs | `3_notebooks_executados/` (the `html/` folder opens in a browser) |
| All MLflow runs and versions, as tables | `4_resultados/*.csv` (opens in Excel) |

---

## 🏁 1. Scoreboard: 11 of 11

```
  Etapa  1  O problema e a régua             ✅ concluída
  Etapa  2  Imputação                        ✅ concluída
  Etapa  3  Feature engineering              ✅ concluída
  Etapa  4  Codificação: OHE e TE-OOF        ✅ concluída
  Etapa  5  Normalização e padronização      ✅ concluída
  Etapa  6  Regularização                    ✅ concluída
  Etapa  7  Modelagem: três famílias         ✅ concluída
  Etapa  8  Threshold                        ✅ concluída
  Etapa  9  Prova final e registro           ✅ concluída
  Etapa 10  A API                            ✅ concluída
  Etapa 11  Monitoramento e retreino         ✅ concluída

  ███████████  11 de 11 etapas concluídas
```

(The output above is the course tool's own output, in Portuguese: all 11 steps completed.)

### Result of each step (all match the expected value)

| # | Step | Expected | Obtained |
|---|---|---|---|
| 1 | The problem and the yardstick | AP 0.439 | **0.439** (a random guess gets 0.065) |
| 2 | Imputation | AP 0.502 | **0.502** (using the mode: 0.495) |
| 3 | Feature engineering | AP 0.526 | **0.526** |
| 4 | Encoding | wrong TE 0.359 / correct TE 0.522 | **0.359 / 0.522** (OHE: 0.434) |
| 5 | Scaling | standardization 0.522 / normalization 0.549 | **0.522 / 0.549** (PCA: 0.528) |
| 6 | Regularization | L1, C=0.3 → 0.573 | **L1, C=0.3 → 0.573** |
| 7 | Three models | random forest 0.617 | **0.617** (boosting: 0.587 · logistic: 0.573) |
| 8 | Threshold | 0.178 | **0.178** (reviews 10% and catches 67.5% of frauds) |
| 9 | Final test | test AP 0.757 | **0.757**: `@champion` = version 4, `@challenger` = version 5 |
| 10 | API | the API score matches MLflow | ✅ model swap and rollback done just by moving the alias |
| 11 | Monitoring | `monitoramento` run + `@candidato` | ✅ AP on new orders: 0.582 · `@candidato` = version 6 |

### MLflow screenshots (`2_prints_mlflow/`)

| Screenshot | What it shows |
|---|---|
| `01_etapa1_dummy_vs_primeiro_modelo.png` | the 2 runs from step 1 side by side (AP 0.065 vs. 0.439) |
| `02_experimento_antifraude_runs.png` | the `antifraude` experiment with the course runs |
| `03_etapa7_comparacao_3_modelos.png` | logistic vs. random forest vs. boosting |
| `04_registry_antifraude_aliases.png` | the registered models: `@champion` (v4), `@challenger` (v5) and `@candidato` (v6) |

---

## 🧪 2. Try breaking it (3 steps)

**Step 4: the model "copied" the answer.** Target encoding replaces each device with its fraud
rate. I computed it the wrong way, using the order's own label. On the training data, AP went up to
**0.976**. On validation, it dropped from 0.522 to **0.359**. Why? Most devices appear very few
times (624 devices, about 5 orders each). So the column became the answer itself: 1.0 for fraud and
0.0 for a normal order. The model trusted it, but new devices don't have that "cheat sheet". This
is **data leakage**: great on training, bad in real life.

**Step 5: without scaling, the model gets lost.** I removed the scaling of the numbers. Logistic
regression AP dropped from 0.549 to **0.109**, and KNN from 0.497 to **0.099**. Why? `valor_total`
(order value) goes up to 69,000, while other columns only go from 0 to 1. Logistic regression
couldn't finish its calculations in 100 iterations (with 2,000 iterations it reaches 0.524). In
KNN, the distance between orders came to depend only on the order value. Boosting didn't change
(0.587), because trees only ask "greater or smaller than". Bottom line: scaling is **required** for
linear and distance-based models, and makes no difference for trees.

**Step 6: too much brake or too little.** Regularization is a "brake" on the model.
* **Too much brake** (C=0.01): the model used only 6 of 68 columns and did poorly everywhere, with
  AP **0.194** on both training and validation (**underfitting**: it learned too little).
* **Too little brake** (C=10): it used 62 columns and reached 0.841 on training, but fell to
  **0.414** on validation (**overfitting**: it memorized the training data).
* Boosting with no brake at all reached 1.000 AP on training and only 0.531 on validation.

The best model isn't the one that does best on training. It's the one that does best on
**validation** (C=0.3, AP 0.573).

---

## 💼 3. For the business (no technical terms)

> The model gives each order a **risk score**. The fraud team reviews the orders with the highest
> scores, up to the 10% it can handle. In tests with orders from July and August, this queue caught
> about **8 out of 10 frauds** (in the most recent month, about 6 out of 10). Without the model,
> reviewing 10% of orders at random, the team would catch only **1 out of 10**.
>
> What it does **not** do:
> * **It doesn't confirm fraud.** About half of the orders it sends for review come from honest
>   customers.
> * **It doesn't catch everything.** Between 2 and 4 out of 10 frauds go through without review.
> * **It doesn't adapt by itself.** If customer behavior changes (during a promotion, for example),
>   the queue grows and the model needs to be re-evaluated and retrained.

---

<sub>Environment: Windows 10 + Docker Desktop. Since `make` isn't available on Windows, the
`Makefile` commands were run through the equivalent `docker compose` commands. The steps were done
with the repository's notebooks, without changing the code. The analyses and explanations are my
own, based on the results obtained. Versions 1 to 3 in the registry come from an earlier run
(Dec 7). The ones that count are 4, 5 and 6.</sub>
