# 🔺 Senior Level Challenge — Jornada de Dados: Machine Learning

🇺🇸 **English** · 🇧🇷 [Português](README.pt-BR.md)

**Author:** Carlos Alberto da Silva Filho · **Date:** Dec 13, 2026
**Course repository:** https://github.com/sudoers-ai/jornada_dados_ml

The runs are in the `desafio_senior` and `desafio_senior_atraso` experiments in MLflow. The models
are in the Model Registry as `antifraude` (fraud) and `atraso_entrega` (delivery delay).

To compare two models, I use the same yardstick as the mid-level challenge: I compare them fold by
fold, and the difference only counts if it's bigger than the noise (1 standard error) **and** the
same model wins in at least 4 of 5 folds. The number after the **±** is that noise.

## Decision summary

| # | Decision | What would change my mind |
|---|---|---|
| 1 | Leave a **4-day gap** between training and validation, and only measure a week's performance **4 days after** it ends | If fraud starts taking longer to be confirmed, the gap grows with it |
| 2 | Build the team's queue with the **`POST /fila`** endpoint, which returns the day's k most suspicious orders | If the team can grow on attack days, or if reviews need to happen in real time, order by order |
| 3 | **Don't ship** the delivery-delay model. It stays stored as `@candidato` (candidate) | If it passes the final test after getting new information (like each carrier's recent delays) |
| 4 | Retrain the model following a **written**, automated **rule**. A new model **never** goes to production by itself | If there are many more orders per week, or if the business defines the cost of each kind of error |
| 5 | Only change the API if the **24 tests** pass | If whoever uses the API asks for a format change. Then the tests change first |

The model in production (`@champion`, version 4) stays the same. Nothing here justified replacing it.

---

## 1. Label maturity: fraud takes time to be confirmed

A fraud takes up to **4 days** to be confirmed (half of them within 2 days). Until then, the order
looks legitimate. In the course, training used today's labels, as if it already knew everything. In
real life, the frauds from the last few days aren't known yet when the model is trained.

I tested two situations:
* **"Knows everything"** (what the course did) vs. **"realistic"** (only knows about frauds that are
  already confirmed).
* Gaps of 0, 1, 2, 4 and 7 days between the end of training and the start of validation.

| (champion model) | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 | AP | difference |
|---|---|---|---|---|---|---|---|
| course ("knows everything", no gap) | 0.458 | 0.681 | 0.613 | 0.672 | 0.683 | 0.617 | — |
| realistic, no gap | 0.424 | 0.684 | 0.616 | 0.690 | 0.697 | 0.619 | +0.001 ± 0.009 |
| realistic, 4-day gap | 0.458 | 0.655 | 0.587 | 0.680 | 0.685 | 0.604 | −0.008 ± 0.007 |
| 7-day gap | | | | | | 0.590 | −0.030 ± 0.027 |

**In training, almost nothing changes.** In each fold, only about 3 frauds were not yet confirmed.
The difference with the 4-day gap (−0.008) is within the noise. In other words, the course's number
was just a tiny bit optimistic.

**When measuring, it changes a lot.** I computed each week's performance a few days after it ended:

| days after the week ends | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| frauds already confirmed | 77% | 84% | 91% | 98% | 100% |
| **measured AP** | **0.620** | 0.650 | 0.683 | 0.748 | 0.767 |
| true AP | 0.767 | 0.767 | 0.767 | 0.767 | 0.767 |

Measuring on the same day the week ends makes the model look **0.15 worse** than it is, because the
frauds that aren't confirmed yet count as mistakes. If nobody notices, monitoring raises a false
alarm every week. **That's why performance is only measured after 4 days.**

## 2. Capacity-based queue: the `POST /fila` endpoint

**The problem:** the fixed threshold (0.178) says "review every order scored above this". But the
team can only review 10% of orders, and the number of orders above the threshold changes every day.

**The solution:** a new API endpoint (`1_codigo/api/app.py`). It takes the day's orders and returns
the **k most suspicious** ones (10% by default). It also reports the day's cutoff score and how many
orders the fixed threshold would have sent.

I sent the orders of each of the 61 test days, plus the unlabeled week, to the API:

| | fixed threshold | capacity-based queue |
|---|---|---|
| orders reviewed | 215 (12.9%) | 170 (10.2%) |
| share of the day in the queue | from 0% to 31% | always 10% |
| days well over capacity (+20%) | **half of the days** | none |
| frauds caught | 111 of 130 (85%) | 94 of 130 (72%) |
| hit rate per reviewed order | 52% | **55%** |
| in the simulated promotion (step 11) | **77 orders** (41%) | 19 orders (10%) |

**Reading:** the fixed threshold catches more frauds because it sends more orders for review than
the team can handle. On half of the days, it asks for work that doesn't fit. The queue always
delivers what fits and has a better hit rate per reviewed order.

**The queue's limit:** it protects the **team**, but doesn't guarantee that the orders in the queue
are fraud. On an unusual day, like during the promotion, the top 10% may be honest customers. One
sign of this is the cutoff score: during the promotion, it went up from 0.245 to 0.510. That signal
feeds into the trigger in item 4.

## 3. Delivery delay: a second model, from scratch to the registry

I used the `ds_entrega` table, created in the database with the reference SQL from the
`jornada_dados_modelagem_ds` repository (copy in `1_codigo/sql/`). The goal is to predict whether a
delivery will be late.

Two important things about the data:
* You only know whether a delivery was late **10 days** after it leaves. So validation uses a
  10-day gap, the same idea as item 1.
* **It's the truck that's late, not the order.** In every truck, either all orders are late or none
  are. So in practice there are 396 trucks in training and 159 in the test, not thousands of
  independent cases.

| model | AP | ± folds | AUC |
|---|---|---|---|
| guess (late rate) | 0.191 | 0.034 | 0.509 |
| rule: carrier's history of delays | 0.391 | | 0.749 |
| **logistic** (chosen) | 0.422 | 0.074 | 0.768 |
| random forest | 0.474 | 0.037 | 0.786 |
| boosting | 0.405 | 0.056 | 0.726 |

The random forest had a higher AP, but the difference to the logistic model (+0.019 ± 0.031)
**didn't pass the yardstick**. Following the rule agreed on beforehand ("if it's a tie, keep the
simpler one"), I chose the logistic model. I assumed the operation can act on 15% of deliveries,
and the threshold came out at 0.471.

**The final test went badly:**

| | validation | test |
|---|---|---|
| AP | 0.422 | **0.188** (likely range: 0.11 to 0.31) |
| late rate | 17.5% | 12.4% |
| AP of the carrier rule | 0.391 | 0.190 |

**Why? The world changed:**

| late deliveries by carrier | Mar | Apr | May | Jun | **Jul** | **Aug** |
|---|---|---|---|---|---|---|
| Barato Fretes | 66% | 37% | 54% | 50% | **16%** | 35% |
| Rápido Bandeirante | 0% | 17% | 0% | 0% | 0% | **25%** |
| Sudeste Log | 0% | 12% | 4% | 0% | 1% | **17%** |
| TransMinas Cargas | 0% | 7% | 12% | 0% | 6% | **18%** |

Basically, the model learned that "Barato Fretes is late". In July, it almost stopped being late,
and in August the other carriers started being late. The simple rule dropped along with it (from
0.391 to 0.190).

**Decision:** I didn't touch the model after seeing the test, which is the step 9 rule. It was
registered (`atraso_entrega` version 4, with its threshold and already scoring the 250 new
deliveries), but as **`@candidato`** (candidate), not as champion. For the next version, the idea
is to use each carrier's **recent** delays (last 30 days) instead of its full history, so the model
notices when a carrier gets better or worse.

## 4. Retraining trigger: when to train the model again

**The rule, checked every week:**

0. **Only orders older than 4 days count**, since they've had time for the fraud to be confirmed
   (item 1).
1. **Minimum volume:** I only judge performance with at least **300 orders and 15 frauds**. With
   fewer, the decision is to **wait**.
2. **Confirmed decline:** **retrain** if even the best case for performance (the top of the AP's
   likely range) is below 0.757, the step 9 final test result. That is, when the model has
   definitely gotten worse, not just by bad luck.
3. **Data drift (PSI):** PSI measures how different the new data is from the old data. Above 0.25
   it's an **alert**, and someone needs to investigate. An alert alone doesn't trigger a retrain. An
   alert **plus** a queue above 15% for two weeks in a row does.
4. **Routine:** **retrain** when there are **1,000 new orders** or **90 days** have passed, even
   without a decline, so the model learns from the new data.
5. **A new model never goes to production by itself.** It's stored as `@candidato_auto`. To become
   champion, it needs to beat the current one on the yardstick and run in parallel for a while. That
   decision is made by a person.

**Automated:** the `gatilho_retreino.py` script applies this rule, logs each check as an MLflow run
and, with the `--executar` option, retrains and registers the new model. To run it every week, just
schedule it in cron or in the Windows Task Scheduler:
`docker compose exec -T jupyter python entregas/senior/gatilho_retreino.py --executar`

Simulation, every Monday of the test period:

| date | orders / frauds | AP (likely range) | score PSI | decision |
|---|---|---|---|---|
| Jul 13 | 164 / 11 | — | 0.11 | wait (too few orders) |
| Jul 20 | 347 / 25 | 0.73 (0.58–0.86) | 0.08 | nothing |
| Jul 27 | 549 / 43 | 0.71 (0.61–0.81) | 0.09 | nothing |
| Aug 3 | 730 / 59 | 0.75 (0.66–0.83) | 0.12 | nothing |
| Aug 10 | 769 / 60 | 0.75 (0.66–0.83) | 0.13 | nothing |
| Aug 17 | 802 / 69 | 0.76 (0.69–0.83) | 0.13 | **retrain** (routine: 1,149 new orders) |
| Aug 24 | 798 / 65 | 0.79 (0.71–0.86) | 0.18 | retrain (routine) |
| Aug 31 | 795 / 62 | 0.78 (0.70–0.85) | **0.26** | retrain (routine) + drift **alert** |

I ran the trigger for real as if it were Aug 17. It retrained and stored the new model as
**`antifraude` version 7, `@candidato_auto`**. The course models were not touched: `@champion` is
still version 4, `@challenger` version 5 and `@candidato` version 6. The model never actually got
worse, and the retrain happened only because of the routine rule, which is what you'd expect from a
healthy model.

## 5. API tests (`pytest`)

I wrote **24 tests** in `1_codigo/tests/test_api_contrato.py`, and **all of them pass** (output in
`2_tabelas/5_pytest_saida.txt`). They test the API with the real model, loaded from MLflow.

| what it tests | what it guarantees |
|---|---|
| normal use | the score is between 0 and 1, the "review" decision follows the threshold and the order of the orders is kept |
| bad input | the API rejects (error 422) negative values, orders with no items, text instead of numbers, invalid dates, missing required fields, an empty list, more than 1,000 orders and an unknown alias. The error message says which field is wrong |
| empty fields | an order with the optional fields empty still gets a score, and leaving a field out is the same as sending it empty |
| new category | a payment method, state, device model or device never seen before doesn't break the API |
| queue | returns the k highest-scoring orders, in order, and rejects invalid parameters |
| rollback | swaps the model in production just by moving the alias, checks the swap and then goes back to the original |

**Something the tests revealed:** the score isn't exactly the same in two calls in a row. It changes
way down in the 16th decimal place, because the random forest does its calculations in parallel. The
decision (review or not) is always the same, and the test accepts this tiny difference.

---

## Where to find everything

| Folder | Contents |
|---|---|
| `1_codigo/` | the scripts for each item, the API with the `/fila` endpoint, the tests and the SQL for the deliveries table |
| `2_tabelas/` | all the tables, as CSV, and the test output |
| `3_figuras/` | charts for label maturity, the queue and delivery delay |
| `4_prints_mlflow/` | screenshots of the experiments and registered models |
| `5_resultados_mlflow/` | all runs and versions, as CSV (opens in Excel) |

The code, tables and figures are in Portuguese.

To run it again (with the course environment up), from inside `jornada_dados_ml/`:

```bash
docker compose exec -T -w /app/entregas/senior jupyter python s1_maturacao.py
docker compose exec -T -w /app/entregas/senior jupyter python s2_fila.py
docker compose exec -T -w /app/entregas/senior jupyter python s3_atraso_entrega.py
docker compose exec -T -w /app/entregas/senior jupyter python gatilho_retreino.py --simular
docker compose exec -T jupyter python -m pytest tests/test_api_contrato.py -v
```

<sub>Environment: Windows 10 + Docker Desktop. `pytest` was added to
`ferramentas/requirements.txt`. Until the image is rebuilt, it has to be installed in the container
with `pip install --user pytest`. Versions 1 to 3 of `antifraude`, version 1 of `atraso_entrega` and
the `gatilho_lote_pequeno`, `gatilho_aparelhos_nulos` and `gatilho_fraude_mudou` runs come from an
earlier attempt (Dec 7–8) and are not part of this deliverable.</sub>
