"""Pecas comuns dos scripts do desafio senior (rodam dentro do container: docker compose exec jupyter ...)."""
import os
import warnings

import mlflow
import numpy as np

warnings.filterwarnings("ignore")

SAIDA = "/app/entregas/senior"
EXPERIMENTO = "desafio_senior"
for _d in ("tabelas", "figuras"):
    os.makedirs(os.path.join(SAIDA, _d), exist_ok=True)


def preparar_mlflow(experimento=EXPERIMENTO, limpar_item=None):
    """Aponta para o MLflow e, se pedido, apaga os runs de uma execucao anterior do mesmo item (re-execucao idempotente)."""
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    exp = mlflow.set_experiment(experimento)
    if limpar_item:
        cli = mlflow.MlflowClient()
        for r in cli.search_runs([exp.experiment_id], "tags.item = '%s'" % limpar_item, max_results=5000):
            cli.delete_run(r.info.run_id)
    return exp


def comparar(a, b):
    """a - b divisao a divisao: (media, erro-padrao, divisoes em que a ganha, diferenca real?).
    Mesma regra do pleno: |media| > 1 erro-padrao E o mesmo lado vence em pelo menos 4 de 5 divisoes."""
    d = np.asarray(a) - np.asarray(b)
    ep = d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), ep, int((d > 0).sum()), bool(abs(d.mean()) > ep and ((d > 0).sum() >= 4 or (d < 0).sum() >= 4))


def ap_bootstrap(y, p, n=1000, nivel=0.90, semente=0, grupos=None):
    """Intervalo de confianca da AP por bootstrap (sorteios sem positivo sao descartados).
    `grupos`: sorteia grupos inteiros (ex.: o caminhao), quando as linhas de um grupo nao sao independentes."""
    from sklearn.metrics import average_precision_score
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    rng, aps = np.random.default_rng(semente), []
    if grupos is not None:
        grupos = np.asarray(grupos)
        chaves = np.unique(grupos)
        linhas = {g: np.flatnonzero(grupos == g) for g in chaves}
    while len(aps) < n:
        if grupos is None:
            i = rng.integers(0, len(y), len(y))
        else:
            i = np.concatenate([linhas[g] for g in rng.choice(chaves, len(chaves))])
        if y[i].sum():
            aps.append(average_precision_score(y[i], p[i]))
    a = (1 - nivel) / 2
    return float(np.quantile(aps, a)), float(np.quantile(aps, 1 - a))
