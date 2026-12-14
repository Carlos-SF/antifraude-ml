"""
Senior 3 - Atraso de entrega: um segundo modelo, do zero ao registry.

Tabela: analytics.ds_entrega (gabarito 05_ds_entrega.sql de jornada_dados_modelagem_ds, copiado em
sql/). Uma linha por pedido em um caminhao; rotulo `atrasou` so para saidas com mais de 10 dias
(antes disso a entrega ainda pode atrasar: o mesmo problema de maturacao do item 1).

Mesma disciplina da trilha: validacao temporal com gap de 10 dias (o rotulo leva ate 10 dias para
existir), escolha so na validacao, o teste aberto uma vez, e o modelo registrado como
`atraso_entrega` com threshold na versao. So vira @champion se a prova no teste confirmar a validacao;
senao fica como @candidato (a decisao esta no README).
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from liga import sql
from liga.experimento import TIPOS_CONFIAVEIS
from comum import SAIDA, preparar_mlflow, comparar, ap_bootstrap

MODELO = "atraso_entrega"
CAPACIDADE = 0.15            # a logistica consegue agir (trocar transportadora, avisar o cliente) em 15% das entregas
NUM = ["peso_kg", "peso_caminhao_kg", "qtd_pedidos_no_caminhao", "prazo_dias", "dia_semana_saida",
       "taxa_atraso_transportadora"]
CAT = ["transportadora", "uf_destino"]

df = sql("SELECT * FROM analytics.ds_entrega ORDER BY dt_saida, id_transporte, id_pedido")
for c in NUM:
    df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
print(df.groupby("particao").atrasou.agg(["size", "count", "mean"]).round(3))
sem_rotulo_no_treino = int(df[df.particao.isin(["treino", "teste"])].atrasou.isna().sum())
df = df[(df.particao == "sem_rotulo") | df.atrasou.notna()]       # nao entregue: sem rotulo, fica de fora
tr, te = df[df.particao == "treino"].reset_index(drop=True), df[df.particao == "teste"].reset_index(drop=True)
X, y = tr[NUM + CAT], tr.atrasou.astype(int).to_numpy()
Xt, yt = te[NUM + CAT], te.atrasou.astype(int).to_numpy()
por_dia = len(tr) / ((tr.dt_saida.max() - tr.dt_saida.min()).days)
GAP = int(round(10 * por_dia))
print("%d linhas de treino, %.1f%% atrasadas | %d sem rotulo descartadas | gap = 10 dias ~ %d linhas"
      % (len(X), 100 * y.mean(), sem_rotulo_no_treino, GAP))
mistos = tr.groupby("id_transporte").atrasou.nunique().gt(1).sum()
print("caminhoes: %d no treino, %d no teste | com pedidos atrasados E no prazo: %d -> o rotulo e do caminhao"
      % (tr.id_transporte.nunique(), te.id_transporte.nunique(), mistos))


def preparo(escala):
    num = [SimpleImputer(strategy="median", add_indicator=True)] + ([StandardScaler()] if escala else [])
    return ColumnTransformer([("num", make_pipeline(*num), NUM),
                              ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)])


candidatos = {
    "dummy": Pipeline([("preparo", preparo(False)), ("modelo", DummyClassifier(strategy="prior"))]),
    "logistica": Pipeline([("preparo", preparo(True)), ("modelo", LogisticRegression(C=0.3, max_iter=3000))]),
    "random_forest": Pipeline([("preparo", preparo(False)), ("modelo", RandomForestClassifier(
        n_estimators=300, min_samples_leaf=5, random_state=0, n_jobs=-1))]),
    "boosting": Pipeline([("preparo", preparo(False)), ("modelo", HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=200, random_state=0))]),
}


def medir(y, p):
    k = max(1, int(round(len(p) * CAPACIDADE)))
    return {"ap": average_precision_score(y, p), "auc": roc_auc_score(y, p),
            "pegos_15": y[np.argsort(-p, kind="stable")[:k]].sum() / max(y.sum(), 1), "brier": brier_score_loss(y, p)}


def validar(pipe, gap=GAP):
    oof, aps = np.full(len(y), np.nan), []
    for a, b in TimeSeriesSplit(n_splits=5, gap=gap).split(X):
        m = clone(pipe).fit(X.iloc[a], y[a])
        oof[b] = m.predict_proba(X.iloc[b])[:, 1]
        aps.append(average_precision_score(y[b], oof[b]))
    ok = ~np.isnan(oof)
    return {"aps": aps, "oof": oof, **medir(y[ok], oof[ok])}


preparar_mlflow("desafio_senior_atraso", limpar_item="atraso")
res, linhas = {}, {}
for nome, pipe in candidatos.items():
    r = res[nome] = validar(pipe)
    linhas[nome] = {"AP": r["ap"], "± divisões": np.std(r["aps"]), "AUC": r["auc"], "pegos em 15%": r["pegos_15"],
                    "Brier": r["brier"], **{"div %d" % (i + 1): v for i, v in enumerate(r["aps"])}}
    with mlflow.start_run(run_name="atraso_" + nome):
        mlflow.set_tag("item", "atraso")
        mlflow.log_params({"modelo": nome, "gap_linhas": GAP, "features": ",".join(NUM + CAT)})
        mlflow.log_metrics({"cv_ap": r["ap"], "cv_auc": r["auc"], "cv_pegos_15": r["pegos_15"], "cv_brier": r["brier"],
                            **{"ap_divisao_%d" % (i + 1): v for i, v in enumerate(r["aps"])}})
# regra sem modelo: a taxa historica de atraso da transportadora
regra = X.taxa_atraso_transportadora.fillna(y.mean()).to_numpy()
ok = ~np.isnan(res["boosting"]["oof"])
linhas["regra: taxa da transportadora"] = {"AP": average_precision_score(y[ok], regra[ok]),
                                           "AUC": roc_auc_score(y[ok], regra[ok])}
val = pd.DataFrame(linhas).T
val.round(3).to_csv(SAIDA + "/tabelas/3_atraso_validacao.csv")
print(val.round(3).to_string())

# escolha: o de maior AP; se nao ganhar "de verdade" do 2o colocado, fico com o mais simples dos dois
ordem = sorted([n for n in res if n != "dummy"], key=lambda n: -res[n]["ap"])
m, ep, g, real = comparar(res[ordem[0]]["aps"], res[ordem[1]]["aps"])
simplicidade = ["logistica", "boosting", "random_forest"]
escolhido = ordem[0] if real else min(ordem[:2], key=simplicidade.index)
print("1o %s vs 2o %s: ΔAP %+.3f ± %.3f (ganha %d/5, real? %s) -> escolhido: %s"
      % (ordem[0], ordem[1], m, ep, g, real, escolhido))

# sem gap, a validacao fica otimista? (o mesmo teste do item 1)
sem_gap = validar(candidatos[escolhido], gap=0)
mg, epg, _, realg = comparar(sem_gap["aps"], res[escolhido]["aps"])
print("sem gap vs gap 10 d: ΔAP %+.3f ± %.3f (real? %s)" % (mg, epg, realg))

# threshold pela capacidade, na validacao (nunca no teste)
threshold = float(np.nanquantile(res[escolhido]["oof"], 1 - CAPACIDADE))
final = clone(candidatos[escolhido]).fit(X, y)
pt = final.predict_proba(Xt)[:, 1]
prova = {**{k: float(v) for k, v in medir(yt, pt).items()}, "revisado_no_teste": float((pt >= threshold).mean()),
         "taxa_atraso_teste": float(yt.mean())}
# o atraso e do CAMINHAO (todos os pedidos de um caminhao atrasam juntos): o intervalo sorteia caminhoes
lo, hi = ap_bootstrap(yt, pt, grupos=te.id_transporte.to_numpy())
prova.update({"ap_ic90_inf": lo, "ap_ic90_sup": hi})
pd.Series(prova).round(3).to_csv(SAIDA + "/tabelas/3_atraso_prova_no_teste.csv", header=["teste"])
print("prova no teste:", {k: round(v, 3) for k, v in prova.items()})

# a prova por mes e a regra sem modelo no teste (so leitura: nada e decidido aqui)
mes = te.dt_saida.dt.strftime("%Y-%m").to_numpy()
regra_t = Xt.taxa_atraso_transportadora.fillna(y.mean()).to_numpy()
por_mes = pd.DataFrame({m_: {"entregas": int((mes == m_).sum()), "taxa de atraso": yt[mes == m_].mean(),
                             "AP modelo": average_precision_score(yt[mes == m_], pt[mes == m_]),
                             "AP regra transportadora": average_precision_score(yt[mes == m_], regra_t[mes == m_])}
                        for m_ in sorted(set(mes))}).T
por_mes.loc["teste inteiro"] = [len(yt), yt.mean(), prova["ap"], average_precision_score(yt, regra_t)]
por_mes.round(3).to_csv(SAIDA + "/tabelas/3_atraso_teste_por_mes.csv")
print(por_mes.round(3).to_string())
transp = pd.concat([tr.assign(p="treino"), te.assign(p="teste")]).assign(
    mes=lambda d: d.dt_saida.dt.strftime("%Y-%m")).pivot_table(index="transportadora", columns="mes", values="atrasou", aggfunc="mean")
transp.round(3).to_csv(SAIDA + "/tabelas/3_atraso_transportadora_por_mes.csv")
ALIAS = "champion" if prova["ap_ic90_inf"] > 0.8 * res[escolhido]["ap"] else "candidato"
print("prova confirma a validacao?", ALIAS == "champion", "-> alias", ALIAS)

with mlflow.start_run(run_name="atraso_registro_" + escolhido) as run:
    mlflow.set_tag("item", "atraso")
    mlflow.log_params({"modelo": escolhido, "capacidade": CAPACIDADE, "gap_linhas": GAP, "alias": ALIAS})
    mlflow.log_metrics({"cv_ap": res[escolhido]["ap"], "threshold": threshold,
                        **{"teste_" + k: v for k, v in prova.items()}})
    ex = Xt.head(5)
    info = mlflow.sklearn.log_model(final, name="modelo", signature=infer_signature(ex, final.predict_proba(ex)[:, 1]),
                                    skops_trusted_types=TIPOS_CONFIAVEIS,
                                    pip_requirements=["scikit-learn==1.7.2", "pandas==2.2.3", "numpy==2.1.3"])
desc = "%s | atraso de entrega | revisa %.0f%% | AP teste %.3f" % (escolhido, 100 * CAPACIDADE, prova["ap"])
v = mlflow.register_model(info.model_uri, MODELO, tags={"threshold": repr(threshold), "descricao": desc})
cli = MlflowClient()
cli.update_model_version(MODELO, v.version, description=desc)
cli.set_registered_model_alias(MODELO, ALIAS, v.version)
print("registrado %s v%s @%s (threshold %.3f)" % (MODELO, v.version, ALIAS, threshold))

# a versao registrada carrega e pontua a semana sem rotulo (o que a API faria)
carregado = mlflow.sklearn.load_model("models:/%s@%s" % (MODELO, ALIAS))
novos = df[df.particao == "sem_rotulo"]
pn = carregado.predict_proba(novos[NUM + CAT])[:, 1]
print("semana sem rotulo: %d entregas, %.1f%% acima do threshold" % (len(novos), 100 * (pn >= threshold).mean()))

fig, eixos = plt.subplots(1, 2, figsize=(11, 3.6))
for nome, cor in [("logistica", "#e67e22"), ("random_forest", "#8e44ad"), ("boosting", "#2a6f97")]:
    eixos[0].plot(range(1, 6), res[nome]["aps"], marker="o", color=cor, label=nome)
eixos[0].axhline(y.mean(), color="#999", ls="--", label="acaso (taxa)")
eixos[0].set_xlabel("divisão"); eixos[0].set_ylabel("AP"); eixos[0].set_title("Validação temporal (gap 10 d)")
eixos[0].legend(fontsize=8)
real_, dita = calibration_curve(yt, pt, n_bins=8, strategy="quantile")
eixos[1].plot(dita, real_, marker="o", color="#2a6f97"); eixos[1].plot([0, 1], [0, 1], ls="--", color="#999")
eixos[1].set_xlabel("nota prevista"); eixos[1].set_ylabel("atraso real"); eixos[1].set_title("Calibração no teste: " + escolhido)
fig.tight_layout(); fig.savefig(SAIDA + "/figuras/3_atraso.png", dpi=130)
print("ok")
