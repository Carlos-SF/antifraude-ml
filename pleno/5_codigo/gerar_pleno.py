"""Gera entregas/pleno/desafio_pleno.ipynb (executado depois dentro do container)."""
import sys
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# 🔸 Desafio — Nível Pleno

Quatro itens, todos com a mesma régua da trilha (validação **temporal**, 5 divisões, AP) e cada
tentativa gravada como run no MLflow, no experimento **`desafio_pleno`** (separado da trilha).

1. **Enxugar** — o menor conjunto de features que não perde AP de forma consistente.
2. **Buscar** — `RandomizedSearchCV` + `TimeSeriesSplit`, uma tentativa por run. Ganhou mais que o ruído?
3. **Reamostrar** — `class_weight="balanced"` vs. SMOTE dentro do pipeline: AP **e** calibração.
4. **Recompra** — modelo de `comprou_mes_seguinte` com a tabela `ds_cliente_mes`.

**Regra de "ganhou de verdade"** usada em todo o notebook: comparo dois pipelines **divisão a
divisão** (diferença pareada). A diferença só conta se a média passar de **1 erro-padrão**
(desvio das diferenças / √5) **e** o vencedor ganhar em pelo menos 4 de 5 divisões.
""")

code("""
import os, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
from scipy.stats import randint, uniform
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from sklearn.calibration import calibration_curve
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit, cross_validate
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from liga import dados, validar, montar, sql
from liga.dados import NUMERICAS, BOOLEANAS, CATEGORICAS
from liga.features import FEATURES_CRIADAS, CriarFeatures
from liga.codificacao import TargetEncodingTemporal

SAIDA = "/app/entregas/pleno"
os.makedirs(SAIDA + "/figuras", exist_ok=True); os.makedirs(SAIDA + "/tabelas", exist_ok=True)
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI"))
# re-execucao idempotente: apaga os runs de uma execucao anterior deste notebook
_cli = mlflow.MlflowClient()
for _nome in ["desafio_pleno", "desafio_pleno_recompra"]:
    _e = _cli.get_experiment_by_name(_nome)
    if _e is not None:
        for _r in _cli.search_runs([_e.experiment_id], max_results=5000): _cli.delete_run(_r.info.run_id)
mlflow.set_experiment("desafio_pleno")
pd.set_option("display.width", 160)

X, y = dados()
print(X.shape, "| fraude %.1f%%" % (100 * y.mean()))

def run(nome, item, params=None, metricas=None, r=None):
    with mlflow.start_run(run_name=nome):
        mlflow.set_tag("item", item)
        if params: mlflow.log_params({k: str(v) for k, v in params.items()})
        if r is not None:
            mlflow.log_metrics(r.metricas())
            for i, v in enumerate(r.ap_por_divisao, 1): mlflow.log_metric("ap_divisao_%d" % i, v)
        if metricas: mlflow.log_metrics(metricas)

def comparar(a, b):
    \"\"\"a - b divisao a divisao: (media, erro-padrao, divisoes em que a ganha, ganhou de verdade?)\"\"\"
    d = np.array(a.ap_por_divisao) - np.array(b.ap_por_divisao)
    ep = d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), ep, int((d > 0).sum()), bool(abs(d.mean()) > ep and ((d > 0).sum() >= 4 or (d < 0).sum() >= 4))
""")

# ------------------------------------------------------------------ 1 enxugar
md("""
## 1. Enxugar

Candidatas: as 28 entradas do campeão (random forest) — 11 numéricas, 3 booleanas, 8 criadas na
etapa 3, 5 categóricas (cada uma com seu one-hot) e o `device_id` (TE temporal).

Dois métodos:

**A. Ranking por remoção + adição em ordem** (barato, ~60 validações): validar sem cada feature,
uma de cada vez (*drop-column*), e depois adicionar as features em ordem de importância (top-1,
top-2, …). **Spoiler:** este método falha com features **redundantes** e serve aqui como lição.

**B. Eliminação gulosa para trás** (a resposta): a cada passo, testo remover **cada** feature
restante e tiro a que menos faz falta. Paro quando qualquer remoção passa a custar AP **de forma
consistente** (regra do topo). Re-medir a cada passo é o que resolve a redundância.
""")

code("""
NUM_TODAS = NUMERICAS + BOOLEANAS + FEATURES_CRIADAS
TODAS = NUM_TODAS + CATEGORICAS + ["device_id"]

def rf():
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=0, n_jobs=-1)

def montar_sub(modelo, cols):
    \"\"\"O pipeline do campeao, so com as colunas `cols`.\"\"\"
    num = [c for c in NUM_TODAS if c in cols]
    cat = [c for c in CATEGORICAS if c in cols]
    blocos = []
    if num: blocos.append(("num", SimpleImputer(strategy="median", add_indicator=True), num))
    if cat: blocos.append(("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value="desconhecido"),
                                                OneHotEncoder(handle_unknown="ignore", sparse_output=False)), cat))
    if "device_id" in cols: blocos.append(("te", TargetEncodingTemporal(), ["device_id"]))
    return Pipeline([("features", CriarFeatures()), ("preparo", ColumnTransformer(blocos)), ("modelo", modelo)])

completo = validar(montar_sub(rf(), TODAS), X, y, nome="completo (28)")
run("enxugar_completo_28", "enxugar", {"k": 28}, r=completo)
""")

code("""
t0 = time.time()
sem = {f: validar(montar_sub(rf(), [c for c in TODAS if c != f]), X, y, mostrar=False) for f in TODAS}
imp = pd.DataFrame({"AP sem ela": {f: r.ap for f, r in sem.items()},
                    "importância (perda de AP)": {f: completo.ap - r.ap for f, r in sem.items()}}
                   ).sort_values("importância (perda de AP)", ascending=False)
imp.round(4).to_csv(SAIDA + "/tabelas/1_importancia_por_remocao.csv")
print("%.0fs" % (time.time() - t0)); imp.round(4)
""")

code("""
ordem = list(imp.index)
passos = {}
for k in range(1, len(ordem) + 1):
    r = validar(montar_sub(rf(), ordem[:k]), X, y, mostrar=False)
    m, ep, ganhos, _ = comparar(r, completo)
    perde_consistente = (m < -ep) or ((np.array(r.ap_por_divisao) < np.array(completo.ap_por_divisao)).sum() >= 4 and m < 0)
    passos[k] = {"última adicionada": ordem[k - 1], "AP": r.ap, "± divisões": r.ap_desvio,
                 "Δ vs completo": m, "erro-padrão Δ": ep, "divisões que ganha": ganhos,
                 "perde de forma consistente": perde_consistente, "_r": r}
    run("enxugar_top_%02d" % k, "enxugar", {"k": k, "features": ",".join(ordem[:k])},
        metricas={"delta_vs_completo": m}, r=r)
tab = pd.DataFrame(passos).T
tab.drop(columns="_r").to_csv(SAIDA + "/tabelas/1_adicao_em_ordem.csv")
tab.drop(columns="_r")
""")

code("""
k_a = min(k for k, p in passos.items() if not p["perde de forma consistente"])
print("Método A: menor k sem perda consistente = %d de 28" % k_a)
print("Repare: valor_total, log_valor e valor_por_item têm importância individual NEGATIVA (são")
print("redundantes entre si: tirar uma, as outras cobrem), mas a curva salta quando valor_total entra.")
""")

md("""
### 1B. Eliminação gulosa para trás
""")

code("""
from joblib import Parallel, delayed

def rf_leve():
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=0, n_jobs=2)

def _val(cols):
    return validar(montar_sub(rf_leve(), cols), X, y, mostrar=False)

t0 = time.time()
atual, caminho = list(TODAS), []
caminho.append({"k": len(atual), "removida": "—", "AP": completo.ap, "Δ vs completo": 0.0, "erro-padrão Δ": 0.0,
                "divisões que perde": 0, "perde de forma consistente": False, "_cols": list(atual), "_r": completo})
while len(atual) > 1:
    cands = Parallel(n_jobs=8)(delayed(_val)([c for c in atual if c != f]) for f in atual)
    i = int(np.argmax([r.ap for r in cands])); f, r = atual[i], cands[i]
    m, ep, ganhos, _ = comparar(r, completo)
    perde = int((np.array(r.ap_por_divisao) < np.array(completo.ap_por_divisao)).sum())
    consistente = (m < -ep) or (perde >= 4 and m < 0)
    atual = [c for c in atual if c != f]
    caminho.append({"k": len(atual), "removida": f, "AP": r.ap, "Δ vs completo": m, "erro-padrão Δ": ep,
                    "divisões que perde": perde, "perde de forma consistente": consistente, "_cols": list(atual), "_r": r})
    run("enxugar_tras_k%02d" % len(atual), "enxugar", {"k": len(atual), "removida": f, "features": ",".join(atual)},
        metricas={"delta_vs_completo": m}, r=r)
    if consistente and len(atual) < 10:     # ja passou do ponto: nao precisa descer ate 1
        break
print("%.0fs" % (time.time() - t0))
cam = pd.DataFrame(caminho).set_index("k")
cam.drop(columns=["_cols", "_r"]).to_csv(SAIDA + "/tabelas/1_eliminacao_para_tras.csv")
cam.drop(columns=["_cols", "_r"]).round(4)
""")

code("""
validos = [p for p in caminho if not p["perde de forma consistente"]]
escolha = min(validos, key=lambda p: p["k"])
k_min, enxuto, r_enx = escolha["k"], escolha["_cols"], escolha["_r"]
print("menor conjunto sem perda consistente: k = %d de 28 (método A achou %d)" % (k_min, k_a))
print("features:", enxuto)
print("removidas:", [c for c in TODAS if c not in enxuto])
por_div = pd.DataFrame({"completo (28)": completo.ap_por_divisao, "enxuto (%d)" % k_min: r_enx.ap_por_divisao},
                       index=["divisão %d" % i for i in range(1, 6)])
por_div["Δ"] = por_div.iloc[:, 1] - por_div.iloc[:, 0]
por_div.loc["média"] = por_div.mean()
por_div.round(3).to_csv(SAIDA + "/tabelas/1_enxuto_por_divisao.csv")
m, ep, g, _ = comparar(r_enx, completo)
print("Δ = %+.3f ± %.3f (1 erro-padrão) | enxuto ganha em %d de 5 divisões" % (m, ep, g))
# a mesma selecao com o random forest "oficial" (n_jobs=-1), para registro
r_ofic = validar(montar_sub(rf(), enxuto), X, y, nome="enxuto (%d), conferência" % k_min)
run("enxugar_escolhido", "enxugar", {"k": k_min, "features": ",".join(enxuto)}, r=r_ofic)
pd.Series(enxuto, name="features finais").to_csv(SAIDA + "/tabelas/1_features_finais.csv", index=False)
por_div.round(3)
""")

code("""
fig, ax = plt.subplots(figsize=(8, 3.2))
ks = list(passos)
ax.plot(ks, [passos[k]["AP"] for k in ks], marker="o", ms=3, color="#9fc5e8", label="A: adição por ranking")
kb = list(cam.index)
ax.plot(kb, cam.AP, marker="o", color="#2a6f97", label="B: eliminação para trás")
ax.axhline(completo.ap, color="#999", ls="--", label="completo (28)")
ax.axvline(k_min, color="#c0392b", ls=":", label="escolhido k=%d" % k_min)
ax.set_xlabel("nº de features"); ax.set_ylabel("AP temporal"); ax.legend(fontsize=8)
ax.set_title("Enxugar: AP x nº de features")
fig.tight_layout(); fig.savefig(SAIDA + "/figuras/1_enxugar.png", dpi=130); plt.show()
""")

# ------------------------------------------------------------------ 2 buscar
md("""
## 2. Buscar

`RandomizedSearchCV` sobre o pipeline do campeão (random forest), com `TimeSeriesSplit(5)` e
`scoring="average_precision"`. **Cada combinação sorteada vira um run** no MLflow.

Atenção: o `RandomizedSearchCV` mede a **média das AP de cada divisão**, enquanto o `validar` da
disciplina mede a AP das previsões fora da amostra **juntas** (0,617). Para comparar maçã com
maçã, o baseline também é medido pelo mesmo `cross_validate`, e no fim o vencedor é revalidado
com a régua da disciplina, divisão a divisão.
""")

code("""
base_pipe = montar(rf(), escala=None)          # = candidatos()["random_forest"]
cv = TimeSeriesSplit(n_splits=5)
base_cv = cross_validate(base_pipe, X, y, cv=cv, scoring="average_precision")["test_score"]
print("baseline (média por divisão): %.3f ± %.3f" % (base_cv.mean(), base_cv.std()))

espaco = {
    "modelo__n_estimators": randint(100, 600),
    "modelo__min_samples_leaf": randint(1, 15),
    "modelo__max_features": ["sqrt", "log2", 0.2, 0.35, 0.5],
    "modelo__max_depth": [None, 6, 10, 16, 24],
    "modelo__class_weight": [None, "balanced_subsample"],
}
t0 = time.time()
busca = RandomizedSearchCV(base_pipe, espaco, n_iter=30, cv=cv, scoring="average_precision",
                           random_state=42, n_jobs=1, refit=False).fit(X, y)
print("%.0fs" % (time.time() - t0))
res = pd.DataFrame(busca.cv_results_)
for i, row in res.iterrows():
    with mlflow.start_run(run_name="busca_%02d" % i):
        mlflow.set_tag("item", "buscar")
        mlflow.log_params({k.replace("param_modelo__", ""): str(row[k]) for k in res if k.startswith("param_")})
        mlflow.log_metrics({"cv_ap_media_divisoes": row.mean_test_score, "cv_ap_desvio": row.std_test_score,
                            **{"ap_divisao_%d" % (j + 1): row["split%d_test_score" % j] for j in range(5)},
                            "ganho_vs_baseline": row.mean_test_score - base_cv.mean()})
cols = [c for c in res if c.startswith("param_")] + ["mean_test_score", "std_test_score", "rank_test_score"]
top = res[cols].sort_values("rank_test_score").rename(columns=lambda c: c.replace("param_modelo__", ""))
top.to_csv(SAIDA + "/tabelas/2_busca_todas.csv", index=False)
top.head(10).round(3)
""")

code("""
melhor = busca.best_params_
print("melhor combinação:", melhor)
r_base = validar(base_pipe, X, y, nome="baseline (campeão)")
r_best = validar(clone(base_pipe).set_params(**melhor), X, y, nome="melhor da busca  ")
m, ep, g, real = comparar(r_best, r_base)
print("\\nganho = %+.3f ± %.3f (1 erro-padrão) | ganha em %d de 5 divisões | ganhou mais que o ruído? %s"
      % (m, ep, g, "SIM" if real and m > 0 else "NÃO"))
print("variação natural entre divisões do baseline: ±%.3f" % r_base.ap_desvio)
d = pd.DataFrame({"baseline": r_base.ap_por_divisao, "melhor da busca": r_best.ap_por_divisao},
                 index=["divisão %d" % i for i in range(1, 6)])
d["Δ"] = d["melhor da busca"] - d["baseline"]; d.loc["média"] = d.mean()
d.round(3).to_csv(SAIDA + "/tabelas/2_busca_vencedor_por_divisao.csv")
run("busca_vencedor_revalidado", "buscar", melhor, metricas={"ganho": m, "ganho_ep": ep}, r=r_best)
d.round(3)
""")

code("""
fig, ax = plt.subplots(figsize=(8, 3.2))
s = res.sort_values("mean_test_score")
ax.errorbar(range(len(s)), s.mean_test_score, yerr=s.std_test_score / np.sqrt(5), fmt="o", color="#2a6f97",
            ecolor="#9fc5e8", label="tentativas (± 1 erro-padrão)")
ax.axhline(base_cv.mean(), color="#c0392b", ls="--", label="baseline")
ax.set_xlabel("tentativas, da pior para a melhor"); ax.set_ylabel("AP (média das divisões)")
ax.set_title("Buscar: 30 tentativas vs. baseline"); ax.legend()
fig.tight_layout(); fig.savefig(SAIDA + "/figuras/2_busca.png", dpi=130); plt.show()
""")

# ------------------------------------------------------------------ 3 reamostrar
md("""
## 3. Reamostrar

Duas famílias (logística L1 C=0,3 e random forest) × três tratamentos do desbalanceamento:
**nenhum**, **`class_weight="balanced"`** e **SMOTE** — o SMOTE fica **dentro** do pipeline
(`imblearn.pipeline.Pipeline`), depois do preparo, para que os exemplos sintéticos sejam
criados só com o treino de cada divisão (fora dele, haveria vazamento).

Calibração: **Brier** (erro quadrático da probabilidade; menor é melhor), **nota média vs. taxa
real de fraude** e a curva de calibração.
""")

code("""
def com_smote(pipe):
    return ImbPipeline(pipe.steps[:-1] + [("smote", SMOTE(random_state=0)), pipe.steps[-1]])

lr = lambda cw=None: LogisticRegression(penalty="l1", C=0.3, solver="liblinear", max_iter=5000, random_state=0, class_weight=cw)
rfc = lambda cw=None: RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=0, n_jobs=-1, class_weight=cw)
variantes = {
    ("logística", "nenhum"): montar(lr()),
    ("logística", "balanced"): montar(lr("balanced")),
    ("logística", "SMOTE"): com_smote(montar(lr())),
    ("random forest", "nenhum"): montar(rfc()),
    ("random forest", "balanced"): montar(rfc("balanced_subsample")),
    ("random forest", "SMOTE"): com_smote(montar(rfc())),
}
rs, linhas = {}, {}
for (fam, trat), p in variantes.items():
    r = validar(p, X, y, mostrar=False); rs[(fam, trat)] = r
    ok = ~np.isnan(r.oof); pp, yy = r.oof[ok], r.y[ok]
    linhas[(fam, trat)] = {"AP": r.ap, "± divisões": r.ap_desvio, "AUC": r.auc, "pegas 10%": r.pegas_10,
                           "Brier": brier_score_loss(yy, pp), "nota média": pp.mean(), "fraude real": yy.mean()}
    run("reamostrar_%s_%s" % (fam.replace(" ", "_"), trat), "reamostrar", {"familia": fam, "tratamento": trat},
        metricas={"brier": linhas[(fam, trat)]["Brier"], "nota_media": pp.mean()}, r=r)
reamostra = pd.DataFrame(linhas).T
reamostra.round(3).to_csv(SAIDA + "/tabelas/3_reamostrar.csv")
reamostra.round(3)
""")

code("""
for fam in ["logística", "random forest"]:
    for trat in ["balanced", "SMOTE"]:
        m, ep, g, real = comparar(rs[(fam, trat)], rs[(fam, "nenhum")])
        print("%-13s %-8s vs nenhum: ΔAP %+.3f ± %.3f | ganha em %d/5 | diferença real? %s"
              % (fam, trat, m, ep, g, "sim" if real else "não"))
""")

code("""
fig, eixos = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
cores = {"nenhum": "#2a6f97", "balanced": "#e67e22", "SMOTE": "#8e44ad"}
for ax, fam in zip(eixos, ["logística", "random forest"]):
    for trat in cores:
        r = rs[(fam, trat)]; ok = ~np.isnan(r.oof)
        real, dita = calibration_curve(r.y[ok], r.oof[ok], n_bins=8, strategy="quantile")
        ax.plot(dita, real, marker="o", color=cores[trat], label="%s (Brier %.3f)" % (trat, linhas[(fam, trat)]["Brier"]))
    ax.plot([0, 1], [0, 1], ls="--", color="#999", lw=1)
    ax.set_title(fam); ax.set_xlabel("nota prevista"); ax.legend(fontsize=8)
eixos[0].set_ylabel("fraude real")
fig.suptitle("Reamostrar: calibração (diagonal = perfeito)")
fig.tight_layout(); fig.savefig(SAIDA + "/figuras/3_calibracao.png", dpi=130); plt.show()
""")

# ------------------------------------------------------------------ 4 recompra
md("""
## 4. Recompra — `comprou_mes_seguinte`

A tabela `analytics.ds_cliente_mes` (gabarito `03_ds_cliente_mes.sql` do repositório
`jornada_dados_modelagem_ds`) foi criada a partir do mesmo Data Warehouse deste repositório:
**uma linha por cliente por mês**, inclusive nos meses sem compra, e o rótulo é se o cliente
compra **no mês seguinte** (nulo no último mês, que ainda não aconteceu).

Validação temporal por mês: treina com os meses anteriores, valida no mês seguinte
(treino abr → valida mai; abr–mai → jun; abr–jun → jul). Como ~79% recompram, além da AP da
recompra, meço a **AP de "não recompra"** (quem vai sumir), que é o que o negócio usaria para agir.
""")

code("""
cm = sql("SELECT * FROM analytics.ds_cliente_mes ORDER BY id_pessoa, mes")
cm["mes"] = pd.to_datetime(cm["mes"]); cm["valor_total"] = cm["valor_total"].astype(float)
g = cm.groupby("id_pessoa")
cm["comprou_no_mes"] = (cm.qtd_pedidos > 0).astype(int)
cm["qtd_pedidos_mes_anterior"] = g.qtd_pedidos.shift(1)
cm["valor_3m"] = g.valor_total.transform(lambda s: s.rolling(3, min_periods=1).sum())
cm["meses_comprando_3m"] = g.comprou_no_mes.transform(lambda s: s.rolling(3, min_periods=1).sum())
# meses desde a ultima compra (0 = comprou neste mes); nulo se nunca comprou na janela
ult = cm["mes"].where(cm.comprou_no_mes == 1)
cm["ultima_compra"] = ult.groupby(cm.id_pessoa).ffill()
cm["meses_sem_comprar"] = ((cm.mes.dt.year - cm.ultima_compra.dt.year) * 12 + cm.mes.dt.month - cm.ultima_compra.dt.month)
FEAT = ["qtd_pedidos", "valor_total", "meses_de_cliente", "qtd_pedidos_3m", "comprou_no_mes",
        "qtd_pedidos_mes_anterior", "valor_3m", "meses_comprando_3m", "meses_sem_comprar"]
rot = cm[cm.comprou_mes_seguinte.notna()].copy()
rot["y"] = rot.comprou_mes_seguinte.astype(int)
print(rot.groupby(rot.mes.dt.strftime("%Y-%m")).y.agg(["size", "mean"]).round(3))
""")

code("""
modelos_rc = {
    "regra: qtd_pedidos_3m": None,
    "logística": make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                               LogisticRegression(max_iter=2000)),
    "random forest": make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                   RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=0, n_jobs=-1)),
    "boosting": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, random_state=0),
}
meses = sorted(rot.mes.unique())
linhas = []
for nome, m in modelos_rc.items():
    for mv in meses[1:]:
        tr, va = rot[rot.mes < mv], rot[rot.mes == mv]
        p = va.qtd_pedidos_3m.to_numpy(float) if m is None else clone(m).fit(tr[FEAT], tr.y).predict_proba(va[FEAT])[:, 1]
        pc = p if m is None else p
        linhas.append({"modelo": nome, "mês validado": pd.Timestamp(mv).strftime("%Y-%m"),
                       "AP recompra": average_precision_score(va.y, p),
                       "AP não-recompra": average_precision_score(1 - va.y, -p),
                       "AUC": roc_auc_score(va.y, p),
                       "Brier": np.nan if m is None else brier_score_loss(va.y, p),
                       "taxa não-recompra": 1 - va.y.mean()})
rc = pd.DataFrame(linhas)
rc.round(3).to_csv(SAIDA + "/tabelas/4_recompra_por_mes.csv", index=False)
resumo = rc.groupby("modelo")[["AP recompra", "AP não-recompra", "AUC", "Brier"]].agg(["mean", "std"])
resumo.round(3).to_csv(SAIDA + "/tabelas/4_recompra_resumo.csv")
mlflow.set_experiment("desafio_pleno_recompra")
for nome in modelos_rc:
    s = rc[rc.modelo == nome]
    with mlflow.start_run(run_name="recompra_" + nome.split(":")[0].replace(" ", "_")):
        mlflow.set_tag("item", "recompra")
        mlflow.log_params({"modelo": nome, "features": ",".join(FEAT) if modelos_rc[nome] is not None else "qtd_pedidos_3m"})
        mlflow.log_metrics({"ap_recompra": s["AP recompra"].mean(), "ap_nao_recompra": s["AP não-recompra"].mean(),
                            "auc": s.AUC.mean(), "ap_nao_recompra_desvio": s["AP não-recompra"].std(),
                            **({"brier": s.Brier.mean()} if modelos_rc[nome] is not None else {})})
mlflow.set_experiment("desafio_pleno")
rc.pivot(index="mês validado", columns="modelo", values="AP não-recompra").round(3)
""")

code("""
resumo.round(3)
""")

code("""
piv = rc.pivot(index="mês validado", columns="modelo", values="AP não-recompra")
fig, ax = plt.subplots(figsize=(8, 3.2))
for c in piv: ax.plot(piv.index, piv[c], marker="o", label=c)
ax.plot(piv.index, rc.groupby("mês validado")["taxa não-recompra"].first(), ls="--", color="#999", label="acaso (taxa)")
ax.set_ylabel("AP de não-recompra"); ax.set_title("Recompra: quem NÃO volta no mês seguinte"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(SAIDA + "/figuras/4_recompra.png", dpi=130); plt.show()
""")

md("""
## Conclusões

As conclusões numéricas (com o ±) estão no `README.md` da pasta de entrega, escritas a partir
das tabelas acima (`tabelas/*.csv`).
""")

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, sys.argv[1])
print("ok", sys.argv[1])
