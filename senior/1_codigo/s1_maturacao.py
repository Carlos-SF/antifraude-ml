"""
Senior 1 - Maturacao do rotulo.

A fraude leva ate 4 dias para ser confirmada (fato_pedidos.dt_fraude). Na trilha, a validacao treina com
o rotulo de HOJE: um pedido de ontem ja aparece como fraude no treino. Em producao isso nao acontece -
no momento do retreino, as fraudes dos ultimos dias ainda estao marcadas como legitimas.

Para cada divisao do TimeSeriesSplit, o "momento do treino" e o 1o pedido da validacao. Comparo:

    rotulo   oraculo  = o rotulo de hoje (o que a trilha faz: otimista)
             realista = so e fraude se dt_fraude <= momento do treino (o que se sabe de verdade)
    gap      0, 1, 2, 4, 7 dias entre o fim do treino e o inicio da validacao

A validacao e SEMPRE a mesma (mesmos pedidos, rotulo final), entao as comparacoes sao pareadas.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
from sklearn.base import clone
from sklearn.metrics import average_precision_score
from sklearn.model_selection import TimeSeriesSplit

from liga import dados, sql, candidatos, medir
from comum import SAIDA, preparar_mlflow, comparar

X, y = dados()
conf = sql("SELECT id_pedido, max(dt_fraude) AS dt_fraude FROM fato_pedidos GROUP BY 1").set_index("id_pedido")
dt_fraude = pd.to_datetime(X.id_pedido.map(conf.dt_fraude)).to_numpy()
dt = X.dt_venda.to_numpy()

atraso = (pd.Series(dt_fraude[y == 1]) - pd.Series(dt[y == 1])).dt.total_seconds() / 86400
print("atraso da confirmacao (dias): mediana %.1f | p90 %.1f | max %.1f" % tuple(atraso.quantile([.5, .9, 1])))
por_dia = len(X) / ((dt.max() - dt.min()) / np.timedelta64(1, "D"))
print("%.1f pedidos por dia -> 4 dias ~ %d linhas" % (por_dia, round(4 * por_dia)))

modelo = candidatos()["random_forest"]          # o campeao da trilha
divisoes = list(TimeSeriesSplit(n_splits=5).split(X))


def validar_maturacao(rotulo, gap_dias):
    oof = np.full(len(y), np.nan)
    aps, imaturas, linhas_fora = [], [], []
    for treino, valida in divisoes:
        momento = dt[valida[0]]
        tr = treino[dt[treino] <= momento - np.timedelta64(int(gap_dias * 86400), "s")]
        conhecido = (y[tr] == 1) & (dt_fraude[tr] <= momento)
        y_tr = y[tr] if rotulo == "oraculo" else conhecido.astype(int)
        imaturas.append(int(y[tr].sum() - conhecido.sum()))
        linhas_fora.append(len(treino) - len(tr))
        m = clone(modelo).fit(X.iloc[tr], y_tr)
        oof[valida] = m.predict_proba(X.iloc[valida])[:, 1]
        aps.append(average_precision_score(y[valida], oof[valida]))
    ok = ~np.isnan(oof)
    med = medir(y[ok], oof[ok])
    return {"aps": aps, "oof": oof, "imaturas": imaturas, "linhas_fora": linhas_fora, **med,
            "nota_media": float(oof[ok].mean()), "threshold_10": float(np.nanquantile(oof, 0.90))}


preparar_mlflow(limpar_item="maturacao")
res = {}
for rotulo in ["oraculo", "realista"]:
    for gap in [0, 1, 2, 4, 7]:
        r = validar_maturacao(rotulo, gap)
        res[(rotulo, gap)] = r
        with mlflow.start_run(run_name="maturacao_%s_gap%d" % (rotulo, gap)):
            mlflow.set_tag("item", "maturacao")
            mlflow.log_params({"rotulo": rotulo, "gap_dias": gap, "modelo": "random_forest (campeao)"})
            mlflow.log_metrics({"cv_ap": r["ap"], "cv_auc": r["auc"], "cv_pegas_10": r["pegas_10"],
                                "nota_media": r["nota_media"], "threshold_10": r["threshold_10"],
                                "fraudes_imaturas_no_treino": float(np.mean(r["imaturas"])),
                                **{"ap_divisao_%d" % (i + 1): v for i, v in enumerate(r["aps"])}})
        print("%-8s gap %d: AP %.3f | pegas 10%% %.3f | fraudes imaturas no treino por divisao %s"
              % (rotulo, gap, r["ap"], r["pegas_10"], r["imaturas"]))

# ---- tabela resumo, tudo contra a trilha (oraculo, gap 0)
base = res[("oraculo", 0)]
linhas = {}
for (rotulo, gap), r in res.items():
    m, ep, ganha, real = comparar(r["aps"], base["aps"])
    linhas["%s, gap %d d" % (rotulo, gap)] = {
        "AP": r["ap"], "pegas 10%": r["pegas_10"], "AUC": r["auc"], "nota média": r["nota_media"],
        "threshold p/ 10%": r["threshold_10"], "fraudes imaturas no treino (média/div.)": np.mean(r["imaturas"]),
        "linhas fora do treino (média/div.)": np.mean(r["linhas_fora"]),
        "Δ AP vs trilha": m, "erro-padrão Δ": ep, "divisões que ganha": ganha, "diferença real?": real}
resumo = pd.DataFrame(linhas).T
resumo.to_csv(SAIDA + "/tabelas/1_maturacao_resumo.csv")
print(resumo.drop(columns=["AUC"]).round(3).to_string())

# ---- divisao a divisao: as tres situacoes que importam
cen = {"trilha (oráculo, gap 0)": ("oraculo", 0), "produção sem gap (realista, gap 0)": ("realista", 0),
       "produção com gap 4 d (realista, gap 4)": ("realista", 4)}
pdiv = pd.DataFrame({n: res[k]["aps"] for n, k in cen.items()}, index=["divisão %d" % i for i in range(1, 6)])
pdiv["imaturas (gap 0)"] = res[("realista", 0)]["imaturas"]
pdiv.loc["média"] = pdiv.mean()
pdiv.round(3).to_csv(SAIDA + "/tabelas/1_maturacao_por_divisao.csv")
print(pdiv.round(3).to_string())

for a, b in [(("realista", 0), ("oraculo", 0)), (("realista", 4), ("realista", 0)), (("realista", 4), ("oraculo", 0))]:
    m, ep, g, real = comparar(res[a]["aps"], res[b]["aps"])
    print("%s - %s: ΔAP %+.3f ± %.3f | ganha em %d/5 | real? %s" % (a, b, m, ep, g, real))

# ---- figura
fig, ax = plt.subplots(figsize=(8, 3.4))
gaps = [0, 1, 2, 4, 7]
for rotulo, cor in [("oraculo", "#9fc5e8"), ("realista", "#2a6f97")]:
    ap = [res[(rotulo, g)]["ap"] for g in gaps]
    ep = [comparar(res[(rotulo, g)]["aps"], base["aps"])[1] for g in gaps]
    ax.errorbar(gaps, ap, yerr=ep, marker="o", capsize=3, color=cor, label="rótulo " + rotulo)
ax.axvline(4, color="#c0392b", ls=":", label="maturação máx. (4 d)")
ax.set_xlabel("gap entre treino e validação (dias)"); ax.set_ylabel("AP temporal")
ax.set_title("Maturação do rótulo: AP x gap (barras = 1 erro-padrão da diferença pareada)")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(SAIDA + "/figuras/1_maturacao.png", dpi=130)

# ---- o outro lado: MEDIR cedo demais. O campeao pontua cada semana do teste (ja aberto na etapa 9);
# a AP e calculada com os rotulos que existiam d dias depois do fim da semana.
from liga import dados_de_teste
Xt, yt = dados_de_teste()
ft = pd.to_datetime(Xt.id_pedido.map(conf.dt_fraude)).to_numpy()
pt = clone(modelo).fit(X, y).predict_proba(Xt)[:, 1]
semana = Xt.dt_venda.dt.to_period("W-SUN")
linhas = []
for s in sorted(semana.unique())[:-1]:            # a ultima semana do teste e parcial
    i = (semana == s).to_numpy()
    fim = s.end_time.to_datetime64()
    for d in [0, 1, 2, 3, 4]:
        conhecido = ((yt[i] == 1) & (ft[i] <= fim + np.timedelta64(d, "D"))).astype(int)
        linhas.append({"semana": str(s.start_time.date()), "dias após o fim da semana": d,
                       "fraudes conhecidas": int(conhecido.sum()), "fraudes reais": int(yt[i].sum()),
                       "AP medida": average_precision_score(conhecido, pt[i]) if conhecido.sum() else np.nan,
                       "AP real": average_precision_score(yt[i], pt[i])})
med = pd.DataFrame(linhas)
med.round(3).to_csv(SAIDA + "/tabelas/1_medir_cedo_por_semana.csv", index=False)
cedo = med.groupby("dias após o fim da semana")[["fraudes conhecidas", "fraudes reais", "AP medida", "AP real"]].mean()
cedo["fraudes conhecidas (%)"] = cedo["fraudes conhecidas"] / cedo["fraudes reais"]
cedo.round(3).to_csv(SAIDA + "/tabelas/1_medir_cedo_resumo.csv")
print(cedo.round(3).to_string())
with mlflow.start_run(run_name="maturacao_medir_cedo"):
    mlflow.set_tag("item", "maturacao")
    mlflow.log_metrics({"ap_medida_d%d" % d: float(v) for d, v in cedo["AP medida"].items()} |
                       {"ap_real": float(cedo["AP real"].iloc[0])})
print("ok")
