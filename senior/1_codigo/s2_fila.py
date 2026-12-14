"""
Senior 2 - Fila por capacidade (POST /fila na API).

Para cada dia do teste e da semana sem rotulo, manda os pedidos do dia a API duas vezes:
  - regra antiga: /predict, revisa quem passa do threshold fixo (0,178)
  - regra nova:   /fila com fracao=0,10, revisa exatamente os 10% de maior nota
e compara o tamanho da fila e quantas fraudes cada uma pega. Depois simula a promocao da etapa 11.
"""
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import requests

from liga import dados_de_teste, pedidos_novos, rotulos_que_chegaram
from comum import SAIDA, preparar_mlflow

API = os.getenv("API_URL", "http://api:8000")
Xt, yt = dados_de_teste()
novos = pedidos_novos()
y_novos = rotulos_que_chegaram(novos.id_pedido)
tudo = pd.concat([Xt.assign(y=yt), novos.assign(y=y_novos)], ignore_index=True)


def corpo(df):
    return json.loads(df.drop(columns="y").to_json(orient="records", date_format="iso"))


def um_dia(df):
    p = requests.post(API + "/predict", json={"pedidos": corpo(df)}).json()
    f = requests.post(API + "/fila", json={"pedidos": corpo(df), "fracao": 0.10}).json()
    revisar_antigo = np.array([r["revisar"] for r in p["resultados"]])
    na_fila = df.id_pedido.isin([r["id_pedido"] for r in f["fila"]]).to_numpy()
    y = df.y.to_numpy()
    return {"pedidos": len(df), "fraudes": int(y.sum()),
            "fila threshold fixo": int(revisar_antigo.sum()), "fila capacidade (10%)": f["k"],
            "pegas threshold fixo": int(y[revisar_antigo].sum()), "pegas capacidade": int(y[na_fila].sum()),
            "nota de corte do dia": f["nota_de_corte"], "threshold fixo": f["threshold_fixo"]}


dias = {str(d): um_dia(g) for d, g in tudo.groupby(tudo.dt_venda.dt.date)}
t = pd.DataFrame(dias).T
t["% revisado threshold fixo"] = t["fila threshold fixo"] / t["pedidos"]
t.to_csv(SAIDA + "/tabelas/2_fila_por_dia.csv")

cap = 0.10
excesso = (t["% revisado threshold fixo"] > cap * 1.2).mean()
resumo = pd.Series({
    "dias": len(t), "pedidos": t.pedidos.sum(), "fraudes": t.fraudes.sum(),
    "revisados threshold fixo": t["fila threshold fixo"].sum(), "revisados capacidade": t["fila capacidade (10%)"].sum(),
    "fraudes pegas threshold fixo": t["pegas threshold fixo"].sum(), "fraudes pegas capacidade": t["pegas capacidade"].sum(),
    "% revisado/dia threshold fixo (mín)": t["% revisado threshold fixo"].min(),
    "% revisado/dia threshold fixo (máx)": t["% revisado threshold fixo"].max(),
    "dias em que o threshold fixo estoura a capacidade em +20%": excesso,
    "nota de corte do dia (mín)": t["nota de corte do dia"].min(), "nota de corte do dia (máx)": t["nota de corte do dia"].max(),
})

# a promocao da etapa 11, na semana sem rotulo
promo = novos.assign(y=y_novos)
promo["valor_total"] *= 2
promo.loc[promo.index % 2 == 0, "forma_pagamento"] = "cartao_credito"
antes, depois = um_dia(novos.assign(y=y_novos)), um_dia(promo)
promo_t = pd.DataFrame({"semana normal": antes, "com a promoção": depois}).T
promo_t.to_csv(SAIDA + "/tabelas/2_fila_promocao.csv")
print(resumo.round(3).to_string()); print(promo_t.to_string())

preparar_mlflow(limpar_item="fila")
with mlflow.start_run(run_name="fila_por_capacidade"):
    mlflow.set_tag("item", "fila")
    mlflow.log_params({"capacidade": cap, "dias": len(t), "rota": "POST /fila"})
    mlflow.log_metrics({"pegas_threshold_fixo": float(resumo["fraudes pegas threshold fixo"] / resumo.fraudes),
                        "pegas_capacidade": float(resumo["fraudes pegas capacidade"] / resumo.fraudes),
                        "revisado_threshold_fixo": float(resumo["revisados threshold fixo"] / resumo.pedidos),
                        "revisado_capacidade": float(resumo["revisados capacidade"] / resumo.pedidos),
                        "promo_fila_threshold_fixo": float(depois["fila threshold fixo"]),
                        "promo_fila_capacidade": float(depois["fila capacidade (10%)"])})
    mlflow.log_artifact(SAIDA + "/tabelas/2_fila_por_dia.csv")

fig, ax = plt.subplots(figsize=(9, 3.2))
x = pd.to_datetime(t.index)
ax.plot(x, 100 * t["% revisado threshold fixo"], color="#c0392b", lw=1, label="threshold fixo (0,178)")
ax.axhline(100 * cap, color="#2a6f97", lw=2, label="fila por capacidade (sempre 10%)")
ax.set_ylabel("% dos pedidos do dia na fila"); ax.legend(fontsize=8)
ax.set_title("Fila por capacidade x threshold fixo, dia a dia (teste + semana nova)")
fig.tight_layout(); fig.savefig(SAIDA + "/figuras/2_fila.png", dpi=130)
print("ok")
