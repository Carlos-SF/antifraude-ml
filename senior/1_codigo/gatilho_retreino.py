"""
Senior 4 - Gatilho de retreino, automatizado.

    python gatilho_retreino.py                      # avalia "hoje" (o ultimo pedido no DW)
    python gatilho_retreino.py --hoje 2026-08-20    # avalia como se fosse aquele dia
    python gatilho_retreino.py --simular            # roda toda semana do teste e grava a linha do tempo
    python gatilho_retreino.py --executar           # se a decisao for RETREINAR, retreina e registra @candidato_auto

A REGRA (a mesma escrita no README da entrega):

  0. So conta pedido MADURO: dt_venda <= hoje - 4 dias (a fraude leva ate 4 dias para ser confirmada;
     medir antes subestima a AP em ate 0,15 - item 1).
  1. VOLUME. A AP so e julgada com >= 300 pedidos maduros e >= 15 fraudes na janela (ate 28 dias).
     Com menos, o intervalo e largo demais: a decisao e ESPERAR, nunca retreinar.
  2. AP COM INTERVALO. RETREINAR se o limite SUPERIOR do IC 90% (bootstrap) da AP na janela ficar
     abaixo da AP de referencia (a prova final da etapa 9, 0,757): o modelo piorou com confianca.
  3. PSI (sem rotulo, ultimos 14 dias). Sobre a NOTA do modelo e as colunas que nao crescem com o
     calendario. PSI > 0,25 = ALERTA (investigar: e dado, e feature ou e o mundo?). Drift sozinho nao
     retreina; drift + fila >= 1,5x a capacidade com o threshold fixo por 2 avaliacoes seguidas = RETREINAR.
  4. ROTINA. >= 1.000 pedidos maduros novos desde o fim do treino do @champion, ou 90 dias = RETREINAR
     (incorporar dados novos), mesmo sem piora.

  O retreino NUNCA promove sozinho: nasce @candidato_auto. Promover para @champion e decisao humana, depois
  de comparar divisao a divisao com o campeao (regra do ±) e de rodar em sombra como @challenger.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import mlflow
from mlflow import MlflowClient
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from liga import sql, arrumar, candidatos, validar, registrar_versao, MODELO  # noqa: E402
from liga.dados import COLUNAS, NUMERICAS, BOOLEANAS, CATEGORICAS  # noqa: E402
from liga.monitoramento import psi  # noqa: E402
from comum import SAIDA, preparar_mlflow, ap_bootstrap  # noqa: E402

MATURACAO_DIAS = 4
JANELA_AP_DIAS, JANELA_PSI_DIAS = 28, 14
MIN_PEDIDOS, MIN_FRAUDES = 300, 15
AP_REFERENCIA = 0.757
PSI_ALERTA = 0.25
FILA_MAX = 1.5            # x a capacidade
CAPACIDADE = 0.10
ROTINA_PEDIDOS, ROTINA_DIAS = 1000, 90
# alias do retreino automatico: separado do @candidato da etapa 11, para nao sobrescrever a evidencia da trilha
ALIAS_RETREINO = "candidato_auto"
# colunas que mudam com o calendario (etapa 11): o alarme delas e de feature, nao de mundo
CRESCEM_COM_O_TEMPO = {"qtd_pedidos_total", "qtd_dispositivos", "dias_de_cadastro", "valor_medio_pedido",
                       "dias_desde_ultimo_pedido", "is_dispositivo_novo"}
VIGIADAS = [c for c in NUMERICAS + BOOLEANAS + CATEGORICAS if c not in CRESCEM_COM_O_TEMPO]


def carregar_base():
    df = sql("""SELECT p.*, f.dt_fraude, f.y_final
                FROM ml.pedidos p
                JOIN (SELECT id_pedido, max(dt_fraude) AS dt_fraude, bool_or(is_fraude)::int AS y_final
                      FROM fato_pedidos GROUP BY 1) f USING (id_pedido)
                ORDER BY dt_venda, id_pedido""")
    df["dt_fraude"] = pd.to_datetime(df.dt_fraude)
    return pd.concat([arrumar(df[COLUNAS]), df[["particao", "dt_fraude", "y_final"]]], axis=1)


def campeao():
    cli = MlflowClient()
    mv = cli.get_model_version_by_alias(MODELO, "champion")
    modelo = mlflow.sklearn.load_model("models:/%s@champion" % MODELO)
    # o retreino automatico grava a tag; as versoes da trilha (etapa 9) treinaram ate o fim da particao de treino
    fim_treino = pd.Timestamp(mv.tags.get("fim_treino", "2026-07-02 23:59:59"))
    return modelo, mv, float(mv.tags["threshold"]), fim_treino


def avaliar(base, modelo, threshold, fim_treino, hoje, historico_fila=()):
    hoje = pd.Timestamp(hoje)
    maduro_ate = hoje - pd.Timedelta(days=MATURACAO_DIAS)
    depois = base[(base.dt_venda > fim_treino) & (base.dt_venda <= hoje)]
    ref = base[base.dt_venda <= fim_treino]

    # rotulo como era conhecido HOJE (nao o de agora)
    janela = depois[(depois.dt_venda <= maduro_ate) & (depois.dt_venda > maduro_ate - pd.Timedelta(days=JANELA_AP_DIAS))]
    y = ((janela.y_final == 1) & (janela.dt_fraude <= hoje)).astype(int).to_numpy()
    s = {"hoje": str(hoje.date()), "maduro_ate": str(maduro_ate.date()), "pedidos_maduros": len(janela),
         "fraudes_maduras": int(y.sum())}
    if len(janela) >= MIN_PEDIDOS and y.sum() >= MIN_FRAUDES:
        p = modelo.predict_proba(janela[COLUNAS])[:, 1]
        lo, hi = ap_bootstrap(y, p)
        s.update({"ap": float(average_precision_score(y, p)), "ap_ic90_inf": lo, "ap_ic90_sup": hi})
    recentes = depois[depois.dt_venda > hoje - pd.Timedelta(days=JANELA_PSI_DIAS)]
    if len(recentes):
        nota_ref = modelo.predict_proba(ref[COLUNAS].tail(len(ref) // 4))[:, 1]   # o ultimo quarto do treino
        nota = modelo.predict_proba(recentes[COLUNAS])[:, 1]
        psis = {c: psi(ref[c], recentes[c]) for c in VIGIADAS}
        s.update({"pedidos_14d": len(recentes), "psi_nota": psi(nota_ref, nota),
                  "psi_max_coluna": max(psis.values()), "coluna_psi_max": max(psis, key=psis.get),
                  "fila_threshold_fixo": float((nota >= threshold).mean())})
    s["maduros_desde_treino"] = int((depois.dt_venda <= maduro_ate).sum())
    s["dias_desde_treino"] = int((hoje - fim_treino).days)

    motivos, decisao = [], "NADA"
    if "ap" not in s:
        motivos.append("volume insuficiente para julgar a AP (%d pedidos, %d fraudes maduras)" % (len(janela), y.sum()))
    elif s["ap_ic90_sup"] < AP_REFERENCIA:
        motivos.append("AP piorou com confiança: IC90 [%.2f, %.2f] abaixo de %.3f" % (lo, hi, AP_REFERENCIA))
        decisao = "RETREINAR"
    drift = s.get("psi_nota", 0) > PSI_ALERTA or s.get("psi_max_coluna", 0) > PSI_ALERTA
    fila_cheia = s.get("fila_threshold_fixo", 0) >= FILA_MAX * CAPACIDADE
    if drift:
        motivos.append("drift: PSI nota %.2f, máx coluna %.2f (%s)" % (s["psi_nota"], s["psi_max_coluna"], s["coluna_psi_max"]))
        decisao = "ALERTA" if decisao == "NADA" else decisao
    if drift and fila_cheia and historico_fila and historico_fila[-1]:
        motivos.append("drift + fila >= %.0f%% por 2 avaliações seguidas" % (100 * FILA_MAX * CAPACIDADE))
        decisao = "RETREINAR"
    if s["maduros_desde_treino"] >= ROTINA_PEDIDOS or s["dias_desde_treino"] >= ROTINA_DIAS:
        motivos.append("rotina: %d pedidos maduros novos / %d dias desde o treino" % (s["maduros_desde_treino"], s["dias_desde_treino"]))
        decisao = "RETREINAR"
    s.update({"decisao": decisao, "motivos": " | ".join(motivos) or "tudo dentro do esperado",
              "_drift_fila": bool(drift and fila_cheia)})
    return s


def retreinar(base, hoje, fim_treino):
    """O mesmo pipeline do campeao, com tudo que esta MADURO hoje. Nasce @candidato_auto."""
    hoje = pd.Timestamp(hoje)
    d = base[base.dt_venda <= hoje - pd.Timedelta(days=MATURACAO_DIAS)]
    y = ((d.y_final == 1) & (d.dt_fraude <= hoje)).astype(int).to_numpy()
    X = d[COLUNAS].reset_index(drop=True)
    pipe = candidatos()["random_forest"]
    cv = validar(pipe, X, y, nome="retreino automático")
    final = pipe.fit(X, y)
    v = registrar_versao("retreino_automatico", "senior", final, X, float(np.nanquantile(cv.oof, 1 - CAPACIDADE)),
                         descricao="random_forest (retreino automático, dados até %s)" % d.dt_venda.max().date(),
                         metricas=cv.metricas(), params={"gatilho_hoje": str(hoje.date()), "linhas": len(X)})
    cli = MlflowClient()
    cli.set_model_version_tag(MODELO, v, "fim_treino", str(d.dt_venda.max()))
    cli.set_registered_model_alias(MODELO, ALIAS_RETREINO, v)
    return v


def gravar(s):
    with mlflow.start_run(run_name="gatilho_%s" % s["hoje"]):
        mlflow.set_tag("item", "gatilho")
        mlflow.set_tags({"decisao": s["decisao"], "motivos": s["motivos"][:4900]})
        mlflow.log_params({"hoje": s["hoje"]})
        mlflow.log_metrics({k: float(v) for k, v in s.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--hoje"); a.add_argument("--simular", action="store_true"); a.add_argument("--executar", action="store_true")
    args = a.parse_args()
    base = carregar_base()
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    modelo, mv, threshold, fim_treino = campeao()
    print("@champion = v%s | threshold %.3f | treino até %s" % (mv.version, threshold, fim_treino))
    if args.simular:
        preparar_mlflow(limpar_item="gatilho")
        datas = pd.date_range("2026-07-13", base.dt_venda.max().normalize() + pd.Timedelta(days=4), freq="7D")
        linhas, hist = [], []
        for h in datas:
            s = avaliar(base, modelo, threshold, fim_treino, h, hist); hist.append(s.pop("_drift_fila")); gravar(s)
            linhas.append(s); print("%s  %-9s %s" % (s["hoje"], s["decisao"], s["motivos"]))
        pd.DataFrame(linhas).round(3).to_csv(SAIDA + "/tabelas/4_gatilho_linha_do_tempo.csv", index=False)
    else:
        preparar_mlflow()
        hoje = args.hoje or str(base.dt_venda.max().normalize() + pd.Timedelta(days=1))
        s = avaliar(base, modelo, threshold, fim_treino, hoje); s.pop("_drift_fila"); gravar(s)
        print(json.dumps(s, indent=2, ensure_ascii=False, default=str))
        if s["decisao"] == "RETREINAR" and args.executar:
            print("retreinando... nova versão @candidato_auto:", retreinar(base, hoje, fim_treino))
        elif s["decisao"] == "RETREINAR":
            print("(decisão RETREINAR: rode de novo com --executar para retreinar e registrar @candidato_auto)")
