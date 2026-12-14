# -*- coding: utf-8 -*-
"""
A API do antifraude: recebe pedidos, devolve a probabilidade de fraude e a
decisao (revisar ou nao).

    GET  /health            a API esta viva? tem modelo carregado?
    GET  /modelo            que versoes estao sendo servidas, e com que threshold
    POST /predict           pontua pedidos com o @champion (ou ?alias=challenger)
    POST /fila              recebe os pedidos do dia e devolve os k de maior nota (fila por capacidade)
    POST /recarregar        le o Model Registry de novo (depois de promover uma versao)
    GET  /docs              a documentacao interativa (Swagger): teste pelo navegador

Tres ideias que valem para qualquer API de modelo:

  1. A API NAO conhece o modelo: ela conhece um NOME e um ALIAS no MLflow
     (models:/antifraude@champion). Trocar o modelo em producao e mover o
     alias; nenhuma linha daqui muda.
  2. O threshold viaja COM a versao (uma tag no registry), nao fica solto
     num arquivo. Modelo e threshold sao um par: um nao vale sem o outro.
  3. O pedido passa pela MESMA funcao de tipos do treino (liga.dados.arrumar)
     e pelo MESMO pipeline (imputacao, features, codificacao, escala). Nada e
     recalculado a mao aqui: e o que evita a diferenca entre treino e producao.
"""
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime
from typing import List, Optional

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from pydantic import BaseModel, Field

from liga.dados import COLUNAS, arrumar
from liga.experimento import MODELO

MLFLOW = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
mlflow.set_tracking_uri(MLFLOW)
ALIASES = ("champion", "challenger")


@asynccontextmanager
async def ao_subir(_):
    for alias in ALIASES:
        try:
            carregar(alias)
        except Exception:           # noqa: BLE001  (sem modelo ainda: a API sobe mesmo assim)
            pass
    yield


app = FastAPI(
    title="Liga Sudoers - API do antifraude",
    version="1.0.0",
    lifespan=ao_subir,
    description="Serve o modelo `antifraude` registrado no MLflow. Etapa 10 da trilha.",
)


# ------------------------------------------------------------- o contrato
class Pedido(BaseModel):
    """
    Um pedido, com o que se sabe NO MOMENTO DA COMPRA (as colunas de ml.pedidos).
    Campos que podem faltar aceitam `null`: o pipeline sabe imputar.
    """
    id_pedido: Optional[int] = Field(None, description="devolvido na resposta, para você casar pedido e nota")
    id_pessoa: Optional[int] = None
    dt_venda: datetime = Field(..., description="data e hora da compra (ISO 8601)")
    valor_total: float = Field(..., ge=0)
    qtd_itens: int = Field(..., ge=1)
    qtd_categorias: Optional[int] = None
    peso_kg: Optional[float] = Field(None, description="nulo quando a balança não informou")
    forma_pagamento: Optional[str] = None
    categoria_principal: Optional[str] = None
    uf_compra: Optional[str] = None
    geohash5: Optional[str] = None
    device_id: Optional[str] = None
    dispositivo_modelo: Optional[str] = Field(None, description="nulo quando o aparelho não se identificou")
    dispositivo_sistema: Optional[str] = None
    is_fora_da_area: Optional[bool] = None
    is_uf_diferente_do_cadastro: Optional[bool] = None
    is_dispositivo_novo: Optional[bool] = None
    qtd_outras_contas_no_dispositivo: Optional[int] = None
    dias_de_cadastro: Optional[int] = None
    qtd_pedidos_total: Optional[int] = None
    qtd_pedidos_30d: Optional[int] = None
    valor_medio_pedido: Optional[float] = Field(None, description="nulo na primeira compra")
    dias_desde_ultimo_pedido: Optional[float] = Field(None, description="nulo na primeira compra")
    qtd_dispositivos: Optional[int] = None


class Entrada(BaseModel):
    pedidos: List[Pedido] = Field(..., min_length=1, max_length=1000)


class Nota(BaseModel):
    id_pedido: Optional[int]
    probabilidade: float
    revisar: bool


class Saida(BaseModel):
    modelo: str
    alias: str
    versao: str
    threshold: float
    resultados: List[Nota]


# ------------------------------------------------------ o modelo em memoria
_carregados = {}        # alias -> {"modelo", "versao", "threshold", "run_id", "carregado_em"}


def carregar(alias):
    """Le do Model Registry a versao que o alias aponta. Devolve None se o alias nao existir."""
    cliente = MlflowClient(tracking_uri=MLFLOW)
    try:
        mv = cliente.get_model_version_by_alias(MODELO, alias)
    except MlflowException:
        _carregados.pop(alias, None)
        return None
    if "threshold" not in mv.tags:
        raise HTTPException(503, "A versão %s (@%s) não tem a tag 'threshold'. Grave-a na etapa 9."
                            % (mv.version, alias))
    _carregados[alias] = {
        "modelo": mlflow.sklearn.load_model("models:/%s@%s" % (MODELO, alias)),
        "versao": str(mv.version),
        "threshold": float(mv.tags["threshold"]),
        "run_id": mv.run_id,
        "descricao": mv.tags.get("descricao", ""),
        "carregado_em": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    return _carregados[alias]


def obter(alias):
    item = _carregados.get(alias) or carregar(alias)
    if item is None:
        raise HTTPException(
            503, "Nenhuma versão do modelo '%s' tem o alias @%s no MLflow. "
                 "Registre o modelo na etapa 9 (notebooks/09_registro.ipynb)." % (MODELO, alias))
    return item


def _resumo(alias):
    item = _carregados.get(alias)
    if not item:
        return None
    return {k: item[k] for k in ("versao", "threshold", "run_id", "descricao", "carregado_em")}


# ------------------------------------------------------------- as rotas
@app.get("/health", summary="A API está viva? Tem modelo carregado?")
def health():
    campeao = _carregados.get("champion")
    return {"status": "ok", "modelo_carregado": campeao is not None,
            "versao": campeao["versao"] if campeao else None,
            "aviso": None if campeao else "sem modelo: registre o @champion na etapa 9 e chame POST /recarregar"}


@app.get("/modelo", summary="Que versões estão sendo servidas")
def modelo():
    return {"modelo": MODELO, "mlflow": MLFLOW, **{a: _resumo(a) for a in ALIASES}}


@app.post("/recarregar", summary="Lê o Model Registry de novo")
def recarregar():
    """Chame depois de mover um alias no MLflow (promover ou voltar uma versão)."""
    for alias in ALIASES:
        carregar(alias)
    return modelo()


@app.post("/predict", response_model=Saida, summary="Pontua pedidos")
def predict(entrada: Entrada,
            alias: str = Query("champion", pattern="^(champion|challenger)$",
                               description="qual versão usar: a campeã ou a desafiante")):
    item = obter(alias)
    quadro = pd.DataFrame([p.model_dump() for p in entrada.pedidos])
    X = arrumar(quadro.reindex(columns=COLUNAS))
    probabilidades = item["modelo"].predict_proba(X)[:, 1]
    return Saida(
        modelo=MODELO, alias=alias, versao=item["versao"], threshold=item["threshold"],
        resultados=[Nota(id_pedido=p.id_pedido, probabilidade=float(pr), revisar=bool(pr >= item["threshold"]))
                    for p, pr in zip(entrada.pedidos, probabilidades)])


# ------------------------------------------------- fila por capacidade
# O threshold da etapa 9 fixa uma NOTA; a equipe tem uma CAPACIDADE. Quando os
# pedidos mudam (etapa 11), a mesma nota manda 12%, 20%... para revisao. Aqui a
# fila e montada pela capacidade: chegam os pedidos do dia, saem os k de maior
# nota - sempre k, qualquer que seja a distribuicao das notas.
class EntradaFila(BaseModel):
    pedidos: List[Pedido] = Field(..., min_length=1, max_length=20000, description="os pedidos do dia")
    k: Optional[int] = Field(None, ge=1, description="quantos a equipe revisa hoje (tem prioridade sobre `fracao`)")
    fracao: float = Field(0.10, gt=0, le=1, description="usada quando `k` não vem: a fração dos pedidos do dia")


class ItemFila(BaseModel):
    posicao: int
    id_pedido: Optional[int]
    probabilidade: float
    acima_do_threshold: bool


class SaidaFila(BaseModel):
    modelo: str
    alias: str
    versao: str
    pedidos_no_dia: int
    k: int
    nota_de_corte: float = Field(..., description="a nota do k-ésimo pedido: o 'threshold' de hoje")
    threshold_fixo: float
    acima_do_threshold_fixo: int = Field(..., description="quantos a regra antiga (threshold fixo) mandaria revisar")
    fila: List[ItemFila]


@app.post("/fila", response_model=SaidaFila, summary="Os k pedidos do dia com maior nota")
def fila(entrada: EntradaFila,
         alias: str = Query("champion", pattern="^(champion|challenger)$")):
    item = obter(alias)
    n = len(entrada.pedidos)
    k = min(entrada.k if entrada.k is not None else max(1, round(n * entrada.fracao)), n)
    quadro = pd.DataFrame([p.model_dump() for p in entrada.pedidos])
    probabilidades = item["modelo"].predict_proba(arrumar(quadro.reindex(columns=COLUNAS)))[:, 1]
    # empate na nota: o pedido mais antigo primeiro (estavel e reproduzivel)
    ordem = sorted(range(n), key=lambda i: (-probabilidades[i], entrada.pedidos[i].dt_venda))[:k]
    return SaidaFila(
        modelo=MODELO, alias=alias, versao=item["versao"], pedidos_no_dia=n, k=k,
        nota_de_corte=float(probabilidades[ordem[-1]]), threshold_fixo=item["threshold"],
        acima_do_threshold_fixo=int((probabilidades >= item["threshold"]).sum()),
        fila=[ItemFila(posicao=j + 1, id_pedido=entrada.pedidos[i].id_pedido, probabilidade=float(probabilidades[i]),
                       acima_do_threshold=bool(probabilidades[i] >= item["threshold"]))
              for j, i in enumerate(ordem)])
