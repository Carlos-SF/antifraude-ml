# -*- coding: utf-8 -*-
"""
Testes de contrato da API do antifraude (desafio senior, item 5).

    docker compose exec jupyter python -m pytest tests/test_api_contrato.py -v

Rodam a API DENTRO do processo (TestClient), contra o MLflow de verdade: o
modelo testado e o @champion registrado, nao um dublê. O teste de rollback
move o alias e o devolve no fim, mesmo se falhar.
"""
import copy
import json
import os

import pytest
from fastapi.testclient import TestClient
from mlflow import MlflowClient

from api.app import app
from liga.experimento import MODELO

TOL = 1e-9          # tolerancia de ponto flutuante entre duas chamadas (ver test_predict_e_deterministico)
EXEMPLO = json.load(open(os.path.join(os.path.dirname(__file__), "..", "api", "pedido_exemplo.json")))["pedidos"]


@pytest.fixture(scope="module")
def api():
    with TestClient(app) as c:           # o "with" roda o lifespan: carrega @champion e @challenger
        c.post("/recarregar")
        yield c


def pedido(**mudancas):
    p = copy.deepcopy(EXEMPLO[0])
    p.update(mudancas)
    return p


def prever(api, *pedidos, **params):
    return api.post("/predict", json={"pedidos": list(pedidos)}, params=params)


# ------------------------------------------------------------- caminho feliz
def test_health_tem_modelo(api):
    r = api.get("/health").json()
    assert r["status"] == "ok" and r["modelo_carregado"] is True


def test_predict_devolve_probabilidade_e_decisao_coerentes(api):
    r = prever(api, *EXEMPLO)
    assert r.status_code == 200
    corpo = r.json()
    assert corpo["modelo"] == MODELO and corpo["alias"] == "champion"
    assert [x["id_pedido"] for x in corpo["resultados"]] == [1, 2]          # a ordem da entrada e mantida
    for x in corpo["resultados"]:
        assert 0.0 <= x["probabilidade"] <= 1.0
        assert x["revisar"] == (x["probabilidade"] >= corpo["threshold"])


def test_predict_e_deterministico(api):
    """A decisao e identica; a nota, ate 1e-9 (o random forest soma as arvores em paralelo e a ordem
    da soma de ponto flutuante varia entre chamadas: a 16a casa decimal muda)."""
    a, b = prever(api, *EXEMPLO).json()["resultados"], prever(api, *EXEMPLO).json()["resultados"]
    assert [x["revisar"] for x in a] == [x["revisar"] for x in b]
    assert [x["probabilidade"] for x in a] == pytest.approx([x["probabilidade"] for x in b], abs=TOL)


# ------------------------------------------------------------ entrada invalida
@pytest.mark.parametrize("mudanca", [
    {"valor_total": -10.0},                  # valor negativo
    {"qtd_itens": 0},                        # pedido sem item
    {"valor_total": "muito"},                # tipo errado
    {"dt_venda": "ontem a noite"},           # data que nao e data
    {"dt_venda": None},                      # campo obrigatorio nulo
])
def test_entrada_invalida_e_recusada_com_422(api, mudanca):
    assert prever(api, pedido(**mudanca)).status_code == 422


def test_campo_obrigatorio_ausente_e_recusado(api):
    p = pedido(); del p["valor_total"]
    r = prever(api, p)
    assert r.status_code == 422
    assert any("valor_total" in str(e["loc"]) for e in r.json()["detail"])     # o erro diz QUAL campo


@pytest.mark.parametrize("corpo", [{}, {"pedidos": []}, {"pedidos": [pedido()] * 1001}, {"pedidos": "x"}])
def test_lote_invalido_e_recusado(api, corpo):
    assert api.post("/predict", json=corpo).status_code == 422


def test_alias_desconhecido_e_recusado(api):
    assert prever(api, pedido(), alias="producao").status_code == 422


# --------------------------------------------------------------------- nulos
def test_todos_os_opcionais_nulos_ainda_pontuam(api):
    obrigatorios = {"dt_venda", "valor_total", "qtd_itens"}
    p = {k: (v if k in obrigatorios else None) for k, v in pedido().items()}
    r = prever(api, p)
    assert r.status_code == 200
    assert 0.0 <= r.json()["resultados"][0]["probabilidade"] <= 1.0


def test_campos_opcionais_omitidos_equivalem_a_nulos(api):
    obrigatorios = {"dt_venda", "valor_total", "qtd_itens"}
    omitido = {k: v for k, v in pedido().items() if k in obrigatorios}
    nulo = {k: (v if k in obrigatorios else None) for k, v in pedido().items()}
    a, b = prever(api, omitido).json(), prever(api, nulo).json()
    assert a["resultados"][0]["probabilidade"] == pytest.approx(b["resultados"][0]["probabilidade"], abs=TOL)


# ------------------------------------------------------------ categoria nova
def test_categoria_nunca_vista_nao_quebra(api):
    p = pedido(forma_pagamento="bitcoin", categoria_principal="Naves Espaciais", uf_compra="ZZ",
               dispositivo_modelo="Telefone do Futuro 3000", dispositivo_sistema="TempleOS",
               device_id="d-nunca-visto-123", geohash5="zzzzz")
    r = prever(api, p)
    assert r.status_code == 200
    assert 0.0 <= r.json()["resultados"][0]["probabilidade"] <= 1.0


def test_device_id_novo_usa_a_taxa_geral(api):
    """Dois device_id que o modelo nunca viu recebem a MESMA nota: o TE cai na taxa geral, sem acaso."""
    a = prever(api, pedido(device_id="d-novo-a")).json()["resultados"][0]["probabilidade"]
    b = prever(api, pedido(device_id="d-novo-b")).json()["resultados"][0]["probabilidade"]
    assert a == pytest.approx(b, abs=TOL)


# ------------------------------------------------------- fila por capacidade
def test_fila_devolve_os_k_de_maior_nota_em_ordem(api):
    pedidos = [pedido(id_pedido=i, valor_total=float(100 * i), is_dispositivo_novo=bool(i % 2),
                      qtd_outras_contas_no_dispositivo=i % 4) for i in range(1, 21)]
    notas = {x["id_pedido"]: x["probabilidade"] for x in prever(api, *pedidos).json()["resultados"]}
    f = api.post("/fila", json={"pedidos": pedidos, "k": 5}).json()
    assert f["k"] == 5 and len(f["fila"]) == 5 and f["pedidos_no_dia"] == 20
    assert [x["posicao"] for x in f["fila"]] == [1, 2, 3, 4, 5]
    probs = [x["probabilidade"] for x in f["fila"]]
    assert probs == sorted(probs, reverse=True)
    assert probs == pytest.approx(sorted(notas.values(), reverse=True)[:5], abs=TOL)   # mesma nota do /predict
    assert f["nota_de_corte"] == probs[-1]


def test_fila_usa_a_fracao_quando_k_nao_vem_e_limita_k_ao_dia(api):
    pedidos = [pedido(id_pedido=i) for i in range(30)]
    assert api.post("/fila", json={"pedidos": pedidos}).json()["k"] == 3                    # 10% de 30
    assert api.post("/fila", json={"pedidos": pedidos, "fracao": 0.5}).json()["k"] == 15
    assert api.post("/fila", json={"pedidos": pedidos[:4], "k": 10}).json()["k"] == 4        # k > pedidos do dia


@pytest.mark.parametrize("corpo", [{"k": 0}, {"fracao": 0}, {"fracao": 1.5}])
def test_fila_parametros_invalidos(api, corpo):
    assert api.post("/fila", json={"pedidos": [pedido()], **corpo}).status_code == 422


# ------------------------------------------------------------------ rollback
def test_promocao_e_rollback_so_pelo_alias(api):
    """Promove o @challenger para @champion e volta, sem tocar no codigo: a API segue o alias."""
    cli = MlflowClient()
    original = cli.get_model_version_by_alias(MODELO, "champion").version
    desafiante = cli.get_model_version_by_alias(MODELO, "challenger").version
    assert original != desafiante, "o teste precisa de duas versoes diferentes"
    antes = prever(api, *EXEMPLO).json()
    try:
        cli.set_registered_model_alias(MODELO, "champion", desafiante)
        api.post("/recarregar")
        promovido = prever(api, *EXEMPLO).json()
        assert promovido["versao"] == desafiante
        assert promovido["threshold"] == float(cli.get_model_version(MODELO, desafiante).tags["threshold"])
    finally:                                                                  # o rollback
        cli.set_registered_model_alias(MODELO, "champion", original)
        api.post("/recarregar")
    depois = prever(api, *EXEMPLO).json()
    assert depois["versao"] == original
    assert [x["revisar"] for x in depois["resultados"]] == [x["revisar"] for x in antes["resultados"]]
    assert ([x["probabilidade"] for x in depois["resultados"]]                # voltou ao que era
            == pytest.approx([x["probabilidade"] for x in antes["resultados"]], abs=TOL))
    assert api.get("/modelo").json()["champion"]["versao"] == original
