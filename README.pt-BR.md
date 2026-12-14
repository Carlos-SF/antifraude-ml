# Detecção de fraude em e-commerce: do modelo à produção

🇺🇸 [English](README.md) · 🇧🇷 **Português**

Projeto de Machine Learning de ponta a ponta: um modelo que escolhe **quais pedidos a equipe
antifraude deve revisar**, considerando que ela só consegue revisar **10% deles**. O trabalho cobre
o ciclo completo, da avaliação honesta ao monitoramento em produção, em três níveis (júnior, pleno e
sênior).

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-F7931E?logo=scikitlearn&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-3.18-0194E2?logo=mlflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688?logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-4169E1?logo=postgresql&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-24%20testes%20passando-0A9EDC?logo=pytest&logoColor=white)

## Resultados em destaque

| | |
|---|---|
| **8 em cada 10 fraudes** encontradas revisando só 10% dos pedidos (no acaso, seria 1 em 10) | AP de **0,757** no teste final, aberto uma única vez |
| Fila por capacidade: a equipe recebe **sempre 10%** dos pedidos. Com o threshold fixo, a fila passava da capacidade em **metade dos dias** | Descoberta: medir a AP cedo demais faz o modelo parecer **0,15 pior** do que é, porque as fraudes levam até 4 dias para serem confirmadas |
| Retreino **automático** por uma regra escrita (volume, AP com intervalo de confiança, PSI), sem promover nada sozinho | **24 testes de contrato** da API: entrada inválida, nulos, categoria nova, fila e rollback |

## O que tem em cada nível

| Nível | Foco | Principais entregas |
|---|---|---|
| [**Júnior**](junior/) | Construir e publicar o modelo | 11 etapas: validação temporal, imputação, features, encoding sem vazamento, escala, regularização, 3 tipos de modelo, threshold, MLflow Registry, API e monitoramento |
| [**Pleno**](pleno/) | Testar se as melhorias são reais | seleção de features (28 → 7), busca de hiperparâmetros, `class_weight` × SMOTE com calibração e um modelo de recompra |
| [**Sênior**](senior/) | Operar em produção | maturação do rótulo, rota `/fila` na API, um 2º modelo (atraso de entrega) até o registry, gatilho de retreino automatizado e testes `pytest` |

## Como o sistema funciona

```
PostgreSQL (Data Warehouse)
      │  ml.pedidos, analytics.ds_entrega
      ▼
Pipeline scikit-learn ── validação temporal (TimeSeriesSplit + gap) ──► MLflow Tracking (runs)
      │                                                                        │
      ▼                                                                        ▼
MLflow Model Registry  ◄──── @champion · @challenger · @candidato ──── gatilho_retreino.py
      │                                                              (PSI, volume, AP com IC)
      ▼
FastAPI   POST /predict  (nota + decisão pelo threshold da versão)
          POST /fila     (os k pedidos de maior nota do dia)
          POST /recarregar (troca ou rollback do modelo só pelo alias)
```

## Algumas decisões e o motivo

- **A métrica é AP, não acurácia.** Só 7% dos pedidos são fraude. Um modelo que nunca acusa fraude
  acerta 93% e não encontra nada.
- **Validação sempre no tempo.** O modelo treina com o passado e é testado no período seguinte. Sortear
  as linhas deixaria o resultado otimista.
- **Uma melhoria só vale se for maior que o ruído.** Comparo os modelos rodada por rodada: a diferença
  precisa passar de 1 erro-padrão **e** se repetir em pelo menos 4 de 5 rodadas. Por esse critério,
  a busca de hiperparâmetros (+0,007 ± 0,006) e o SMOTE (que piorou a AP e a calibração) foram
  **descartados**.
- **O teste final é aberto uma vez só.** Quando o modelo de atraso de entrega caiu de 0,42 para 0,19 no
  teste, porque a transportadora que mais atrasava parou de atrasar, ele **não foi ajustado depois**.
  Foi registrado como `@candidato`, e não como campeão.
- **Nenhum modelo vai para produção sozinho.** O retreino automático nasce `@candidato_auto`. Promover
  um modelo é uma decisão humana.

## Algumas figuras

| Fila por capacidade × threshold fixo | Calibração: reamostrar estraga a nota |
|---|---|
| ![fila](senior/3_figuras/2_fila.png) | ![calibração](pleno/2_figuras/3_calibracao.png) |

## Estrutura do repositório

```
├── junior/    README, relatório das 11 etapas, notebooks executados (.ipynb e .html), prints do MLflow
├── pleno/     README com as conclusões, tabelas, figuras, notebook executado e código
└── senior/    README com as decisões, código (scripts, API, testes, SQL), tabelas, figuras e prints
```

Cada pasta tem um README próprio, com os números divisão a divisão e o ± de cada conclusão.

## Como reproduzir

O código roda sobre o ambiente da disciplina,
[sudoers-ai/jornada_dados_ml](https://github.com/sudoers-ai/jornada_dados_ml). Esse ambiente sobe,
com Docker Compose, o PostgreSQL com os dados, o JupyterLab, o MLflow e a API.

1. Clone o repositório da disciplina e suba o ambiente (`make subir`).
2. Copie `senior/1_codigo/api/app.py` para `api/app.py` e `senior/1_codigo/tests/` para `tests/`.
3. Copie os scripts de `senior/1_codigo/` para `entregas/senior/` e rode os comandos listados no
   [README do sênior](senior/README.md#onde-está-cada-coisa).

## Sobre

Projeto feito na **Jornada de Dados: Machine Learning** da [Sudoers](https://github.com/sudoers-ai).
Os dados são sintéticos (uma loja fictícia, a Liga Sudoers). O código-base do ambiente e da trilha é
da disciplina. As análises, as decisões, a rota `/fila`, os testes, o gatilho de retreino e o modelo
de atraso de entrega são meus.

**Carlos Alberto da Silva Filho** · [GitHub](https://github.com/Carlos-SF)
