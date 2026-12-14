# 🤖 Relatório — Jornada de Dados: Machine Learning (Liga Sudoers)

**Repositório:** https://github.com/sudoers-ai/jornada_dados_ml
**Autor(a):** Carlos Alberto da Silva Filho
**Data:** 13/12/2026

> **Ambiente:** Windows 10 + Docker Desktop (Compose v5.1.2). Como não há `make` no PowerShell,
> rodei os comandos `docker compose` equivalentes. O `Makefile` é só um atalho para eles.

---

## 📋 O desafio

A equipe antifraude da Liga Sudoers só consegue revisar **10% dos pedidos**. O projeto cria o
modelo que escolhe **quais pedidos revisar**: ele é construído, medido, registrado, publicado numa
API e acompanhado depois. São 11 etapas guiadas, cada uma com um notebook.

**Duas palavras que aparecem o tempo todo:**
* **AP (Average Precision):** vai de 0 a 1 e mostra se as fraudes estão no topo da lista. Quanto
  maior, melhor. É a métrica principal.
* **Divisão (rodada):** o modelo treina com o passado e é testado no período seguinte, 5 vezes. O
  **±** mostra o quanto o resultado varia de uma rodada para outra.

---

## ✅ 0. Ambiente

| Checagem | Status |
|---|---|
| `make verificar` sem erros | ✅ (Docker no ar, portas 5460, 8898, 5050 e 8100 livres) |
| `make subir` terminou com `✅ Dados carregados` | ✅ |
| JupyterLab (http://localhost:8898) abre | ✅ |
| MLflow (http://localhost:5050) abre | ✅ |
| API (http://localhost:8100/docs) abre | ✅ |

```
NAME          SERVICE    STATUS
ml_api        api        Up 2 minutes (healthy)
ml_jupyter    jupyter    Up 2 minutes (healthy)
ml_mlflow     mlflow     Up 3 minutes (healthy)
ml_postgres   postgres   Up 3 minutes (healthy)

  particao  | pedidos | fraudes | pct_fraude |     de     |    ate
------------+---------+---------+------------+------------+------------
 treino     |    3333 |     235 |        7.1 | 2026-03-05 | 2026-07-02
 teste      |    1481 |     117 |        7.9 | 2026-07-03 | 2026-08-24
 sem_rotulo |     186 |         |            | 2026-08-25 | 2026-09-01
```

---

## 🗺️ As 11 etapas

Em cada etapa: li o roteiro, rodei o notebook e conferi com `make conferir e=N`. **Todas deram ✅.**

### 1 — O problema e a régua
- **Esperado:** AP **0,439** · **Obtido:** **0,439** (±0,102). Um modelo que só chuta dá 0,065.
- **Print:** `2_prints_mlflow/01_etapa1_dummy_vs_primeiro_modelo.png`
- **Por que não usar acurácia?** Só 7,1% dos pedidos são fraude. Um modelo "preguiçoso", que sempre
  diz "não é fraude", acerta **92,9%** e não encontra **nenhuma** fraude. O que importa é colocar as
  fraudes no topo da fila, e é isso que a AP mede.
- **Por que dividir no tempo?** Na vida real, o modelo sempre usa o passado para prever o futuro. Se
  os pedidos forem sorteados, o modelo "espia" o futuro e o resultado parece melhor do que é (0,470
  sorteado contra 0,463 no tempo). O sorteio também esconde o quanto o resultado varia de um período
  para outro (±0,050 contra ±0,102).

### 2 — Imputação (o que fazer com dados faltando)
- **Esperado:** AP **0,502** · **Obtido:** **0,502**. Preencher com o valor mais comum (a moda) dá
  0,495. Usar "desconhecido" ganhou nas 5 rodadas.
- **Os três tipos de dado faltando, com exemplos da tabela:**
  - **Falta por acaso (MCAR):** `peso_kg`. Falta em 6% dos pedidos, e a taxa de fraude é parecida
    com e sem o dado (8,5% e 7,0%). Parece só falha da balança.
  - **Falta explicada por outra coluna (MAR):** `valor_medio_pedido` e `dias_desde_ultimo_pedido`.
    Faltam em 15,3% dos pedidos porque o cliente **nunca comprou antes**.
  - **A falta já é uma pista (MNAR):** `dispositivo_modelo` e `dispositivo_sistema`. Quando faltam,
    a fraude sobe para **21,8%** (contra 6,4%), porque quem frauda esconde o aparelho. Por isso
    "desconhecido" funciona melhor que a moda: a moda apagaria essa pista.

### 3 — Feature engineering (criar colunas novas)
- **Esperado:** AP **0,526** · **Obtido:** **0,526** (±0,110). Sem as colunas novas, era 0,502. As
  fraudes pegas revisando 10% subiram de 59% para 63%.
- **Quanto cada coluna nova ajuda sozinha:**

| Coluna | Ganho de AP |
|---|---|
| `is_madrugada` | +0,036 |
| `madrugada_no_credito` | +0,032 |
| `hora_cos` | +0,010 |
| `hora_sen` | +0,006 |
| `is_fim_semana` | +0,001 |
| `log_valor` | +0,001 |
| `valor_por_item` | 0,000 |
| `razao_valor_vs_media` | −0,005 |

  Quase todo o ganho vem do **horário**: compras de madrugada, principalmente no cartão de crédito.
  `razao_valor_vs_media` até atrapalha, provavelmente porque fica vazia para quem nunca comprou.

### 4 — Codificação (transformar texto em número)
- **Esperado:** TE errado **0,359**, TE certo **0,522** · **Obtido:** **0,359** e **0,522**.
  Para comparar: sem `device_id`, 0,526; OHE, 0,434; TE-OOF, 0,515.
- **O que deu errado no TE errado:** o target encoding troca cada dispositivo pela taxa de fraude
  dele. Existem 624 dispositivos, com uns 5 pedidos cada. Imagine um dispositivo que aparece **uma
  vez só**, num pedido de fraude. A conta errada usa a resposta do próprio pedido, então o valor
  vira 1,0. Num pedido normal, vira 0,0. A coluna passa a ser a própria resposta. O modelo decora
  isso (AP no treino de 0,976), mas com dispositivos novos a "cola" some, e a AP cai para 0,359.
  O TE certo (temporal) usa só os pedidos **anteriores** do mesmo dispositivo, sem ver o próprio
  pedido nem o futuro.

### 5 — Normalização e padronização (escala)
- **Esperado:** padronização **0,522**, normalização **0,549** · **Obtido:**

| Modelo | sem escala | normalização | padronização |
|---|---|---|---|
| logística | 0,109 | **0,549** | 0,522 |
| KNN | 0,099 | 0,462 | 0,497 |
| boosting | 0,587 | 0,587 | 0,587 |

  Uma escala robusta deu 0,556. As árvores (boosting) não mudam porque não precisam de escala.
- **O que o PCA mostrou:** o PCA tenta resumir as 68 colunas em menos colunas. Foram precisas
  **31** para guardar 95% da informação, com AP **0,528**, quase igual a não usar PCA (0,522). A
  primeira componente separa "cliente novo × cliente antigo", e não fraude: sozinha, dá AP 0,138.
  Com 2 componentes, a AP cai para 0,139, e com 10, para 0,446. Ou seja, **guardar mais informação
  não é o mesmo que achar mais fraude**. Não vale a pena usar PCA aqui.

### 6 — Regularização (o "freio" do modelo)
- **Esperado:** L1, `C=0,3`, AP **0,573** · **Obtido:** **0,573**, com L1 e C = 0,3 (usa 32 das 68
  colunas).
- **Como ler a curva:**
  - **Freio forte (C=0,01): underfitting.** O modelo usa só 6 colunas e vai mal em tudo (0,259 no
    treino, 0,194 na validação).
  - **No meio (C=0,3): o ponto certo.** A validação chega ao máximo, 0,573.
  - **Freio fraco (C=10): overfitting.** O treino continua subindo (até 0,841), mas a validação cai
    para 0,414. O modelo decorou o treino.
  - O mesmo vale para árvores: o boosting sem freio dá 1,000 no treino e 0,531 na validação. Com
    freio (profundidade 3), dá 0,928 no treino e **0,587** na validação.

### 7 — Três tipos de modelo
- **Esperado:** random forest **0,617** · **Obtido:**

| Rodada | logística L1 | random forest | boosting |
|---|---|---|---|
| 1 | 0,355 | **0,458** | 0,388 |
| 2 | 0,632 | **0,681** | 0,609 |
| 3 | **0,653** | 0,613 | 0,594 |
| 4 | 0,666 | **0,672** | 0,661 |
| 5 | 0,670 | 0,683 | **0,699** |
| **Média (±)** | 0,573 (±0,121) | **0,617 (±0,085)** | 0,587 (±0,108) |

- **Print:** `2_prints_mlflow/03_etapa7_comparacao_3_modelos.png`
- **Campeão: random forest.** Tem a maior média, ganha em 4 de 5 rodadas e é o que menos varia.
  Mas a vantagem é menor que a variação entre as rodadas, então não é uma vitória folgada.
- **Por que guardar um reserva (desafiante)?** Guardei a **logística L1**: é mais simples, fácil de
  explicar e quase tão boa. Se o campeão der problema, já existe outro modelo pronto para entrar no
  lugar, sem precisar treinar de novo.

### 8 — Threshold (a nota de corte)
- **Esperado:** **0,178** · **Obtido:** **0,178**. Com ele, a equipe revisa 10% dos pedidos, acerta
  47,1% das vezes e pega 67,5% das fraudes.

| Critério | Nota de corte | Acerto (precisão) | Fraudes pegas (recall) | % revisado |
|---|---|---|---|---|
| padrão 0,5 | 0,500 | 86,4% | 26,3% | 2,1% |
| melhor F1 | 0,210 | 54,5% | 61,9% | 7,9% |
| **capacidade (10%)** | **0,178** | 47,1% | 67,5% | 10,0% |
| menor custo | 0,015 | 9,4% | 100% | 74,1% |

- **Por que a capacidade?** É a nota de corte que manda exatamente o que a equipe consegue revisar.
  - Com 0,5, a equipe ficaria quase parada (revisaria só 2%) e 74% das fraudes passariam.
  - O "menor custo" mandaria revisar 74% dos pedidos, o que é impossível.
- **O que essa escolha supõe:**
  1. A equipe sempre revisa 10%.
  2. As notas na vida real seguem o mesmo padrão da validação. Se o mundo mudar, a mesma nota de
     corte manda mais ou menos pedidos (na etapa 11, foram 14%).
  3. Revisar qualquer pedido dá o mesmo trabalho.

### 9 — Teste final e registro
- **Esperado:** AP no teste **0,757** · **Obtido:** **0,757** (o campeão pegou 85,5% das fraudes,
  acertou 52,9% e revisou 12,8% dos pedidos).
  - `@champion` → versão 4 (random forest, nota de corte 0,178)
  - `@challenger` → versão 5 (logística L1, nota de corte 0,166)
- **Print:** `2_prints_mlflow/04_registry_antifraude_aliases.png`

> **Observação:** no teste, a logística foi um pouco melhor (0,768 contra 0,757). Mas a escolha já
> tinha sido feita antes, na validação. Trocar o campeão depois de ver o teste seria "olhar a
> prova", e o teste deixaria de valer.

### 10 — A API
- **Esperado:** a nota da API é a mesma do modelo no MLflow · ✅
- **Resposta do `make prever`:**
```
{"modelo":"antifraude","alias":"champion","versao":"4","threshold":0.17846980397141685,
 "resultados":[{"id_pedido":1,"probabilidade":0.0245515873015873,"revisar":false},
               {"id_pedido":2,"probabilidade":0.799428337659459,"revisar":true}]}
```
- **Como trocar o modelo sem mexer no código:** a API não tem um modelo fixo. Ela pergunta ao MLflow
  "qual versão é a `@champion`?" e carrega essa versão, junto com a nota de corte dela.
  - **Trocar:** apontei o `@champion` para a versão 5 (logística) e chamei `POST /recarregar`. A API
    passou a usar a logística.
  - **Voltar (rollback):** apontei o `@champion` de volta para a versão 4 e recarreguei. Voltou o
    random forest.
  - Nenhuma linha de código mudou.
- **Também conferi que a API:** recusa pedido inválido (erro 422), aceita dispositivo ou estado nunca
  vistos sem quebrar, responde com a versão 5 quando se pede `?alias=challenger` e leva uns 53 ms
  por chamada.

### 11 — Monitoramento e retreino
- **Esperado:** run `monitoramento` e uma versão `@candidato` · ✅
- **PSI (quanto os dados novos mudaram em relação ao treino):** até 0,10 é estável, de 0,10 a 0,25
  pede atenção, e acima de 0,25 mudou.

| Coluna | PSI | Leitura |
|---|---|---|
| `qtd_pedidos_total` | 4,164 | mudou |
| `valor_medio_pedido` | 1,023 | mudou |
| `qtd_dispositivos` | 0,917 | mudou |
| `dias_desde_ultimo_pedido` | 0,726 | mudou |
| `dias_de_cadastro` | 0,232 | atenção |
| `is_dispositivo_novo` | 0,190 | atenção |
| `qtd_outras_contas_no_dispositivo` | 0,104 | atenção |
| `dispositivo_modelo` | 0,097 | estável |
| `categoria_principal` | 0,039 | estável |
| `uf_compra` | 0,034 | estável |

- **Como li a tabela:**
  - **Mudança esperada:** as colunas que mais mudaram contam o **histórico do cliente** (total de
    pedidos, valor médio, tempo de cadastro). Elas crescem sozinhas com o tempo: os clientes de
    setembro têm mais histórico que os de março. Não é sinal de fraude nova.
  - **Acaso:** com só 186 pedidos, PSIs pequenos (abaixo de 0,1), como os de categoria e estado, são
    ruído.
  - **O que importa de verdade:** 14% dos pedidos passaram da nota de corte, em vez de 10%. A equipe
    não dá conta. Numa promoção simulada (valor ×2 e mais cartão de crédito), o PSI do valor foi de
    0,011 para 0,767, e a fila foi para 41,4%.
- **Desempenho, quando as fraudes foram confirmadas:** AP **0,582** (13 fraudes em 186 pedidos). Com
  tão poucas fraudes, a faixa provável é larga (de 0,39 a 0,83). Isso é compatível com o esperado,
  mas com muita incerteza.
- **Retreino:** treinei de novo com treino + teste (AP na validação: 0,683 ±0,071) e registrei como
  **versão 6, `@candidato`** (nota de corte 0,188). Nos pedidos novos, ele pega 77% das fraudes nos
  10% de maior nota (contra 62% do campeão), mas a AP é parecida (0,570 contra 0,582). Ele fica como
  candidato até haver mais fraudes confirmadas para comparar.

---

## 🏁 Placar final

```
O seu placar

  Etapa  1  O problema e a régua             ✅ concluída
  Etapa  2  Imputação                        ✅ concluída
  Etapa  3  Feature engineering              ✅ concluída
  Etapa  4  Codificação: OHE e TE-OOF        ✅ concluída
  Etapa  5  Normalização e padronização      ✅ concluída
  Etapa  6  Regularização                    ✅ concluída
  Etapa  7  Modelagem: três famílias         ✅ concluída
  Etapa  8  Threshold                        ✅ concluída
  Etapa  9  Prova final e registro           ✅ concluída
  Etapa 10  A API                            ✅ concluída
  Etapa 11  Monitoramento e retreino         ✅ concluída

  ███████████  11 de 11 etapas concluídas
  🏁 Trilha completa. Siga para os desafios: desafios/desafios.md
```

---

## 🔹 Desafio — Nível Júnior

**1. Experimente errar (3 etapas):**
- **Etapa 4, o modelo "colou" a resposta:** com o TE errado, a AP subiu para 0,976 no treino e caiu
  de 0,522 para **0,359** na validação. Cada pedido foi codificado com a própria resposta, e com
  dispositivos novos essa "cola" não existe. Isso é **vazamento**: ótimo no treino, ruim na vida
  real.
- **Etapa 5, sem escala o modelo se perde:** a logística caiu de 0,549 para **0,109**, e o KNN de
  0,497 para **0,099**. `valor_total` vai até 69 mil, e as outras colunas vão de 0 a 1. A logística
  não terminou os cálculos em 100 passos (com 2.000, chega a 0,524), e no KNN só o valor passou a
  importar. O boosting não mudou (0,587). Escala é **obrigatória** para modelos lineares e de
  distância, e não faz diferença para árvores.
- **Etapa 6, freio demais ou de menos:** com freio forte (C=0,01), o modelo usou 6 de 68 colunas e
  teve AP **0,194** (aprendeu de menos). Com freio fraco (C=10), chegou a 0,841 no treino e caiu
  para **0,414** na validação (decorou). O melhor modelo é o que vai melhor na **validação** (C=0,3,
  AP 0,573), não no treino.

**2. Para o negócio (sem termos técnicos):**

> O modelo dá uma **nota de risco** para cada pedido. A equipe antifraude revisa os pedidos com as
> notas mais altas, até completar os 10% que consegue analisar. Nos testes com pedidos de julho e
> agosto, essa fila pegou cerca de **8 em cada 10 fraudes** (no mês mais recente, cerca de 6 em 10).
> Sem o modelo, revisando 10% ao acaso, a equipe pegaria só **1 em cada 10**.
>
> O que ele **não** faz: não confirma fraude (cerca de metade dos pedidos que manda revisar são de
> clientes honestos), não pega tudo (de 2 a 4 em cada 10 fraudes passam) e não se adapta sozinho.
> Se o comportamento dos clientes mudar, numa promoção por exemplo, a fila cresce e o modelo precisa
> ser reavaliado e treinado de novo.

> **Transparência:** as etapas foram feitas com os notebooks do repositório, que já trazem o código
> pronto, sem alterações. As análises e explicações são minhas, a partir dos resultados obtidos.

---

## 🔸 Desafio — Nível Pleno

Feito. Está na pasta [`pleno/`](../pleno/), com um README próprio.

## 🔺 Desafio — Nível Sênior

Feito. Está na pasta [`senior/`](../senior/), com um README próprio.

---

## 📎 Anexos

- ✅ Prints do MLflow (experimentos e modelos registrados): `2_prints_mlflow/`
- ✅ Saída de `make progresso`: seção "Placar final" e `1_placar_e_provas/make_progresso.txt`
- ✅ Saída de `make prever`: etapa 10 e `1_placar_e_provas/make_prever.json`
- ✅ Os 11 notebooks com as saídas: `3_notebooks_executados/` (a pasta `html/` abre no navegador)
- ✅ Todos os runs e versões do MLflow, em tabela: `4_resultados/`
