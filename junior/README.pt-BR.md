# 🔹 Desafio Nível Júnior — Jornada de Dados: Machine Learning

🇺🇸 [English](README.md) · 🇧🇷 **Português**

**Autor(a):** Carlos Alberto da Silva Filho · **Data:** 13/12/2026
**Repositório da disciplina:** https://github.com/sudoers-ai/jornada_dados_ml

**O problema:** a equipe antifraude da Liga Sudoers só consegue revisar **10% dos pedidos**. O
modelo escolhe quais.

**Métrica principal: AP.** Vai de 0 a 1 e mostra se as fraudes estão no topo da lista. Quanto
maior, melhor.

## Onde está cada coisa

| O que o desafio pede | Onde |
|---|---|
| 1. Concluir as 11 etapas (`make progresso` com 11 de 11) | `1_placar_e_provas/make_progresso.txt` |
| Conferência de cada etapa, item por item | `1_placar_e_provas/make_conferir_todas.txt` |
| Saídas de `make status` e `make prever` | `1_placar_e_provas/` |
| Prints do MLflow | `2_prints_mlflow/` |
| 2. "Experimente errar" em 3 etapas | abaixo e no relatório |
| 3. Texto para o negócio | abaixo e no relatório |
| Relatório completo das 11 etapas | `relatorio_jornada_dados_ml.md` |
| Os 11 notebooks com as saídas | `3_notebooks_executados/` (a pasta `html/` abre no navegador) |
| Todos os runs e versões do MLflow, em tabela | `4_resultados/*.csv` (abre no Excel) |

---

## 🏁 1. Placar: 11 de 11

```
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
```

### Resultado de cada etapa (todos iguais ao esperado)

| # | Etapa | Esperado | Obtido |
|---|---|---|---|
| 1 | O problema e a régua | AP 0,439 | **0,439** (um chute dá 0,065) |
| 2 | Imputação | AP 0,502 | **0,502** (usando a moda: 0,495) |
| 3 | Feature engineering | AP 0,526 | **0,526** |
| 4 | Codificação | TE errado 0,359 / TE certo 0,522 | **0,359 / 0,522** (OHE: 0,434) |
| 5 | Escala | padronização 0,522 / normalização 0,549 | **0,522 / 0,549** (PCA: 0,528) |
| 6 | Regularização | L1, C=0,3 → 0,573 | **L1, C=0,3 → 0,573** |
| 7 | Três modelos | random forest 0,617 | **0,617** (boosting: 0,587 · logística: 0,573) |
| 8 | Threshold | 0,178 | **0,178** (revisa 10% e pega 67,5% das fraudes) |
| 9 | Teste final | AP no teste 0,757 | **0,757**: `@champion` = versão 4, `@challenger` = versão 5 |
| 10 | API | a nota da API é a mesma do MLflow | ✅ troca e volta do modelo feitas só pelo alias |
| 11 | Monitoramento | run `monitoramento` + `@candidato` | ✅ AP nos pedidos novos: 0,582 · `@candidato` = versão 6 |

### Prints do MLflow (`2_prints_mlflow/`)

| Print | O que mostra |
|---|---|
| `01_etapa1_dummy_vs_primeiro_modelo.png` | os 2 runs da etapa 1 lado a lado (AP 0,065 × 0,439) |
| `02_experimento_antifraude_runs.png` | o experimento `antifraude` com os runs da trilha |
| `03_etapa7_comparacao_3_modelos.png` | logística × random forest × boosting |
| `04_registry_antifraude_aliases.png` | os modelos registrados: `@champion` (v4), `@challenger` (v5) e `@candidato` (v6) |

---

## 🧪 2. Experimente errar (3 etapas)

**Etapa 4: o modelo "colou" a resposta.** O target encoding troca cada dispositivo pela taxa de
fraude dele. Fiz a conta do jeito errado, usando o próprio pedido. No treino, a AP subiu para
**0,976**. Na validação, caiu de 0,522 para **0,359**. Por quê? A maioria dos dispositivos aparece
pouquíssimas vezes (624 dispositivos, uns 5 pedidos cada). Então a coluna virou a própria resposta:
1,0 para fraude e 0,0 para pedido normal. O modelo confiou nela, mas com dispositivos novos essa
"cola" não existe. Isso é **vazamento**: ótimo no treino, ruim na vida real.

**Etapa 5: sem escala, o modelo se perde.** Tirei a escala dos números. A AP da logística caiu de
0,549 para **0,109**, e a do KNN de 0,497 para **0,099**. Por quê? `valor_total` vai até 69 mil,
enquanto outras colunas vão só de 0 a 1. A logística não conseguiu terminar os cálculos em 100
passos (com 2.000 passos, chega a 0,524). No KNN, a distância entre pedidos passou a depender só do
valor. Já o boosting não mudou (0,587), porque árvores só comparam "maior ou menor que". Resumo:
escala é **obrigatória** para modelos lineares e de distância, e não faz diferença para árvores.

**Etapa 6: freio demais ou freio de menos.** A regularização é um "freio" no modelo.
* **Freio demais** (C=0,01): o modelo usou só 6 de 68 colunas e ficou ruim em tudo, com AP **0,194**
  no treino e na validação (**underfitting**: aprendeu de menos).
* **Freio de menos** (C=10): usou 62 colunas e chegou a 0,841 no treino, mas caiu para **0,414** na
  validação (**overfitting**: decorou o treino).
* No boosting sem nenhum freio, a AP foi 1,000 no treino e só 0,531 na validação.

O melhor modelo não é o que vai melhor no treino. É o que vai melhor na **validação** (C=0,3, AP
0,573).

---

## 💼 3. Para o negócio (sem termos técnicos)

> O modelo dá uma **nota de risco** para cada pedido. A equipe antifraude revisa os pedidos com as
> notas mais altas, até completar os 10% que consegue analisar. Nos testes com pedidos de julho e
> agosto, essa fila pegou cerca de **8 em cada 10 fraudes** (no mês mais recente, cerca de 6 em 10).
> Sem o modelo, revisando 10% dos pedidos ao acaso, a equipe pegaria só **1 em cada 10**.
>
> O que ele **não** faz:
> * **Não confirma fraude.** Cerca de metade dos pedidos que ele manda revisar são de clientes
>   honestos.
> * **Não pega tudo.** De 2 a 4 em cada 10 fraudes passam sem revisão.
> * **Não se adapta sozinho.** Se o comportamento dos clientes mudar (numa promoção, por exemplo), a
>   fila cresce e o modelo precisa ser reavaliado e treinado de novo.

---

<sub>Ambiente: Windows 10 + Docker Desktop. Como não há `make` no Windows, os comandos do `Makefile`
foram rodados pelos comandos `docker compose` equivalentes. As etapas foram feitas com os notebooks do
repositório, sem alterar o código. As análises e explicações são minhas, a partir dos resultados
obtidos. As versões 1 a 3 do registry são de uma execução anterior (07/12). As que valem são a 4, a 5
e a 6.</sub>
