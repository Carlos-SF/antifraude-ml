# 🔸 Desafio Nível Pleno — Jornada de Dados: Machine Learning

🇺🇸 [English](README.md) · 🇧🇷 **Português**

**Autor(a):** Carlos Alberto da Silva Filho · **Data:** 13/12/2026
**Repositório da disciplina:** https://github.com/sudoers-ai/jornada_dados_ml

## Como medi tudo

* **Mesma régua da trilha:** o modelo sempre treina com o passado e é testado no período seguinte,
  em 5 rodadas (as "divisões").
* **Métrica principal: AP.** Vai de 0 a 1 e mostra se as fraudes estão no topo da lista. Quanto
  maior, melhor.
* **Cada tentativa foi gravada no MLflow**, nos experimentos `desafio_pleno` (89 runs) e
  `desafio_pleno_recompra` (4 runs), separados da trilha.
* **Quando uma mudança "ganhou de verdade"?** Comparo os dois modelos rodada por rodada. A
  diferença só vale se for maior que o ruído (1 erro-padrão) **e** se o mesmo modelo ganhar em
  pelo menos 4 das 5 rodadas. O número depois do **±** é esse ruído.

## Onde está cada coisa

| Pedido do desafio | Onde |
|---|---|
| 1. Enxugar | `1_tabelas/1_*.csv` e `2_figuras/1_enxugar.png` |
| 2. Buscar | `1_tabelas/2_*.csv` e `2_figuras/2_busca.png` |
| 3. Reamostrar | `1_tabelas/3_reamostrar.csv` e `2_figuras/3_calibracao.png` |
| 4. Recompra | `1_tabelas/4_*.csv` e `2_figuras/4_recompra.png` |
| Prints do MLflow | `3_prints_mlflow/` |
| Notebook com todas as saídas | `4_notebook_executado/` (o `.html` abre no navegador) |
| Código | `5_codigo/` |
| Todos os runs, em tabela | `6_resultados_mlflow/` (abre no Excel) |
| Teste final | `1_tabelas/5_prova_no_teste.csv` |

---

## 1. Enxugar: quantas colunas o modelo realmente precisa?

O modelo campeão usa 28 colunas. Procurei o menor grupo que dá o mesmo resultado.

**Primeira tentativa (não funcionou bem):** medi a importância de cada coluna sozinha e fui
adicionando da mais para a menos importante. Precisou de 19 colunas. O problema: algumas colunas
dizem a mesma coisa (`valor_total`, `log_valor` e `valor_por_item`). Quando uma sai, a outra cobre,
e cada uma parece inútil sozinha.

**Segunda tentativa (a resposta):** comecei com as 28 e, a cada passo, tirei a coluna que menos
fazia falta, medindo tudo de novo. Sobraram **7 colunas**:

`qtd_outras_contas_no_dispositivo`, `qtd_pedidos_total`, `is_dispositivo_novo`, `is_madrugada`,
`log_valor`, `forma_pagamento`, `uf_compra`

| | rodada 1 | rodada 2 | rodada 3 | rodada 4 | rodada 5 | média |
|---|---|---|---|---|---|---|
| 28 colunas | 0,458 | 0,681 | 0,613 | 0,672 | 0,683 | 0,621 |
| 7 colunas | 0,460 | 0,653 | 0,661 | 0,691 | 0,642 | 0,621 |
| diferença | +0,002 | −0,028 | +0,048 | +0,019 | −0,041 | **−0,000 ± 0,016** |

**Conclusão:** na validação, as 7 colunas empatam com as 28. Mas, no teste final, o modelo menor
ficou em **0,717** contra **0,757** do completo. Empatar na média não quer dizer ser igual: os
resultados variam bastante de uma rodada para outra. Por isso o modelo de 7 colunas fica como
**reserva** (desafiante), e o completo continua no ar.

## 2. Buscar: vale a pena ajustar os parâmetros?

Testei 30 combinações de parâmetros do random forest (`RandomizedSearchCV` com `TimeSeriesSplit`),
cada uma gravada como um run. A melhor foi `n_estimators=147, max_depth=16,
max_features="log2", min_samples_leaf=1`.

| | rodada 1 | rodada 2 | rodada 3 | rodada 4 | rodada 5 | média |
|---|---|---|---|---|---|---|
| modelo atual | 0,458 | 0,681 | 0,613 | 0,672 | 0,683 | 0,621 |
| melhor da busca | 0,443 | 0,687 | 0,623 | 0,683 | 0,707 | 0,628 |
| diferença | −0,015 | +0,006 | +0,010 | +0,011 | +0,024 | **+0,007 ± 0,006** |

**Ganhou mais que o ruído? Por muito pouco, e não vale a troca.**
* O ganho (+0,007) passa da régua por um fio.
* Ele é 12 vezes menor que a variação normal entre as rodadas (±0,085).
* Escolher a melhor entre 30 tentativas sempre dá uma vantagem que é, em parte, sorte.
* No teste final, o melhor da busca ficou **abaixo** do modelo atual (0,748 contra 0,757).

Os parâmetros da trilha ficam.

## 3. Reamostrar: compensar a falta de fraudes ajuda?

Só 7% dos pedidos são fraude. Testei duas formas de dar mais peso a elas:
* **`class_weight="balanced"`:** o modelo passa a dar mais peso a cada fraude.
* **SMOTE:** cria fraudes "artificiais" parecidas com as reais. Ele fica **dentro** do pipeline,
  para usar só os dados de treino de cada rodada.

Além da AP, medi a **calibração**, ou seja, se a nota do modelo bate com a chance real de fraude:
* **Brier:** o erro da nota. Quanto menor, melhor.
* **Nota média:** deveria ficar perto da taxa real de fraude (7%).

| modelo | tratamento | AP | Brier | nota média | fraude real |
|---|---|---|---|---|---|
| logística | nenhum | **0,573** | **0,042** | 7,2% | 7,0% |
| logística | balanced | 0,568 | 0,091 | 22,2% | 7,0% |
| logística | SMOTE | 0,552 | 0,084 | 19,3% | 7,0% |
| random forest | nenhum | **0,617** | **0,042** | 7,2% | 7,0% |
| random forest | balanced | 0,592 | 0,044 | 11,3% | 7,0% |
| random forest | SMOTE | 0,588 | 0,045 | 11,1% | 7,0% |

Comparando com "nenhum", rodada por rodada:

| | diferença na AP | ganhou em | diferença real? |
|---|---|---|---|
| logística balanced | −0,018 ± 0,012 | 1 de 5 | sim, **piorou** |
| logística SMOTE | −0,021 ± 0,014 | 1 de 5 | sim, **piorou** |
| random forest balanced | −0,029 ± 0,021 | 2 de 5 | não |
| random forest SMOTE | −0,040 ± 0,024 | 2 de 5 | não |

**Conclusão:** reamostrar **não ajudou em nenhum caso** e ainda **atrapalhou a nota**. Sem
tratamento, o modelo diz "7%" e a fraude real é 7%. Com `balanced`, a logística passa a dizer 22%
para a mesma taxa de 7%. Ou seja, a nota deixa de significar "chance de fraude". Não vale a pena
usar.

## 4. Recompra: dá para prever quem volta a comprar no mês seguinte?

Usei a tabela `ds_cliente_mes`, criada com o gabarito do repositório
[`jornada_dados_modelagem_ds`](https://github.com/sudoers-ai/jornada_dados_modelagem_ds): uma linha
por cliente por mês. O modelo treina com os meses anteriores e é testado no mês seguinte (maio,
junho e julho).

Como cerca de 79% dos clientes voltam, o que interessa ao negócio é achar **quem não volta**.

| modelo | acerto em "não volta" (AP) | AUC (0,5 = sorteio) |
|---|---|---|
| chute (a taxa de quem não volta) | 0,211 | 0,500 |
| regra simples: compras nos últimos 3 meses | 0,208 ± 0,016 | 0,492 |
| logística | 0,223 ± 0,037 | 0,502 |
| boosting | 0,224 ± 0,008 | 0,502 |
| random forest | 0,227 ± 0,012 | 0,515 |

**Conclusão:** **nenhum modelo funciona melhor que o chute.** Uma AUC de 0,50 é o mesmo que tirar
cara ou coroa. Com o que essa tabela tem (quantas compras e quanto gastou por mês), não dá para
prever a recompra. Para melhorar, seriam necessárias outras informações, como dias desde a última
compra, devoluções, entregas atrasadas e reclamações. Não registrei o modelo, porque não há nada
útil para colocar no ar.

---

## Teste final (aberto uma vez só, depois de todas as decisões)

| | AP | fraudes pegas revisando 10% |
|---|---|---|
| modelo atual (28 colunas) | **0,757** | 78,6% |
| enxuto (7 colunas) | 0,717 | 75,2% |
| melhor da busca | 0,748 | 79,5% |

## Resumo

| Item | O que aconteceu | Decisão |
|---|---|---|
| Enxugar | 7 colunas empatam na validação (−0,000 ± 0,016), mas perdem 0,040 no teste | fica como reserva |
| Buscar | ganho de +0,007 ± 0,006, pequeno demais perto da variação normal (±0,085) | não troca |
| Reamostrar | a AP cai de 0,018 a 0,040 e a nota perde o sentido | não usar |
| Recompra | igual ao chute (AUC 0,50) | faltam dados |

<sub>Ambiente: Windows 10 + Docker Desktop. O notebook foi gerado por `5_codigo/gerar_pleno.py` e
rodado dentro do container `jupyter`. O teste final está em `5_codigo/prova_teste_enxuto.py`. Os
prints do MLflow foram tirados com o Chrome.</sub>
