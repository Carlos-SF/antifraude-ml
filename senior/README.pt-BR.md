# 🔺 Desafio Nível Sênior — Jornada de Dados: Machine Learning

🇺🇸 [English](README.md) · 🇧🇷 **Português**

**Autor(a):** Carlos Alberto da Silva Filho · **Data:** 13/12/2026
**Repositório da disciplina:** https://github.com/sudoers-ai/jornada_dados_ml

Os runs estão nos experimentos `desafio_senior` e `desafio_senior_atraso` do MLflow. Os modelos estão
no Model Registry com os nomes `antifraude` e `atraso_entrega`.

Para comparar dois modelos, uso a mesma régua do pleno: comparo rodada por rodada, e a diferença só
vale se for maior que o ruído (1 erro-padrão) **e** se o mesmo modelo ganhar em pelo menos 4 de 5
rodadas. O número depois do **±** é esse ruído.

## Resumo das decisões

| # | Decisão | O que me faria mudar de ideia |
|---|---|---|
| 1 | Deixar **4 dias de intervalo** entre treino e validação e só medir o desempenho de uma semana **4 dias depois** de ela acabar | Se a fraude passar a levar mais tempo para ser confirmada, o intervalo aumenta junto |
| 2 | Montar a fila da equipe pela rota **`POST /fila`**, que devolve os k pedidos mais suspeitos do dia | Se a equipe puder crescer em dias de ataque, ou se a revisão precisar ser feita na hora, pedido por pedido |
| 3 | **Não colocar no ar** o modelo de atraso de entrega. Ele fica guardado como `@candidato` | Se ele passar no teste final depois de ganhar informações novas (como o atraso recente de cada transportadora) |
| 4 | Retreinar o modelo seguindo uma **regra escrita** e automática. O modelo novo **nunca** entra no ar sozinho | Se houver muito mais pedidos por semana, ou se o negócio definir quanto custa cada tipo de erro |
| 5 | Só mudar a API se os **24 testes** passarem | Se quem usa a API pedir uma mudança no formato. Aí os testes mudam primeiro |

O modelo no ar (`@champion`, versão 4) continua o mesmo. Nada aqui justificou trocá-lo.

---

## 1. Maturação do rótulo: a fraude demora para ser confirmada

Uma fraude leva até **4 dias** para ser confirmada (metade em até 2 dias). Até lá, o pedido aparece
como legítimo. Na trilha, o treino usava o rótulo de hoje, como se já soubesse de tudo. Na vida
real, as fraudes dos últimos dias ainda não são conhecidas na hora de treinar.

Testei duas situações:
* **"Sabe tudo"**, o que a trilha fazia, contra **"realista"**, que só sabe da fraude já confirmada.
* Intervalos (gap) de 0, 1, 2, 4 e 7 dias entre o fim do treino e o início da validação.

| (modelo campeão) | rodada 1 | rodada 2 | rodada 3 | rodada 4 | rodada 5 | AP | diferença |
|---|---|---|---|---|---|---|---|
| trilha ("sabe tudo", sem intervalo) | 0,458 | 0,681 | 0,613 | 0,672 | 0,683 | 0,617 | — |
| realista, sem intervalo | 0,424 | 0,684 | 0,616 | 0,690 | 0,697 | 0,619 | +0,001 ± 0,009 |
| realista, intervalo de 4 dias | 0,458 | 0,655 | 0,587 | 0,680 | 0,685 | 0,604 | −0,008 ± 0,007 |
| intervalo de 7 dias | | | | | | 0,590 | −0,030 ± 0,027 |

**No treino, quase nada muda.** Em cada rodada, só umas 3 fraudes ainda não estavam confirmadas. A
diferença com o intervalo de 4 dias (−0,008) fica dentro do ruído. Ou seja, o número da trilha era
só um pouquinho otimista.

**Na hora de medir, muda muito.** Calculei o desempenho de cada semana alguns dias depois de ela
acabar:

| dias depois do fim da semana | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| fraudes já confirmadas | 77% | 84% | 91% | 98% | 100% |
| **AP medida** | **0,620** | 0,650 | 0,683 | 0,748 | 0,767 |
| AP verdadeira | 0,767 | 0,767 | 0,767 | 0,767 | 0,767 |

Medir no mesmo dia em que a semana acaba faz o modelo parecer **0,15 pior** do que é, porque as
fraudes ainda não confirmadas contam como erro. Se ninguém notar isso, o monitoramento dá alarme
falso toda semana. **Por isso, só se mede depois de 4 dias.**

## 2. Fila por capacidade: a rota `POST /fila`

**O problema:** o threshold fixo (0,178) diz "revise todo pedido com nota acima disso". Só que a
equipe consegue revisar 10% dos pedidos, e o número de pedidos acima da nota muda todo dia.

**A solução:** uma rota nova na API (`1_codigo/api/app.py`). Ela recebe os pedidos do dia e devolve
os **k mais suspeitos** (por padrão, 10%). Também informa a nota de corte do dia e quantos pedidos o
threshold fixo teria mandado.

Mandei para a API os pedidos de cada um dos 61 dias do teste mais a semana sem rótulo:

| | threshold fixo | fila por capacidade |
|---|---|---|
| pedidos revisados | 215 (12,9%) | 170 (10,2%) |
| quanto do dia vai para a fila | de 0% a 31% | sempre 10% |
| dias em que passa muito da capacidade (+20%) | **metade dos dias** | nenhum |
| fraudes pegas | 111 de 130 (85%) | 94 de 130 (72%) |
| acerto por pedido revisado | 52% | **55%** |
| na promoção simulada da etapa 11 | **77 pedidos** (41%) | 19 pedidos (10%) |

**Leitura:** o threshold fixo pega mais fraudes porque manda revisar mais pedidos do que a equipe
dá conta. Em metade dos dias, ele pede um trabalho que não cabe. A fila entrega sempre o que cabe e
acerta mais por pedido revisado.

**O limite da fila:** ela protege a **equipe**, mas não garante que os pedidos da fila sejam fraude.
Num dia estranho, como na promoção, os 10% do topo podem ser clientes honestos. Um sinal disso é a
nota de corte: na promoção, ela subiu de 0,245 para 0,510. Esse sinal entra no gatilho do item 4.

## 3. Atraso de entrega: um segundo modelo, do zero ao registry

Usei a tabela `ds_entrega`, criada no banco com o gabarito do repositório
`jornada_dados_modelagem_ds` (cópia em `1_codigo/sql/`). O objetivo é prever se a entrega vai
atrasar.

Duas coisas importantes sobre os dados:
* Só dá para saber se uma entrega atrasou **10 dias** depois da saída. Por isso, a validação usa um
  intervalo de 10 dias, a mesma ideia do item 1.
* **Quem atrasa é o caminhão, não o pedido.** Em todos os caminhões, ou todos os pedidos atrasam
  ou nenhum atrasa. Então, na prática, são 396 caminhões no treino e 159 no teste, e não milhares
  de casos independentes.

| modelo | AP | ± rodadas | AUC |
|---|---|---|---|
| chute (taxa de atraso) | 0,191 | 0,034 | 0,509 |
| regra: histórico de atraso da transportadora | 0,391 | | 0,749 |
| **logística** (escolhida) | 0,422 | 0,074 | 0,768 |
| random forest | 0,474 | 0,037 | 0,786 |
| boosting | 0,405 | 0,056 | 0,726 |

O random forest teve AP maior, mas a diferença para a logística (+0,019 ± 0,031) **não passou na
régua**. Pela regra combinada antes ("empatou, fica o mais simples"), escolhi a logística. Supus
que a operação consegue agir em 15% das entregas, e o threshold ficou em 0,471.

**O teste final foi ruim:**

| | validação | teste |
|---|---|---|
| AP | 0,422 | **0,188** (faixa provável: 0,11 a 0,31) |
| taxa de atraso | 17,5% | 12,4% |
| AP da regra da transportadora | 0,391 | 0,190 |

**Por quê? O mundo mudou:**

| atraso por transportadora | mar | abr | mai | jun | **jul** | **ago** |
|---|---|---|---|---|---|---|
| Barato Fretes | 66% | 37% | 54% | 50% | **16%** | 35% |
| Rápido Bandeirante | 0% | 17% | 0% | 0% | 0% | **25%** |
| Sudeste Log | 0% | 12% | 4% | 0% | 1% | **17%** |
| TransMinas Cargas | 0% | 7% | 12% | 0% | 6% | **18%** |

O modelo aprendeu, basicamente, que "a Barato Fretes atrasa". Em julho, ela quase parou de atrasar,
e em agosto as outras começaram a atrasar. A regra simples caiu junto (de 0,391 para 0,190).

**Decisão:** não mexi no modelo depois de ver o teste, que é a regra da etapa 9. Ele foi registrado
(`atraso_entrega` versão 4, com o threshold e já pontuando as 250 entregas novas), mas como
**`@candidato`**, e não como campeão. Para a próxima versão, a ideia é usar o atraso **recente** de
cada transportadora (últimos 30 dias) em vez de todo o histórico, para o modelo perceber quando uma
transportadora melhora ou piora.

## 4. Gatilho de retreino: quando treinar o modelo de novo

**A regra, verificada toda semana:**

0. **Só conta pedido com mais de 4 dias**, que já teve tempo de ter a fraude confirmada (item 1).
1. **Volume mínimo:** só julgo o desempenho com pelo menos **300 pedidos e 15 fraudes**. Com menos,
   a decisão é **esperar**.
2. **Piora confirmada:** **retreinar** se até o melhor cenário do desempenho (o topo da faixa
   provável da AP) ficar abaixo de 0,757, o resultado do teste final da etapa 9. Ou seja, quando o
   modelo piorou com certeza, e não por azar.
3. **Mudança nos dados (PSI):** o PSI mede o quanto os dados novos estão diferentes dos antigos.
   Acima de 0,25 é **alerta**, e alguém precisa investigar. Só alerta não manda retreinar. Alerta
   **mais** fila acima de 15% por duas semanas seguidas, sim.
4. **Rotina:** **retreinar** quando houver **1.000 pedidos novos** ou se passarem **90 dias**, mesmo
   sem piora, para o modelo aprender com os dados novos.
5. **O modelo novo nunca entra no ar sozinho.** Ele é guardado como `@candidato_auto`. Para virar o
   campeão, precisa ganhar do atual na régua e passar um tempo rodando em paralelo. Essa decisão é
   de uma pessoa.

**Automático:** o script `gatilho_retreino.py` aplica essa regra, grava cada verificação como um
run no MLflow e, com a opção `--executar`, retreina e registra o modelo novo. Para rodar toda
semana, basta agendar no cron ou no Agendador de Tarefas do Windows:
`docker compose exec -T jupyter python entregas/senior/gatilho_retreino.py --executar`

Simulação, toda segunda-feira do período de teste:

| data | pedidos / fraudes | AP (faixa provável) | PSI da nota | decisão |
|---|---|---|---|---|
| 13/07 | 164 / 11 | — | 0,11 | esperar (poucos pedidos) |
| 20/07 | 347 / 25 | 0,73 (0,58–0,86) | 0,08 | nada |
| 27/07 | 549 / 43 | 0,71 (0,61–0,81) | 0,09 | nada |
| 03/08 | 730 / 59 | 0,75 (0,66–0,83) | 0,12 | nada |
| 10/08 | 769 / 60 | 0,75 (0,66–0,83) | 0,13 | nada |
| 17/08 | 802 / 69 | 0,76 (0,69–0,83) | 0,13 | **retreinar** (rotina: 1.149 pedidos novos) |
| 24/08 | 798 / 65 | 0,79 (0,71–0,86) | 0,18 | retreinar (rotina) |
| 31/08 | 795 / 62 | 0,78 (0,70–0,85) | **0,26** | retreinar (rotina) + **alerta** de mudança |

Rodei o gatilho de verdade como se fosse 17/08. Ele retreinou e guardou o modelo novo como
**`antifraude` versão 7, `@candidato_auto`**. Os modelos da trilha não foram tocados: `@champion`
continua a versão 4, `@challenger` a 5 e `@candidato` a 6. O modelo nunca piorou de verdade, e o
retreino aconteceu só pela rotina, que é o esperado para um modelo saudável.

## 5. Testes da API (`pytest`)

Escrevi **24 testes** em `1_codigo/tests/test_api_contrato.py`, e **todos passaram** (resultado em
`2_tabelas/5_pytest_saida.txt`). Eles testam a API com o modelo de verdade, carregado do MLflow.

| o que testa | o que garante |
|---|---|
| uso normal | a nota fica entre 0 e 1, a decisão "revisar" segue o threshold e a ordem dos pedidos é mantida |
| entrada errada | a API recusa (erro 422) valor negativo, pedido sem item, texto no lugar de número, data inválida, campo obrigatório faltando, lista vazia, mais de 1.000 pedidos e alias inexistente. A mensagem de erro diz qual campo está errado |
| campos vazios | um pedido com os campos opcionais vazios ainda recebe nota, e deixar o campo de fora é o mesmo que mandá-lo vazio |
| categoria nova | forma de pagamento, estado, aparelho e dispositivo nunca vistos não quebram a API |
| fila | devolve os k pedidos de maior nota, em ordem, e recusa parâmetros inválidos |
| rollback | troca o modelo no ar só mudando o alias, confere a troca e depois volta ao original |

**Algo que os testes revelaram:** a nota não sai exatamente igual em duas chamadas seguidas. Ela muda
lá na 16ª casa decimal, porque o random forest faz as contas em paralelo. A decisão (revisar ou
não) é sempre a mesma, e o teste aceita essa diferença minúscula.

---

## Onde está cada coisa

| Pasta | Conteúdo |
|---|---|
| `1_codigo/` | os scripts de cada item, a API com a rota `/fila`, os testes e o SQL da tabela de entregas |
| `2_tabelas/` | todas as tabelas, em CSV, e o resultado dos testes |
| `3_figuras/` | gráficos da maturação, da fila e do atraso |
| `4_prints_mlflow/` | prints dos experimentos e dos modelos registrados |
| `5_resultados_mlflow/` | todos os runs e versões, em CSV (abre no Excel) |

Para rodar de novo (com o ambiente da trilha ligado), dentro de `jornada_dados_ml/`:

```bash
docker compose exec -T -w /app/entregas/senior jupyter python s1_maturacao.py
docker compose exec -T -w /app/entregas/senior jupyter python s2_fila.py
docker compose exec -T -w /app/entregas/senior jupyter python s3_atraso_entrega.py
docker compose exec -T -w /app/entregas/senior jupyter python gatilho_retreino.py --simular
docker compose exec -T jupyter python -m pytest tests/test_api_contrato.py -v
```

<sub>Ambiente: Windows 10 + Docker Desktop. O `pytest` foi adicionado em
`ferramentas/requirements.txt`. Até a imagem ser reconstruída, ele precisa ser instalado no container
com `pip install --user pytest`. As versões 1 a 3 de `antifraude`, a versão 1 de `atraso_entrega` e os
runs `gatilho_lote_pequeno`, `gatilho_aparelhos_nulos` e `gatilho_fraude_mudou` são de uma tentativa
anterior (07 e 08/12) e não fazem parte desta entrega.</sub>
