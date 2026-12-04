# Plano de operação: do estado atual ao artigo (pipelined MAB / Abacus)

Escrito em 2026-12-04. Métricas fixas: **tempo de otimização (speedup) e qualidade do plano final no teste
(não inferioridade, delta 0,03)**; tempo de execução do plano final fica fora. Comparações pareadas por seed com
IC bootstrap. Detalhes dos achados anteriores em `NOTES.md`.

## Tese do artigo e o que cada fase sustenta

> Sobrepor o MAB do Abacus reduz o tempo de otimização em 1,2-1,7x **com o mesmo orçamento de amostras** e sem
> perda de qualidade. Existe uma variante exata (`wave`, mesmas decisões do MAB) e uma aproximada mais rápida
> (`stream1`). O ganho cresce com a profundidade do plano e com a cauda da latência, e encolhe quando a GPU satura.

| afirmação | evidência | fase |
|---|---|---|
| speedup com qualidade não inferior | tabela principal, >= 10 seeds por grupo | 0, 5 |
| `wave` é exato com modelos reais | replay: decisões idênticas às do MAB | 1, 4 |
| quanto o `stream1`/`rec1` se afastam do MAB, separado do ruído | replay | 1, 4 |
| mesmo orçamento: mesmas amostras e custo; estouro controlado | tabela de gasto (`budget_usage.py`) | 0, 3 |
| como o ganho varia com o orçamento; quanta qualidade a mais no mesmo tempo | varredura de orçamento (iso-tempo) | 3 |
| de onde vem o ganho (profundidade, cauda, contenção) | varredura sintética + modelo de caminho crítico | 2 |
| não é só concorrência | baseline `mabw256` (sequencial com 256 workers) | 5 |

Nomes dos braços no artigo: `mab` (original), `mabw256`, `rec` (exato, staleness 0), `rec1` (rec + staleness 1;
era o "rec" das campanhas 1-4), `wave` (exato), `stream1`. Os demais (`spec`, `wave-stream`, adaptativos, `auto`)
vão para um parágrafo de "variantes que não compensam".

## Fase 0: consolidação dos dados existentes (local, ~0,5 dia, 0 h de cluster)

Pode juntar camp1g3 até camp4: entre essas revisões o código dos modos `mab`, `wave`, `stream1` e `rec` não
mudou (151690a só renomeou `pipeline_mode` para `wave`/`forwarding`; 6c2405a e 75c01fe só acrescentam trace; o
`auto` não toca os outros modos).

1. `pool.py`: junta `results/camp*_runs.jsonl`, renomeia `rec` para `rec1` e mapeia jobs para grupos de
   configuração idêntica:
   CUAD 5 cat./3 GPUs, CUAD 2 cat./3 GPUs, BioDEX/3 GPUs, BioDEX/1 GPU, CUAD 5 cat./1 GPU, CUAD orçamento 50/1 GPU.
   Conferir antes: camp1-bx (1 GPU) tem jobs em revisões anteriores a 1b13543 (parada sem amostras novas) e
   e6c96fc (tokens de prompt); se algum run desses bateu no laço infinito ou mudou de custo, excluir.
2. Rodar `summarize.py` por grupo e `budget_usage.py`: tabela principal provisória e tabela de gasto.
3. Corrigir a tabela da seção 6 do `HANDOFF.md` (rec -> rec1).

Seeds hoje (após o pooling): CUAD5/3GPU 20, BioDEX/3GPU 20, BioDEX/1GPU 15, CUAD2/3GPU 5, CUAD5/1GPU 5;
`rec` exato só 5 seeds e só nos grupos rasos; `mabw256` só com 1 GPU.

**Saída:** `results/pooled_summary.txt`, `results/budget_usage.txt`.
**Gate:** decide quais grupos a Fase 5 completa (meta: >= 10 seeds por grupo, braços `mab rec rec1 wave stream1`).

## Fase 1: gravação e replay das respostas dos LLMs (local, ~1 dia, 0 h de cluster)

Objetivo: tirar o não determinismo do vLLM da comparação de decisões (não é o estudo de determinismo adiado:
aqui o vLLM fica fora do circuito).

1. Gancho único em `generators.py:368` (`litellm.completion`, temperatura 0):
   - `PZ_LLM_RECORD=<dir>`: grava por requisição `{key, model, response, latency, in_tok, out_tok}`, com
     `key = sha256(model, messages, completion_kwargs)`, em JSONL (um arquivo por braço). Sem os prompts,
     só o hash: as respostas são curtas e o arquivo fica pequeno.
   - `PZ_LLM_REPLAY=<arquivo>`: serve a resposta gravada (e dorme a latência gravada, multiplicada por
     `PZ_REPLAY_TIME_SCALE`, default 0); chave ausente = "miss", contada no trace e respondida pelo vLLM se houver
     servidor, senão erro.
2. Testes: gravar e reproduzir o sintético; o replay do `mab` reproduz o próprio `mab` (fronteiras, plano,
   amostras) bit a bit.
3. Ligar `PZ_LLM_RECORD` em todos os braços das campanhas das Fases 3 e 5 (só escreve arquivo; não muda o tempo
   de forma mensurável; conferir com um job de fumaça).

**Gate:** testes passando e um job de fumaça no Polyaxon com a gravação ligada, antes de lançar a Fase 3.

## Fase 2: varredura sintética de profundidade x cauda (local, ~1 dia; roda em paralelo à Fase 3)

1. `synthetic.py`: `--depth N` (cadeia de N maps, cada um dependendo do anterior; mantém o filtro opcional),
   `--sigma-scale` (multiplica o sigma da lognormal); `--contention` já existe.
2. Grade principal (orçamento 150, sem contenção): profundidade {2, 3, 5, 8} x sigma {0,3; 0,6; 1,0; 1,5} x
   braços `mab rec rec1 wave stream1` x 10 seeds = 800 runs (alguns segundos cada).
3. Fatias: contenção {0; 0,5; 1,0} em profundidade 5 / sigma 1,0; orçamento {30, 60, 150, 300, 600} em
   profundidade 3 e 5.
4. Modelo de caminho crítico: o MAB sequencial paga, por rodada, a soma sobre os operadores do máximo das
   latências da rodada; `wave` paga aproximadamente o maior dos operadores mais o enchimento do pipeline;
   `stream1` remove ainda a barreira por registro. Prever o speedup a partir das latências do trace e comparar com
   o medido.

**Saída:** mapa de calor speedup(profundidade, sigma) por braço; curva speedup x contenção; previsto x medido.
**Critério:** o modelo acompanha a tendência (erro mediano < 15%); se não, a figura vai sem o modelo.

## Fase 3: varredura de orçamento em modelos reais (cluster, camp5, ~10-12 h)

- **CUAD 5 cat., 3 GPUs**: orçamentos 100, 500 e 1000 (o 250 vem do pooling, 20 seeds), braços
  `mab wave stream1 rec1`, seeds 20-24 -> 15 jobs. Campanhas `camp5c100`, `camp5c500`, `camp5c1000`.
- **BioDEX, 3 GPUs**: orçamentos 75 e 300 (150 vem do pooling), mesmos braços e seeds -> 10 jobs
  (`camp5bx75`, `camp5bx300`).
- Todos com `PZ_LLM_RECORD` (Fase 1). Timeouts: CUAD 1000 pode passar de 2 h; usar `CUAD_TIMEOUT=14400`.
- Estimativa: jobs de 4 braços levam ~30-60 min (o de orçamento 1000, mais); 25 jobs com 3 em paralelo dão
  ~10-12 h de relógio.

Análises:
1. Speedup x orçamento por braço (com IC).
2. **Iso-tempo:** com a curva tempo(orçamento) de cada braço e qualidade(orçamento) do `mab`, quanto orçamento
   cada estratégia consegue no tempo que o `mab` gasta com 250, e a qualidade correspondente (interpolando entre
   100, 250, 500 e 1000).
3. Gasto: amostras e custo vs `mab` e estouro por orçamento (`budget_usage.py`), incluindo o estouro do MAB
   original com orçamento pequeno (no CUAD com orçamento 50 ele tirou 120 amostras).

**Gate:** se o speedup a 1000 for igual ao de 500, não há necessidade de orçamentos maiores.

## Fase 4: análises de replay (local, ~0,5 dia, depois da Fase 3)

Com as gravações da Fase 3 (todos os braços do mesmo job juntos formam o cache do seed):
1. **Exatidão:** `wave` em replay toma exatamente as decisões do `mab` em replay (sequência de fronteiras por
   operador, plano final, amostras) em 100% dos jobs; esperado zero misses.
2. **Aproximação:** `stream1` e `rec1` em replay: fração de planos finais iguais ao do `mab`, diferença de
   qualidade e misses (requisições que o `mab` nunca fez).
3. **Ruído:** variância da qualidade entre braços idênticos em execução real vs zero em replay, para estimar
   quanto das diferenças observadas vem do vLLM.

**Critério:** exatidão de `wave` em 100% dos casos; se falhar, é bug e tem prioridade sobre o resto.

## Fase 5: campanha complementar (cluster, camp6, ~7-9 h)

Braços `mab mabw256 rec rec1 wave stream1`, seeds 20-24, orçamento padrão, com gravação:
- CUAD 2 cat./3 GPUs (5 -> 10 seeds; primeiro `mabw256` raso);
- CUAD 5 cat./1 GPU (5 -> 10 seeds);
- CUAD 5 cat./3 GPUs e BioDEX/3 GPUs: só para medir `mabw256` e `rec` exato em profundidade 5 (os outros braços
  servem de âncora no mesmo job).
20 jobs; 1 GPU é mais lento (~60-90 min).

Pode entrar na fila logo depois da camp5 (o driver mantém <= 3 jobs nossos).

## Fase 6 (opcional): terceiro workload

Um pipeline com filtro LLM seletivo no meio, por exemplo um dos demos do Palimpzest com filtro. MMQA não serve
(join -> cai no sequencial). Só se as Fases 0-5 fecharem com folga.

## Fase 7: escrita

Figuras e tabelas:
- **F1:** Gantt de uma rodada (`mab` x `wave` x `stream1`), com a barreira visível (o viewer já tem).
- **F2:** speedup(profundidade, sigma) sintético + modelo (Fase 2).
- **F3:** speedup x orçamento e qualidade no mesmo tempo (Fase 3).
- **T1:** tabela principal pooled, >= 10 seeds, speedup e qualidade com IC e teste de não inferioridade
  (Fases 0 e 5).
- **T2:** replay: exatidão do `wave` e desvio de `stream1`/`rec1` (Fase 4).
- **T3:** gasto do orçamento: amostras, custo, estouro (Fases 0 e 3).

Texto: algoritmo do `wave` com esboço da prova de exatidão (invariante: o operador i só planeja a rodada r+1 com a
própria fronteira final da rodada r; início antecipado só com limite superior de amostras abaixo do orçamento);
trabalhos relacionados (pipelining em execução de consultas, SSP/staleness em parameter servers, bandits em lote e
assíncronos, execução especulativa); desvios em relação ao artigo do Abacus (`NOTES.md`); ameaças à validade
(não determinismo do vLLM, rotação da ordem dos braços, prefix caching desligado, piso de ruído de ~1,3x por seed).

## Cronograma

| dia | local | cluster |
|---|---|---|
| 1 | Fase 0; Fase 1 (gancho + testes) | job de fumaça com gravação |
| 2 | Fase 2 | camp5 (orçamento), ~10-12 h |
| 3 | Fase 4 (replay); figuras F2/F3 | camp6 (complementar), ~7-9 h |
| 4 | tabelas finais; início do texto | (Fase 6, se houver folga) |

Total de cluster: ~18-21 h de relógio, sempre com <= 3 jobs nossos (contar os de todos no nó compartilhado).
