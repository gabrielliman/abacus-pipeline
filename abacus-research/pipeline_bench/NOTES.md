# Pipelined MAB (Abacus): notas do experimento

## O que foi implementado
- `src/palimpzest/query/execution/pipelined_mab_execution_strategy.py`: `sentinel_execution_strategy="pipelined"`.
  - `pipeline_mode`: `rec` (encaminha o registro quando todas as chamadas do operador sobre ele terminam, com a
    mesma entrada do sequencial), `stream` (encaminha a saída do campeão assim que ele termina), `spec` (como
    `stream`, mas re-executa o downstream se a melhor saída final for outra; o retrabalho gasta orçamento).
  - `wave` (rodadas sobrepostas exatas): encaminha como `rec`, mas o operador i planeja a rodada r+1 assim que os
    operadores 0..i terminam a rodada r. Os pares próprios de i dependem só da fronteira de i, que já é final; os
    registros pedidos pelos outros operadores (que o MAB roda com o op de maior qualidade) entram aos poucos, conforme
    cada operador termina a rodada r. A rodada r+1 só começa antes do fim da r quando um limite superior das amostras
    ao fim da r prova que o sequencial também a começaria; senão, espera a barreira. Mesmas decisões do sequencial.
  - `ssp_staleness=s`: até s+1 rodadas em voo (SSP). `ssp` é alias de `rec` com s>=1.
  - Pares (op, registro) planejados no início da rodada são reservados (nada é amostrado duas vezes); o orçamento
    conta chamadas feitas + submetidas + planejadas, então a ultrapassagem é limitada a uma rodada, como no sequencial.
  - Planos com join/aggregate caem no MAB sequencial.
- Tracing: `PZ_TRACE_PATH=<arquivo>` grava JSONL por chamada (submit/start/end, op, modelo, tokens) e por fase.
  `trace_report.py` mede cauda nas barreiras e limites de speedup (só vale para traces sequenciais).
- `synthetic.py`: map -> filter -> map com LLM simulado (latência lognormal por modelo, acurácia por modelo e
  dependência da entrada upstream). `summarize.py`: comparação pareada por seed (speedup com IC bootstrap,
  diferença de qualidade com não-inferioridade, concordância de plano).

## Garantias verificadas (tests/pytest/test_pipelined_mab.py)
- `rec` com staleness 0 reproduz exatamente as decisões do MAB sequencial (mesma sequência de fronteiras por
  operador, mesmo plano, mesmas amostras). Confirmado também em 10 seeds no sintético.
- `wave` também reproduz exatamente o sequencial (3 seeds no teste; 10 seeds x 2 orçamentos no sintético).
- Orçamento: ultrapassagem < chamadas LLM da última rodada lançada.
- Esgotamento do espaço de amostras: termina (teste com orçamento 10.000).

## Achados até agora
1. Sintético, 10 seeds, orçamento 60 (antes da correção de orçamento planejado):
   `rec` 1,02x (sem perda); `stream` 1,09x; `spec` 1,14x (não inferior, 80% mesmo plano);
   rodadas sobrepostas ~1,7-2,2x mas plano igual em só 20-50% dos seeds e queda média de 2-6 pontos de acurácia
   (não inferioridade com delta=0,03 não confirmada). Trade-off central: velocidade vs. decisões do MAB com
   informação defasada.
1b. Sintético, 10 seeds, com a correção de orçamento planejado, orçamentos 60 / 150 (speedup; delta acurácia; mesmo plano):
   - rec 1,03x / 1,03x; 0; 100%.  stream 1,06x / 1,09x; ~0 (NI); 90% / 70%.  spec 1,07x / 1,07x.
   - stream s=1: 1,75x, -0,008 (NI), 80% (orç. 60); 1,74x, -0,030, 60% (orç. 150).
   - stream s=2: 2,25x / 2,36x; -0,038 / -0,025; 50% / 40%.
   - Mais orçamento (mais rodadas) NÃO reduziu o dano da defasagem. Ruído grande (teste com 40 registros).
1c. `wave`, sintético, 10 seeds, val 40 (mesma config. da 1b; tempos do mab idênticos): 1,34x [1,18-1,52] (orç. 60) e
   1,37x [1,29-1,45] (orç. 150), sem perda alguma (100% mesmo plano, acurácia idêntica). Fica entre `rec` (1,03x) e as
   variantes com defasagem (1,75x com perda). Limite: a rodada r+1 só fica completa quando todos os operadores
   terminam a r (os registros pedidos pelos operadores de baixo), então no máximo 2 rodadas em voo.
2. Só remover a barreira entre registros quase não ajuda: após a 1a rodada cada rodada amostra poucos registros,
   e o tempo é dominado pela cadeia por registro (máximo entre os k ops em cada operador).
3. vLLM em H200 (smoke1, `0199a86a`): cada modelo isolado tem muita folga (c=1 -> 64: latência 1,4-1,6x,
   throughput ~40x). Três processos vLLM na mesma GPU: latência 2,8-4,1x pior mesmo com 1 requisição por modelo
   (time-slicing entre processos); throughput somado em c=64 cai de 278 para 80 req/s. `nvidia-smi` mostra 93% de
   "utilização" e engana. Implicação: com vários modelos numa GPU, pipelinar aumenta a contenção entre modelos;
   comparar com 1 modelo por GPU.

## Bugs do MAB original encontrados (afetam o sequencial)
- `ReorderConverts` (ver abaixo).
- Loop infinito quando o espaço de amostras se esgota antes do orçamento: um filtro LLM descarta registros que os
  operadores de baixo continuam pedindo, e cada rodada fica idêntica sem amostrar nada. Correção: parar após uma
  rodada sem amostras novas (sequencial e pipelined). Não afeta CUAD/BioDEX (sem filtro LLM, espaço >> orçamento);
  os jobs do camp1 submetidos antes da correção (cuad-s0, bx-s0, cuad-s1) rodaram sem ela.

- vLLM: `extract_usage_stats` descartava os tokens de entrada (custo = só saída; trace sem tokens de entrada). Agora
  os tokens são registrados; entram no custo só com `PZ_VLLM_INPUT_COST=1` (desligado no camp1 para manter a
  contabilidade igual entre jobs; ligar nas próximas campanhas). Jobs submetidos antes de 2026-11-29 23:45 UTC não têm
  tokens de entrada no trace.

## Desvios em relação ao artigo (declarar no paper)
- Modelos locais (vLLM, Qwen2.5-Instruct 1,5B/7B/14B na fase de 1 GPU) em vez de GPT-4o/4o-mini/Llama via API.
- Custo: modelos locais custam $0; usamos custo-proxy por tamanho (`local_models.py`: 0,05 + 0,02*B dólares por
  milhão de tokens), só relevante para políticas com custo.
- BioDEX: índice Chroma local com `all-MiniLM-L6-v2` em vez de `text-embedding-3-small`; o top-k deixa de ser
  op LLM e sai do espaço de busca do MAB (os maps continuam). Termos de reação (MedDRA) não vão para o git.
- CUAD: usamos `--mode separate-converts` (cadeia de maps; no modo padrão há um único map e nada a pipelinar),
  com `--num-categories` para controlar a profundidade.
- Bug do palimpzest corrigido (`ReorderConverts` não recalculava schemas ao trocar maps independentes; o plano final
  falhava com "Field required"). Afeta o sequencial também; teste em `tests/pytest/test_reorder_schemas.py`.

## Runs (uuid em polyaxon/runs.tsv; resultados em /mnt/scratch/nunes/abacus/results/)
- smoke1 `0199a86a`: saturação vLLM ok; sintético/CUAD falharam (upload sem `core/lib`, corrigido).
- smoke2 `eca74602`: CUAD falhou no plano final (bug ReorderConverts) no MAB e no pipelined.
- debug-cuad1 `55b2a86f`: plano final impresso + contexto do erro -> diagnóstico do bug.
- bx-smoke1 `0f7cd622`: BioDEX falhou no download do dataset (HF offline), corrigido.
- smoke1-3 rodaram com prefix caching do vLLM ligado e o mab primeiro: os braços seguintes reaproveitavam o cache de
  KV dos prompts idênticos (viés a favor dos pipelined). A campanha camp1 desliga o prefix caching e rotaciona a
  ordem dos braços por seed.
- smoke3 `d2db05dd`: CUAD (3 cat., orç. 30) e BioDEX (orç. 40), 1 seed, todos ok.
  CUAD tempo de otimização: mab 34,4 s / rec 35,4 s / stream-s2 27,3 s (1,26x); F1 0,819 / 0,842 / 0,837.
  BioDEX: mab 122 s / stream-s2 59 s (2,06x); rp@5 0,22 / 0,38 (1 seed, plano final diferente: não conclusivo).
  Trace do MAB sequencial no BioDEX: cauda = 35% da amostragem, 5,8 chamadas em voo em média (pico 12),
  limite teórico com rodadas sobrepostas = 2,0x. Download perdeu arquivos -> job agora gera bundle.tar.gz.
- camp1 (em andamento; prefix caching off, ordem rotacionada, 1 GPU com 3 modelos):
  - CUAD orç. 50 (s0, s1): a otimização é uma única rodada (5 maps x k6 x j4 = 120 chamadas > 50), então
    wave/staleness não têm o que sobrepor. stream 1,14-1,20x; rec/wave 0,89-0,92x (operadores sobrepostos deixam cada
    chamada mais lenta: GPU no limite de vazão). mabw256 = mab (o sequencial nunca passa de 24 chamadas em voo).
    Plano diferente do mab em todos os braços, inclusive mabw256: o vLLM não é determinístico.
  - BioDEX s0 (8-9 rodadas): rec 1,29x, wave 1,10x, stream0 1,34x, spec1 1,32x, stream1 1,24x, stream2 1,49x
    (rp@5 -0,125). mabw256 difere do mab em -0,036 de rp@5: ruído de um seed. Latência por chamada sobe com a
    concorrência (mab 25 s, rec 38 s, stream2 50 s).
  - Seguem: BioDEX s1-s4, CUAD orç. 250 (s0-s4), camp1g3 (1 modelo por GPU, s0-s2).
