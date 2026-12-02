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
- camp1 completo (18 jobs, 205 runs; prefix caching off, ordem rotacionada). Tabelas: results/camp1_summary.txt;
  dados: results/camp1_runs.jsonl. Speedup do tempo de otimização (média geométrica pareada por seed, IC 95%):

  | grupo | seeds | rec | wave | stream1 | stream2 | mabw256 |
  |---|---|---|---|---|---|---|
  | CUAD orç. 50, 1 GPU (1 rodada) | 2 | 0,92x | 0,89x | 1,20x | 1,14x | 1,02x |
  | CUAD orç. 250, 1 GPU | 5 | 0,99x | 1,19x [1,14-1,23] | 1,06x | 1,25x | - |
  | BioDEX, 1 GPU | 5 | 1,33x [1,24-1,41] | 1,19x | 1,32x | 1,46x (rp@5 -0,045) | 1,03x |
  | CUAD orç. 250, 3 GPUs | 3 | 1,21x | 1,50x [1,32-1,65] | 1,43x | - | - |
  | BioDEX, 3 GPUs | 3 | 1,31x | 1,11x | 1,44x | - | - |

  - Contenção: com 1 GPU para os 3 modelos, o mab sequencial já é 1,7-1,8x mais lento que com 1 modelo por GPU
    (CUAD 359 s vs 195 s; BioDEX 432 s vs 255 s), e a latência por chamada cresce com a concorrência que o
    pipelining cria (BioDEX 1 GPU: mab 26 s, rec 35 s, stream1 44 s). Com 1 modelo por GPU no CUAD a latência quase
    não muda (5,1 s vs 5,4 s no wave) e o wave chega a 1,50x. BioDEX satura mesmo com 3 GPUs (prompts longos com o
    texto completo; latência 13,7 -> 18 s).
  - "Sequencial + mais paralelismo" (mabw256) não ajuda (1,02-1,03x): o sequencial nunca enche os 64 workers.
  - Qualidade: com delta 0,03 quase todos os braços ficam dentro do ruído (o mabw256, que decide igual ao mab,
    varia -0,013 [-0,039, +0,015]). Exceções: stream2 no BioDEX (-0,045 [-0,087, -0,012]) e wave no BioDEX com 1 GPU
    (-0,040 [-0,061, -0,025]); com 3 GPUs o wave fica em +0,038. Como o wave decide igual ao mab quando as saídas
    são as mesmas, a diferença vem da não determinação do vLLM e da execução do plano final: precisa de mais seeds.
  - Plano final idêntico ao do mab em 0% dos runs (inclusive mabw256): vLLM não determinístico.

## Decisão de escopo (2026-12-01)
- Métricas do artigo: tempo de otimização (speedup) e qualidade do plano final no teste (não inferioridade). O tempo de
  execução do plano final fica fora: as mudanças só tocam o otimizador, e a execução de um mesmo plano é idêntica.
  (Para registro: com o mesmo plano, o ganho total otimização+execução seria 1,1-1,25x.)
- Qualidade com os dados até agora (camp1 + camp2 parcial, delta 0,03):
  - 3 GPUs: CUAD (10 seeds) rec/wave/stream1 não inferiores (|Δ| <= 0,006); BioDEX (8 seeds) rec e stream1 não
    inferiores (+0,018/+0,024), wave +0,005 [-0,030, +0,035] no limite.
  - 1 GPU: CUAD (5 seeds) rec/stream1 não inferiores, wave no limite; BioDEX (5 seeds, camp2 completa 10) rec
    -0,019, stream1 -0,012, wave -0,040, stream2 -0,045.
- Adiado (decisão do usuário, 2026-12-01): validação de exatidão em workload real (vLLM VLLM_BATCH_INVARIANT=1 + seed por
  requisição nos propositores do MoA). Por ora, a variação do vLLM entra como ruído na análise pareada.

## Resultado final camp1 + camp2 (2026-12-01; tabelas em results/camp1_camp2_summary.txt)
Speedup do tempo de otimização (média geométrica pareada, IC 95%) e Δqualidade [IC 95%]; não inferior = limite
inferior > -0,03.

| grupo | seeds | rec | wave | stream1 |
|---|---|---|---|---|
| CUAD orç. 250, 3 GPUs | 10 | 1,20x, +0,003 [-0,007] NI | 1,39x, -0,000 [-0,012] NI | 1,46x, +0,006 [-0,006] NI |
| BioDEX, 3 GPUs | 10 | 1,35x, +0,014 [-0,005] NI | 1,22x, +0,002 [-0,025] NI | 1,45x, +0,015 [-0,011] NI |
| CUAD orç. 250, 1 GPU | 5 | 0,99x, +0,017 [-0,018] NI | 1,19x, +0,008 [-0,030] limite | 1,06x, +0,027 [-0,015] NI |
| BioDEX, 1 GPU | 10 | 1,23x, -0,016 [-0,037] | 1,17x, -0,011 [-0,042] | 1,25x, -0,006 [-0,026] NI |

- Com 1 modelo por GPU, todos os braços são não inferiores; stream1 é o mais rápido (1,45-1,46x).
- BioDEX com 1 GPU: só stream1 fecha a não inferioridade; rec e wave ficam no nível do ruído do controle mabw256
  (-0,013 [-0,039]), que decide igual ao mab: compatível com a variação do vLLM, não com perda sistemática.
- Contenção continua sendo o limite: com 1 GPU os ganhos caem (CUAD 0,99-1,19x).

## Modo combinado e controle adaptativo (2026-12-01)
- `wave-stream` / `wave-spec`: planejamento wave + encaminhamento stream/spec (aproximados). Sufixo `-adaptive` em
  qualquer modo: trabalho adiantado (rodadas mais novas que a mais antiga ativa, encaminhamentos provisórios) só
  entra se cada modelo usado estiver abaixo do seu limite de requisições simultâneas; limite por AIMD sobre a inflação
  de latência (palimpzest/utils/load_monitor.py: mediana recente da latência normalizada por tokens / mediana no
  menor nível de concorrência observado). Trabalho base nunca é segurado; wave-adaptive continua exato (teste).
- Sintético (10 seeds, orç. 150, results/sweep_adaptive_*): sem contenção wave-stream 1,46x (wave 1,37x, stream 1,09x),
  qualidade igual. Adaptativo empata com o não adaptativo em todas as condições: no modelo de contenção do sintético
  a vazão total sempre cresce com a concorrência, então segurar trabalho nunca ajuda. O caso que ele deve resolver
  (GPU real saturada, trabalho adiantado competindo com o caminho crítico; BioDEX 3 GPUs: wave 1,22x < rec 1,35x)
  só aparece com modelos reais -> camp3 (BioDEX 3 GPUs, BioDEX 1 GPU, CUAD 3 GPUs; seeds 10-14; 7 braços).
- camp3 (5 seeds, 10-14; results/camp3_summary.txt). Speedup CUAD 3 GPUs / BioDEX 3 GPUs / BioDEX 1 GPU:
  rec 1,28/1,22/1,16; stream1 1,33/1,30/1,23; wave 1,40/1,12/1,05; wave-stream 1,43/1,13/1,15;
  wave-adaptive 1,32/1,12/1,07; wave-stream-adaptive 1,09/1,10/1,14.
  - O adaptativo baixa a latência por chamada (BioDEX 1 GPU: wave 41,9 s -> 33,6 s) adiando 20-90 chamadas por run,
    mas o tempo total não melhora: menos sobreposição compensa chamadas mais rápidas. No CUAD com 3 GPUs (latência
    quase sem inflar, 7,6 -> 8,0 s) ele dispara à toa e derruba wave-stream de 1,43x para 1,09x. Latência por
    chamada é o sinal errado; o que conta é o caminho crítico da rodada. Adaptativo descartado como está.
  - Regra consistente nas duas campanhas (camp2 e camp3): plano com muitos operadores LLM em sequência (CUAD, 5 maps)
    -> wave > rec e wave-stream/stream1 no topo; plano raso (BioDEX, 2 maps) -> rec > wave e stream1 no topo.
  - Qualidade: sem perda sistemática; desvios de 5 seeds (ex. rec no CUAD -0,024) no nível do ruído do vLLM.

## Modo auto e erro de rótulo do braço "rec" (2026-12-02)

- Implementado `auto-exact` (wave se profundidade >= 3, senão rec) e `auto-fast` (wave-stream / stream1).
  Profundidade = operadores lógicos de geração (map/filter LLM); o top-k do BioDEX (índice chromadb, que
  `_is_llm_op` conta como LLM) não conta. CUAD 5 cat. = 5, CUAD 2 cat. = 2, BioDEX = 2.
- **Erro de rótulo:** `local_models.py` define `--ssp-staleness` com default **1**, e os demos o repassam sempre que
  `--pipeline-mode` é dado. Logo o braço "rec" de TODAS as campanhas reais (camp1-camp4) rodou como rec +
  staleness 1 (= "ssp", rodadas sobrepostas, aproximado), não como o rec exato. `wave`/`wave-stream` ignoram a
  staleness (só o caminho por rodadas a lê) e `stream1` a pede explicitamente: esses estão corretos. Nos traces,
  a marca `pipelined_config` mostra a staleness real. No sintético o default é 0 (rec lá é exato).
  -> nas tabelas, ler "rec" das campanhas reais como "rec1"/"ssp"; a frase "rec é exato e dá 1,2-1,35x" não vale.
- camp4 (seeds 15-19, 3 GPUs; CUAD 5 cat., CUAD 2 cat., BioDEX): nos grupos rasos, `auto-exact` roda o rec
  EXATO (staleness 0 forçada), a primeira medição dele com modelos reais. 1º job (CUAD 2 cat., s15): rec exato
  292 s ~ mab 288 s (1,0x), wave 225 s (1,28x), rec1 175 s, stream1 165 s, auto-fast (= stream1) 192 s.
  Se isso se repetir, a regra do auto-exact está errada: entre os modos exatos, wave domina e auto-exact deveria
  ser sempre wave; a vantagem do "rec" em planos rasos vinha da sobreposição de rodadas, não do encaminhamento
  por registro.
- Não mudei o default no meio da camp4 (os jobs ainda não submetidos fazem upload do código no momento da
  submissão; mudar agora misturaria os dois significados de "rec" na mesma campanha). Corrigir depois da camp4.

### camp4 completa (2026-12-02; results/camp4_summary.txt, camp4_runs.jsonl)

Speedup do tempo de otimização vs. mab, 5 seeds (15-19), 3 GPUs. Todas as escolhas do auto foram as previstas
(CUAD 5 cat.: depth 5 -> wave / wave-stream; CUAD 2 cat. e BioDEX: depth 2 -> rec exato / stream1).

| grupo (depth) | rec exato (auto-exact) | wave | rec1 ("rec") | stream1 | wave-stream | auto-fast |
|---|---|---|---|---|---|---|
| CUAD 5 cat. (5) | (= wave) 1,29x | 1,33x | 1,29x | 1,38x | 1,39x | 1,35x |
| CUAD 2 cat. (2) | 1,07x | 1,29x | 1,57x | 1,68x | 1,31x | 1,55x |
| BioDEX (2) | 0,96x | 1,24x | 1,29x | 1,52x | 1,22x | 1,31x |

- **rec exato não acelera** (1,07x / 0,96x). Entre os modos exatos, wave domina em toda profundidade
  (1,24-1,33x). A regra "raso -> rec" do auto-exact estava apoiada no rótulo errado; auto-exact = wave sempre.
- **auto-fast não supera stream1**: stream1 é o melhor ou empata (CUAD 5: 1,38 vs 1,39) nos três grupos. Em
  camp2/camp3 no CUAD 5 cat., wave-stream 1,43 vs stream1 1,33 (camp3) e stream1 1,46 (camp2): sem ordem estável.
  O corte por profundidade não se paga além do ruído; o modo rápido recomendado é stream1.
- auto-fast (raso) e stream1 têm configuração idêntica (traces conferem), mas auto-fast foi mais lento em 9/10
  pares. Causa: trajetórias do bandit divergem pelo não determinismo do vLLM (BioDEX s18: stream1 256 reqs 1.5B /
  570 14B; auto-fast 32 / 669 -> mais 14B, mais lento). auto-fast roda sempre logo depois de auto-exact na
  rotação (posição não separável com n=5). Leitura: braços idênticos diferem até ~1,3x num seed; diferenças
  entre modos abaixo de ~0,1x no speedup médio de 5 seeds não são conclusivas.
- Não inferioridade (delta 0,03) falha com n=5 para alguns braços por largura do IC (ex. wave CUAD 5:
  -0,011 [-0,039, +0,020]); nenhuma perda média maior que 0,015.
- Corrigido: `local_models.py --ssp-staleness` agora tem default 0 (rec = exato). Campanhas futuras: usar braço
  `rec1` para o antigo "rec".
