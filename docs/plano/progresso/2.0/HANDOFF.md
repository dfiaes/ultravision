# Handoff — continuar o UltraVision 2.0 em outra sessão

> **Atualizado:** 2026-12-02 · **Referência integrada:** `09c54ee` · **Worktree de registro:** `codex/uv2-handoff`
## Continuação operacional atual

- A fila foi integrada em `4ab3798` e o detalhamento/guia em `0bbd307`; `cargo xtask plan-check` informou PASS para 147 tarefas, 79 status e 8 gates. A documentação está integrada e a dependência técnica de UV2-109 está satisfeita, mas a tarefa permanece EM ANDAMENTO, sem gate assinado.
- UV2-110: preparação e [guia de julgamento temporal](execucao/GUIA-JULGAMENTO-TEMPORAL.md) entregues; BLOQUEADO até contribuição humana. Não inventar rótulos. Consultar os registros e fichas em `execucao/`.
- UV2-111: código `a9769ac`, teste temporal hermético CPU e formatação aprovados; [evidência](evidence/UV2-111.md). Permanece EM ANDAMENTO enquanto G0 estiver aberto e a revisão final estiver pendente.
- UV2-112: métricas integradas em `09c54ee`, com resumo opcional global/por classe, matriz de arquivo/minuto errado e âncora, preservando ranked legado. Testes informados e [evidência](evidence/UV2-112.md); EM ANDAMENTO por G0 e revisão final.
- UV2-113: preparação operacional concluída (inventário e roteiro em cópia); baseline ainda não executada e nenhum resultado inferido. O [protocolo de baseline](execucao/PROTOCOLO-BASELINE.md) e seu registro serão integrados pelo coordenador; o link é futuro e ainda não existe neste worktree. Permanece EM ANDAMENTO por G0 e revisão final.
- G0 permanece EM ANDAMENTO; UV2-114 está BLOQUEADO por falta de labels temporais revisados, consultas de validation e revisão/assinatura. CI Terra em `fbc9b09`: `cargo xtask ci-local` exit 0 (`All hermetic checks passed`) e `cargo xtask plan-check` exit 0 (147 tarefas, 79 status, 8 gates). O bench check conferiu um artefato existente; não houve nova medição.
- Próxima ação: usar o guia para anotar intervalos humanos, criar o split validation e encaminhar para revisão/assinatura de G0. Depois, executar a baseline isolada conforme o protocolo integrado, em cópia; G1 e etapas posteriores aguardam. Coordenador mantém gate e documentos oficiais. Uma carga GPU pesada por vez.

## Histórico de handoff anterior

> O bloco abaixo é histórico e pode conter HEAD, status e próximos passos superados; prevalece a continuação operacional acima.

```text
Você assume o desenvolvimento do UltraVision 2.0 no repositório E:\projetos\ultavision-max
(grafia exata: u-l-t-a-v-i-s-i-o-n, SEM "r"; NUNCA use E:\projetos\ultravision-max).
Branch: ultravision-opencode. HEAD: 63e838b. Data: 2026-11-24.

## LEIA PRIMEIRO
1. AGENTS.md (armadilha de caminho, idioma PT-BR, regras de evidência).
2. docs/plano/PLANO-2.0.md (fonte de verdade) e docs/plano/progresso/2.0/STATUS.md.
3. docs/plano/progresso/2.0/GATES.md e docs/plano/progresso/2.0/evidence/G0.md.
4. Evidências das tarefas já fechadas em docs/plano/progresso/2.0/evidence/.

## ESTADO ATUAL (o que já está pronto)
- G0-A está TECNICAMENTE COMPLETO: runtime único, proveniência, eval audit (0 determinístico/
  compacto), Deep real (BGE q8 CUDA), perfil Full (caption/OCR/faces/ASR), eval explain 20
  consultas, paridade numérica CPU×CUDA e paridade app×eval com pesos reais. Faltam só a
  assinatura de revisor e o `cargo xtask ci` no commit de fechamento do gate.
- Fechadas e com evidência: UV2-00, 01, 02, 03, 04, 05, 08, 09, 95, 96, 100, 101, 102, 104,
  105, 108.
- Parciais (mecanismo pronto, faltam dados/medida): UV2-97 (adjudicação/guideline/dupla
  anotação), UV2-98 (validation/lockbox, conjunto real tem 0 validation), UV2-99 (negativas
  classificadas e limiar de abstenção), UV2-103 (100k/500k, HEIC/12–48 MP, ingestão concorrente).
- Pendentes: UV2-06, 07, 106, 107 e a fila WS-8 (UV2-90..94, bloqueada por G1) e demais WS.
- Números-chave Full/Deep dev (41 consultas, conjunto congelado): Recall@10 0,4143, Success@10 1,0,
  MRR@10 0,7042, nDCG@10 0,5301, judged@10 0,5075, cand@100 0,8719; p50 8,59 s/p95 9,28 s;
  stage recall união 0,822 → fused 0,924 → rerank_input 0,796 → aggregated 0,942 → final 0,872.
- Paridade: texto CPU×CUDA cos 0,999272; BGE mesma ordem com Δsigmoid ≤ 0,024920; app×eval
  retorna top-10 idêntico com embed_text ONNX/CUDA não compacto.
- UV2-104: schema 9 via migração 0009 (registry de gerações, delta replay no publish, manifesto,
  CLI `index generation list|publish|abandon`, restore 10k). Follow-ups: tombstones, reindex com
  re-embedding, ANN.
- UV2-105: buffalo_l/ArcFace = LicenseRef-InsightFace-NonCommercial; full instalado 2.151,98 MB,
  core 603,66 MB, cuda 1.626,80 MB; meta instalada revista para ≤2,2 GB (ADR-005), 1,8 GB =
  comprimido. Redistribuição ainda bloqueada por decisão de produto.
- UV2-108: plan-check v2 valida dependências (órfã/auto/ciclo/FEITO×pendente), dono
  (Implementador), commit da evidência existente e ancestral de HEAD, artefatos únicos e ADR.
- `cargo xtask models pin` foi corrigido para ser lossless (preserva variants/calibration/
  blake3/url e ordem de chaves).
- `cargo xtask ci` completo (com real_* de GPU) passou em 4d976a3; `ci-local` e `plan-check`
  verdes. Árvore limpa, exceto o arquivo não rastreado
  docs/ultravision-como-buscador-inteligente-de-m-dias.json (não tocar).

## PRÓXIMOS PASSOS RECOMENDADOS (ordem)
1. G0-B depende de DADOS HUMANOS — não invente rótulos:
   - UV2-97: adjudicação, guideline e amostra de dupla anotação em labels.jsonl.
   - UV2-98: consultas de validation e lockbox, paráfrases agrupadas; hoje validation tem 0.
   - UV2-99: classificar as 2 negativas (absence/negation/hard) e calibrar limiar de abstenção.
2. O que é código/medição e pode avançar sem dados:
   - UV2-107: harness de ablações por estágio (lexical, visual, híbrido, sem personalização,
     agregação, Fast/Deep) reutilizando o mesmo índice congelado.
   - UV2-103: bench de escala 100k (e 500k se couber), ingestão concorrente durante a busca,
     mídia 12–48 MP/HEIC; separar Fast/Deep e registrar run manifest.
   - Follow-ups UV2-104: tombstones/journal para remoções e troca de modelo, `index reindex`
     com re-embedding, swap de ANN (ann_state).
3. Só depois: G1 (cobertura Full por elegibilidade, PT-BR/FTS, query understanding, agregação),
   depois WS-8 (UV2-90→94) e ANN de produção.

## REGRAS DE TRABALHO (obrigatórias)
- Não declare tarefa `feito` sem: comando de aceite executado, evidência em
  docs/plano/progresso/2.0/evidence/UV2-XX.md, STATUS/GATES/PLANO atualizados e commit.
- Fluxo de commit: (a) commit do código com a tarefa; (b) evidência cita o SHA do código
  (plan-check exige commit existente e ancestral de HEAD), depois commit de docs.
- Evidência precisa de Implementador não vazio; Revisor pode ficar pendente até a assinatura.
- Não misture mudança de modelo, schema e ranking no mesmo commit.
- Não use fallback determinístico em eval/bench sem `--allow-deterministic` explícito.
- `plan-check` roda como passo do `ci` e agora falha em dependência órfã, commit antigo,
  artefato duplicado/ausente e ADR citado inexistente.

## ARMADILHAS CONHECIDAS
- Caminho errado (com "r") não é o projeto.
- Ambiente ONNX Runtime é global no processo e o flavor é fixado no primeiro uso: o teste de
  paridade CPU×CUDA mora em binário próprio (provider_parity_tests); não mova de volta para
  ml_tests. O teste app×eval real também tem binário próprio (search_parity_real_tests).
- Migração 0009 é checksum-locked: NUNCA editar depois de aplicada; novas tabelas
  (space_journal/ann_state) entram em 0010 pelo mesmo dono (UV2-104).
- `eval run`/`eval explain` com `--set E:\avaliacao-uv` REINGEREM o conjunto e sobrescrevem
  `baseline-<split>.json`; o baseline-dev.json atual é Full/Deep de UV2-03. Faça backup antes.
  Ingestão Full leva ~35–40 min; use background e não faça polling.
- `eval audit` exige embed_vision no baseline; a proveniência já é tirada antes/depois das
  consultas com merge_provenance — não remova isso.
- Testes `real_*` só rodam no `cargo xtask ci`; `ci-local` os pula. GPU de referência é uma
  RTX 3060 Laptop 6 GB — não rode dois jobs GPU pesados em paralelo.
- Windows/PowerShell: alguns comandos retornam saída perdida; redirecione para arquivo e leia.
- Subagentes: use apenas em arquivos disjuntos, exigindo que NÃO commit e NÃO editem
  docs/plano/STATUS/GATES/evidence; revise o diff antes de commitar (já houve worktree revertido
  por edição concorrente).

## COMANDOS ÚTEIS
cargo xtask plan-check
cargo xtask ci-local
cargo xtask ci
cargo test -p uv-db -p uv-index
cargo test -p uv-ml --test provider_parity_tests -- --nocapture
cargo test -p uv-app --test search_parity_real_tests -- --nocapture
cargo run --release -p uv-cli -- eval run --set E:\avaliacao-uv --split dev --mode deep --require-real --profile full
uv-cli index generation list --library E:\avaliacao-uv\.eval\dev

Comece lendo AGENTS.md + STATUS.md + G0.md, escolha UMA tarefa da fila acima, execute o comando
de aceite, escreva a evidência, atualize o ledger e commite em blocos separados.
```


## Continuação UV2-109–147 (histórico)

Consultar execucao/README.md, execucao/FICHA-TEMPLATE.md e execucao/tarefas. Registro inicial em execucao/registros/UV2-109.md. A fila foi materializada sem alterar Rust, evidence ou estado de gate. No handoff, capturar git rev-parse HEAD, git status --short e git worktree list. Só coordenador edita docs oficiais/evidence. Dados humanos ausentes são bloqueio com owner, nunca rótulo inferido. Uma carga pesada por vez na RTX 3060.
