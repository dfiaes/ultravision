# Fase 0 — Integridade de dados e gate confiável

**Objetivo:** parar perda/corrupção de dados, parar de gravar dados falsos, deixar o gate verde e medir o estado real.

| ID | Tarefa | M | Estado | Commit | Verificação | Observações |
|---|---|---|---|---|---|---|
| F0.1 | Instância única no `main`; segunda instância foca ou encerra | H | feito | 4578c81 | guard no `main`; teste de bloqueio ok; `xtask ci` verde | Avisa e encerra; foco automático da janela existente fica para a Fase 5 |
| F0.2 | Troca de biblioteca cancela scan, gera nova geração e limpa UI | S | feito | 3d1c1da | teste de troca durante scan ok; `xtask ci` verde | Eventos usam `library_dir` (O3); UI limpa seleção/busca/modal/texturas |
| F0.3 | `remove_root` honra `remove_assets`; ejeção checa exit code | S | feito | 5565ba7 | remoção destrutiva e não destrutiva testadas; `xtask ci` verde | Miniaturas compartilhadas preservadas; ejeção só desanexa em sucesso |
| F0.4 | Cortar legenda por caractere, não byte | H | feito | 39f73cd | teste com acentos/emoji ok | Preview por `chars()`; os `[..16]` restantes são bytes de hash ASCII |
| F0.5 | Status por etapa; `is_asset_fully_indexed` verifica artefato | S | feito | fe0f89b | estágios Done/Failed/Skipped/Legacy; testes ok; `xtask ci` verde | UI mostra falhas e “IA legada”; flags deixam de ser evidência |
| F0.6 | Produção usa `StrictManifest`; proibido sintético | S | feito | 968e0b1 | testes de política e de skip; `xtask ci` verde | Modelos ausentes → etapas `Skipped`; fallback só em teste/env |
| F0.7 | Persistência atômica, fsync, backup e erro visível | S | feito | 8077bc8 | `xtask ci` verde; retry 3x; `AppEvent::Error` na UI | Backup rotativo de 3; recuperação de `.tmp`/backup; `let _ =` removido |
| F0.8 | Log rotativo, panic hook e “Abrir logs” | S | feito | 8d3fe0d | log diário criado; contexto GPU/provider; `xtask ci` verde | 14 arquivos; panic hook com backtrace; botão em Configurações |
| F0.9 | HEIC/HEIF/AVIF via FFmpeg ou AVIF; sem preview se falhar | S | feito | f542553 | 2 testes `uv-media`; `step2` ok; `xtask ci` verde | Fallback FFmpeg; `preview_unavailable` evita retry; aviso na grade/inspetor |
| F0.10 | Confirmação com escopo em ações destrutivas | H | feito | 39f73cd | modal com escopo/contagem; testes ok; `xtask ci` verde | Commit compartilhado com F0.4 por sobreposição em `ui.rs` |
| F0.11 | `cargo fmt` no workspace | H | feito | d52cace | `fmt --check` ok; `cargo check --workspace --all-targets` ok | 19 arquivos `.rs`; diff só de formatação |
| F0.12 | Corrigir 12 erros de clippy; investigar ocr/vad | S | feito | 9158496 | `clippy --workspace -D warnings` ok; 2 testes unitários novos; `check`/`fmt` ok | Escopo estendido ao workspace (~30 erros extras em uv-app/uv-cli); ocr/vad cobertos por testes |
| F0.13 | Corrigir 8 violações de `cfg` + ADR do ORT | S | feito | facfe50 | `cargo xtask ci` verde (arch/fmt/clippy/testes) | Código movido para `uv-platform::process`; ADR `docs/adr/0001` |
| F0.14 | Fixar toolchain | H | feito | c788fcc | `rustc 1.100.0`; override ativo; `fmt`/`check` ok | Toolchain exato instalado |
| F0.15 | README e gate-m0 refletem o estado real | H | feito | docs | README reescrito; aviso no `gate-m0`; `IMPLEMENTATION-STATUS.md` | — |
| F0.16 | Proveniência e quarentena do legado | S | feito | 4cf57c9 | proveniência carimbada; blob e busca visual excluem legado; `xtask ci` verde | Legado marcado no load; selo na UI; D11/D12 registradas em `f05bfae` |
| F0.17 | CI remoto mínimo ou `ci-local` + hook | H | feito | 825e41b | `cargo xtask ci-local` ok; hook validado | Sem remote/`gh`: D7 adiado para F6.11; ADR `docs/adr/0002` |
| F0.18 | Linha de base reproduzível | S | feito | 3e6e7f5 | `uv-cli bench app` real+10k; hardware e JSON/MD em `docs/benchmarks`; `xtask ci` verde | Quadro/scan medidos por proxy; F1.15/F4.1 refinam |
| F0.19 | Testes de falha de persistência | S | feito | 8077bc8 | 7 testes de persistência ok | JSON truncado, `.tmp` órfão, backup, falha de escrita/rename; concorrência serializada pelo ator |

## Aceite

- [x] `cargo xtask ci` verde.
- [x] `cargo fmt --check` limpo.
- [x] `cargo clippy -D warnings` limpo.
- [x] Duas instâncias não abrem a mesma biblioteca.
- [x] Troca de biblioteca durante scan não mistura catálogos.
- [x] `remove_root` apaga/desanexa conforme opção; ejeção com falha não desanexa.
- [x] Nenhuma etapa falha fica `Done`.
- [x] Nenhum artefato sintético é gravado em produção.
- [x] Falha de persistência aparece e backup restaura.
- [x] Todo artefato de IA tem proveniência; legado marcado.
- [x] CI remoto verde ou `ci-local` + hook.
- [x] Linha de base registrada em `metricas.md`.
- [x] Testes para F0.2, F0.3, F0.4, F0.5, F0.6, F0.16 e F0.19.
