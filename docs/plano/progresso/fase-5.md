# Fase 5 — UX e produto

| ID | Tarefa | M | Estado | Commit | Verificação | Observações |
|---|---|---|---|---|---|---|
| F5.1 | Módulo `theme`: tokens de cor, escala de espaçamento, fonte embutida, ícones vetoriais | S | feito | f93f1d8 | tokens claro/escuro; contraste AA; ícones vetoriais; testes | Fonte padrão do egui (assets vazio); `ui/theme.rs` legado mantido |
| F5.2 | Grade: recorte “cover” na grade quadrada, cantos recortados, hover com ações, card inteiro clicável | S | feito | b9d44f6 | `cover_uv`; hover com ações; hit-test; testes | Sombra é borda sutil; cover obrigatório na grade quadrada |
| F5.3 | Teclado: setas, Shift/Ctrl, Enter/Espaço, F, 0–5, Ctrl+A, Home/End; ligar `navigate_grid` e `type_ahead_jump` | S | feito | 0c2472c | `apply_grid_key`; type-ahead 800 ms; testes determinísticos | Type-ahead usa `file_name`; F/0–5 têm prioridade |
| F5.4 | Menu de contexto e barra de ações em lote | S | feito | 2324bb7 | menu + barra ≥2; comandos em lote; confirmação; testes | Remover vira detached; sem desfazer imediato |
| F5.5 | Notificações com severidade, histórico e “Desfazer” para nota, favorito, tags e fusão | S | feito | f7a4202 | centro com 4 severidades; LIFO 50; undo por notificação; testes | Histórico só em memória; datas em UTC |
| F5.6 | Chips de evidência no card e salto ao momento do vídeo | H | feito | 625f458 | chips reais; salto ao `ts_ms`; sem evidência → sem chip; testes | Sem timestamp abre no início; chips de tag só com meta real |
| F5.7 | Facetas (tags com contagem, pessoas, anos) e autocomplete de `tag:`/`pessoa:` | S | feito | ba862ba | facetas com contagem; autocomplete por prefixo; testes | Contagem da biblioteca inteira; autocomplete só no token final |
| F5.8 | Edição de tags de IA (remover, corrigir, promover a manual) e exportação XMP | S | feito | 0d6db3f | comandos de edição; XMP atômico/idempotente; preserva sidecar externo; testes | `xmp_exported` só em memória no DB; reindex pode recriar tags de IA |
| F5.9 | “Buscar similares” a partir de uma mídia | H | feito | 869a4fc | kNN real DB/JSON; exclui origem; limite; UI; testes | Índice de similares com cache próprio; primeira consulta pode usar fallback |
| F5.10 | Visualizador: pan por arrasto, zoom no cursor, fullscreen nativo, pré-carga dos vizinhos | S | feito | 830bb21 | pan/zoom/clamp; fullscreen F/F11; LRU 4; testes | Fullscreen não testável headless; mídia atual pode decodificar síncrono |
| F5.11 | Player: saída de áudio, apresentação por PTS, volume, transcrição sincronizada | S | feito | c775395 | `cpal` + `NullAudioSink`; PTS/drift <20 ms; volume/mudo; transcrição ativa; testes | Sem dispositivo toca em silêncio; velocidade ≠1 sem áudio |
| F5.12 | Pessoas: nomear inline; duplicatas: comparar, manter melhor, ignorar grupo; pastas inteligentes: editar e remover | S | feito | 01e945a | nome inline; manter melhor/ignorar persistido; smart folders; testes | Duplicatas recalculadas só em scan/rebuild; undo JSON só na sessão |
| F5.13 | Cabeçalho responsivo com menu de overflow; agrupamento por data com cabeçalho fixo | S | feito | bfee619 | `header_layout`; datas dia/mês/ano; sticky; testes puros | Sem data de captura vai para “Sem data” |
| F5.14 | Onboarding e modo degradado: primeira execução, escolha de biblioteca, provisionamento de modelos, aviso claro quando IA está indisponível e o que fazer | S | feito | bc2beec | `app_state.json`; tela inicial; “continuar sem IA”; aviso degradado; testes | “Continuar sem IA” não anexa raiz/scan |
| F5.15 | Normalizar caminhos `\\?\`/`//?/` no catálogo, DB, UI e Explorer; permitir começar sem raiz e notificar falha ao anexar; corrigir scoring de tags personalizadas em 256d | S | feito | 58d595b | `normalize_local_path`; teste de round-trip; `xtask ci` verde | Corrige miniaturas/abrir/Explorer e onboarding |
| F5.16 | Não ressuscitar raízes removidas/ejetadas a partir de volumes antigos; podar volumes `root:` sem assets; mapear `poster` de vídeo para o preview 1024; logar falha do player interno | S | feito | df01a0a | teste de raiz fantasma; `xtask ci` verde | Exige reindexar após remover a raiz fantasma |
| F5.17 | Esconder da grade itens sem preview ainda pendentes e `missing`/`ignored`/`error`; publicar “N prontas” no instante do `AssetReady`; contagens alinhadas à grade | S | feito | 8c8725d | `list_page` filtra; evento imediato; teste; `xtask ci` verde | Contagem total ainda inclui `missing` (catálogo) |
| F5.18 | Reset explícito de biblioteca: apagar DB/JSON/cache e recriar schema vazio com `--force`; criar `vol-unrooted` para evitar FK ao salvar sem raízes | S | feito | 405fcf1 | `uv-cli db reset`; teste; `xtask ci` verde | Não apaga as mídias originais |
| F5.19 | Player e busca após scan incremental: modal guarda o `CatalogAsset` e resolve vizinhos por `find_asset`; hits de busca cruzam catálogo + página; painel mostra progresso pesado e “N completas” | M | feito | 4e97b15+e1aa7bf | teste de progresso; busca “praia” testada na biblioteca real; player revisado para usar o asset do modal; `xtask ci` verde | Catálogo completo recarrega quando o passe rápido termina |
| F5.20 | Fila pesada por etapa (faces→caption→tag→ocr→asr) e clustering automático de rostos; ArcFace alinhado pelos 5 landmarks e crop normalizado | M | feito | 4e97b15+e1aa7bf | 1.639 rostos → 414 pessoas na biblioteca real; cosseno entre identidades ~0,25; teste de ordem; `xtask ci` verde | Threshold 0,60 ainda cria clusters fragmentados; ajuste fino fica para F6 |
| F5.21 | Ícone do aplicativo embutido no `uv-app.exe`, na janela e nos atalhos do instalador | S | feito | 4e97b15 | `winres` + `ViewportBuilder::with_icon`; ícone extraído do exe; instalador usa `SetupIconFile` | Ícone é um lens/íris gerado localmente (sem dependência externa) |
| F5.22 | Player: cache de áudio decodificado (10 s por processo FFmpeg) em vez de spawn por tick de 250 ms | S | feito | 52ddbfd | teste FFmpeg e2e; áudio reproduz sem travar a UI | Cache em memória (~640 KiB por 10 s); seek para fora do cache decodifica de novo |
| F5.23 | Relevância: favorito/estrelas viram desempate (não boost de relevância); tag/OCR antes de caption para a busca ganhar evidência cedo | S | feito | 52ddbfd | teste de RRF; fila faces→tag→ocr→caption→asr | Pesos RRF ainda não calibrados no conjunto congelado (F3.1/F6.14) |
| F5.24 | Grade: culling em coordenadas de tela (fim do espaço em branco ao rolar); cartões de Pessoas com layout vertical, sugestões empilhadas e nome legível | S | feito | 52ddbfd+8f7186b | revisão visual na 1.0.8; `xtask ci` verde | Scroll de mouse sintético não é testável headless; validar na build |
| F5.25 | Retomada de indexação: não reescanear biblioteca não vazia ao abrir; recuperar jobs `running` órfãos de um fechamento/crash | S | feito | pendente | teste de órfão; revisão do fluxo de open; gate completo | Arquivos novos com app fechado entram por “Atualizar Indexação” ou watcher |

## Aceite

- [ ] Nenhuma ação destrutiva sem confirmação ou desfazer.
- [ ] Navegação completa por teclado.
- [ ] Fluxos de pessoas, duplicatas e pastas inteligentes concluíveis sem trocar de tela.
- [ ] Onboarding explica o estado dos modelos e não promete IA que não está instalada.
- [ ] Fullscreen nativo, áudio real e transcrição sincronizada funcionando.
