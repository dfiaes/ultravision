# ADR 0003 - Fronteira do catálogo em SQLite

- **Status:** aceito
- **Data:** 2026-11-15
- **Contexto:** tarefas `F2.3` e `F2.4` do plano (`docs/plano/PLANO.md`), decisões `D14` e `D23`

## Contexto

Até a Fase 1 o app desktop guardava o catálogo inteiro em `library.json` e não dependia de
`uv-db`/`rusqlite` (`uv-app/src/lib.rs` dizia "no direct SQL dependencies"). A F2.3 adicionou o
importador `uv-cli import-json`, que copia o JSON para `library.db` com proveniência
(`legacy_unverified` para IA sem origem). A F2.4 liga o `AppService` a esse banco: `library.db` passa
a ser a fonte de verdade durável e o JSON vira export/backup (D23, corte imediato).

Abrir SQLite dentro do crate da UI multiplicaria os pontos de acesso ao banco e reintroduziria o
acoplamento que a F1.1 removeu. Ao mesmo tempo, o catálogo em memória (`LibraryCatalog`) continua
sendo o que a grade desenha, então a leitura/gravação precisa acontecer no ator do serviço.

## Decisão

1. `uv-app` pode depender de `uv-db` (e do `rusqlite` reexportado por ele), mas **somente**
   módulos sob `crates/uv-app/src/service/**` podem importar `uv-db` ou `rusqlite`.
2. Nenhum módulo de UI (`crates/uv-app/src/ui/**`, `grid.rs`, `player.rs`, `shell_input.rs`,
   `main.rs`) importa `uv-db`, `rusqlite` ou escreve SQL. A UI fala apenas com `AppCommand` /
   `AppEvent` e com o snapshot do `AppService`.
3. O único ponto de leitura/gravação do catálogo é `crates/uv-app/src/service/db_store.rs`
   (`CatalogDbStore::load` / `save`), que usa os repositórios de `uv-db`. SQL solto só é aceitável
   quando nenhum repositório cobre a operação, e fica confinado nesse arquivo.
4. `uv-core` continua proibido de depender de `rusqlite`/`ort`/`gpui` - regra já checada pelo
   `xtask`. O `xtask` não checa esta regra nova (ela depende de grafo de imports, não de `cfg`), por
   isso ela é registrada aqui e revisada em code review.
5. O store não inventa dados: artefatos de IA só são gravados com a etapa `done` e com o `model_id`
   da proveniência; legado permanece `legacy_unverified` e fora do FTS/ranking (D14).

## Consequências

- Trocar JSON por SQLite não muda a fronteira da UI: a busca, a grade e o inspetor continuam sobre o
  `LibraryCatalog` em memória carregado do banco.
- Testes de integração do crate usam `uv_app::service::CatalogDbStore` diretamente; é a única API
  pública que toca SQLite, e existe para não duplicar SQL nos testes.
- Escritas acontecem em uma transação por `persist_catalog`. Enquanto a F2.5 não trouxer o
  `DbWriterActor`/paginção, cada gravação sincroniza o catálogo inteiro; isso é uma limitação de
  desempenho registrada, não um convite para SQL na UI.
- Se um recurso futuro precisar de SQL fora de `service/**`, a resposta é adicionar um repositório em
  `uv-db`, não furar esta fronteira.
