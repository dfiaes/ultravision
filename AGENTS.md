# UltraVision — Memória do projeto

> Arquivo lido por agentes antes de trabalhar no repositório. Mantenha-o curto e correto.

## Caminho canônico (LEIA PRIMEIRO)

- **Raiz do projeto:** `E:\projetos\ultavision-max`
- **Grafia exata:** `u-l-t-a-v-i-s-i-o-n` — **sem “r” depois de “ultra”**.
- **Workspace root do OpenCode:** `E:\projetos\ultavision-max`
- **Branch de trabalho:** `ultravision-opencode`

### Armadilha de caminho

Existe uma pasta parecida que **NÃO é o projeto**:

```
E:\projetos\ultravision-max   ← ERRADO (tem um “r” em “ultravision”)
E:\projetos\ultavision-max    ← CORRETO (sem “r”)
```

A pasta errada contém apenas `crates\uv-cli` (sem `.git`, sem `docs`, sem `Cargo.toml` na raiz). Ferramentas de leitura/escrita que apontam para ela falham com “arquivo não encontrado” ou criam arquivos no lugar errado.

**Regras:**

1. Sempre use o caminho absoluto `E:\projetos\ultavision-max\...` em `read`, `write`, `edit`, `glob`, `grep` e `shell`.
2. Se uma ferramenta falhar com “file not found” em um arquivo que você sabe que existe, **verifique a grafia do caminho antes de concluir que o arquivo não existe**.
3. Nunca crie, edite ou remova nada em `E:\projetos\ultravision-max` (com “r”).
4. Ao usar `shell`, prefira `workdir: E:\projetos\ultavision-max` em vez de `cd` encadeado.
5. A pasta `E:\projetos\ultravision` (sem `-max`) também não é este projeto.

## Comandos de verificação

```powershell
cargo xtask ci           # gate completo (arquitetura + fmt + clippy + testes)
cargo xtask ci-local     # gate hermético, sem testes real_* de GPU/pesos
cargo test --workspace --lib --tests
cargo run -p uv-cli -- --help
```

## Documentos de referência

- `docs/plano/PLANO-2.0.md` — plano da versão 2.0.0 (fonte de verdade atual).
- `docs/plano/progresso/2.0/GATES.md` — ledger de gates G0–G7.
- `docs/plano/progresso/2.0/evidence/TEMPLATE.md` — template de evidência obrigatório.
- `docs/IMPLEMENTATION-STATUS.md` — estado da implementação 1.x.
- `docs/plano/PLANO.md` — plano antigo (histórico; itens pendentes absorvidos na §9 do plano 2.0).

## Convenções rápidas

- Idioma do produto e da documentação: **PT-BR**.
- Não declare tarefa `feito` sem comando de aceite, evidência em `docs/plano/progresso/2.0/evidence/` e gate assinado.
- Não use fallback determinístico em eval/bench/produção sem `--allow-deterministic` explícito.
- Não misture mudança de modelo, schema e ranking no mesmo commit.
- `models/`, `dist/` e `target/` não entram na auditoria de disco.
