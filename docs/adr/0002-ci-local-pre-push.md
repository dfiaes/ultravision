# ADR 0002 — Gate local `ci-local` + hook de pré-push

- **Status:** aceito
- **Data:** 2026-11-14
- **Contexto:** tarefa `F0.17` do plano (`docs/plano/PLANO.md`), decisão D7

## Contexto

A Fase 0 exige um gate reproduzível fora da máquina do usuário. O repositório não tem remote Git, o `gh` não está instalado e não existe `.github/workflows`. O CI remoto (D7) está indisponível por enquanto.

## Decisão

1. Adicionar `cargo xtask ci-local` com as etapas herméticas:
   - regras de arquitetura;
   - `cargo fmt --all -- --check`;
   - `cargo clippy --workspace --all-targets -- -D warnings`;
   - `cargo test --workspace --lib --tests -- --skip real_`.
2. Commitar `.githooks/pre-push`, que executa `cargo xtask ci-local`.
3. Ativar o hook com `git config core.hooksPath .githooks` (configuração local, não commitada).
4. Manter `cargo xtask ci` como gate completo, incluindo os testes `real_*` que usam GPU/pesos.

O CI remoto passa para `F6.11` e será implementado quando houver um remote.

## Consequências

- O gate local não depende de GPU, pesos ou rede.
- Testes `real_*` continuam disponíveis manualmente e no `xtask ci`.
- Quando o remote existir, o workflow do GitHub Actions deve reutilizar as mesmas etapas do `ci-local`, adicionando os testes herméticos de integração.
- Todo clone precisa rodar `git config core.hooksPath .githooks` uma vez; isso será documentado no README em `F0.15`.
