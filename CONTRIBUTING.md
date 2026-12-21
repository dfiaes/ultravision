# Contribuindo com o UltraVision

Obrigado pelo interesse! O projeto está em desenvolvimento ativo e contribuições de código, documentação, testes e relatos de problemas são bem-vindas.

## Antes de começar

- Abra uma issue descrevendo o problema ou a proposta antes de mudanças maiores.
- O alvo atual é **Windows x64** com Rust `1.100.0` (`rust-toolchain.toml`).
- Documentação e interface são em **PT-BR**.
- Não envie pesos de modelo, mídias pessoais, bancos de dados locais ou instaladores em commits/PRs.

## Fluxo

1. Faça um fork e crie uma branch a partir de `main`.
2. Faça a mudança com escopo pequeno e mensagens de commit claras (inglês, imperativo, escopo curto — ex.: `uv-search: fix date prefix parsing`).
3. Rode os gates localmente:

   ```powershell
   cargo fmt --all
   cargo clippy --locked --workspace --all-targets -- -D warnings
   cargo xtask ci-local
   cargo xtask plan-check
   ```

4. Abra o pull request descrevendo o problema, a solução e a evidência de verificação (comandos e resultados).

## Regras do projeto

- Não declare tarefa concluída sem comando de aceite e evidência (veja `docs/plano/progresso/2.0/evidence/TEMPLATE.md`).
- Não use fallback determinístico em eval/bench/produção sem `--allow-deterministic` explícito.
- Não misture mudança de modelo, schema e ranking no mesmo commit.
- Mudanças de comportamento devem vir com testes; correções de bug devem reproduzir o problema antes.

## Licenciamento das contribuições

Ao enviar uma contribuição você concorda que ela seja distribuída sob a mesma licença dupla do projeto: **MIT OR Apache-2.0**. Veja `LICENSE-MIT` e `LICENSE-APACHE`.
