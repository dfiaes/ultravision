# ADR-008: Abertura do código-fonte

- **Status:** aceito
- **Data:** 2026-12-21
- **Referências:** ADR-006; `README.md`; `Cargo.toml` (`license = "MIT OR Apache-2.0"`).

## Contexto

A ADR-006 definiu a versão 2.0.0 como pacote pessoal para Windows, sem distribuição ou comercialização, o que mantinha o repositório privado e os pesos de modelo fora de qualquer redistribuição. O proprietário decidiu abrir o código-fonte do projeto como software livre, mantendo pesos de modelo e instaladores fora do repositório público.

## Decisão

1. O código-fonte do UltraVision é publicado em repositório público sob licença dupla **MIT OR Apache-2.0**, conforme declarado em `Cargo.toml`.
2. Os **pesos de modelo** continuam fora do repositório: apenas `models/manifest.json` (URLs, tamanhos, hashes e licenças) é versionado. Cada modelo segue a licença do projeto de origem; em especial `buffalo_l` (InsightFace) é `LicenseRef-InsightFace-NonCommercial`.
3. **Instaladores e binários** compilados não são distribuídos pelo repositório; o build local permanece conforme `docs/RELEASE-WINDOWS-PERSONAL.md`.
4. O escopo de plataforma permanece Windows x64 nesta versão; macOS segue fora de escopo.
5. Contribuições externas são aceitas sob a mesma licença dupla (veja `CONTRIBUTING.md`).

## Consequências

- A ADR-006 permanece válida para o que trata de artefatos de release, assinatura, auto-update e pesos de modelo; a restrição de distribuição do **código-fonte** fica substituída por esta ADR.
- O repositório público não deve conter segredos, mídias pessoais, bancos locais, instaladores ou pesos de modelo.
