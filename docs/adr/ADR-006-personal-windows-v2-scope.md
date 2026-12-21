# ADR-006: V2 final para uso pessoal no Windows, sem distribuição

- **Status:** aceito; distribuição do código-fonte alterada pela [ADR-008](ADR-008-open-source-code.md) (código público; pesos de modelo e instaladores seguem sem distribuição)
- **Data:** 2026-11-26
- **Decisão do proprietário:** o UltraVision 2.0 será usado apenas localmente, no Windows, sem distribuição ou comercialização.
- **Referências:** `docs/plano/PLANO-2.0.md` §11.3–11.4, WS-4/G4, WS-5/G5 e WS-7/G7.

## Contexto

O plano original exige, para o release 2.0.0, os gates G0–G7 `PASS`, incluindo assinatura de instalador,
licenças de redistribuição, auto-update, CI macOS, notarização e benchmark em M3 Max. Esses requisitos
foram escritos para um produto distribuído publicamente.

O proprietário declarou que esta versão é de uso pessoal, não será distribuída nem comercializada e
não precisa de certificados ou licenças de redistribuição para ser considerada finalizada. A primeira
entrega será apenas Windows.

## Decisão

1. **Escopo da V2 final:** Windows x64, uso local/pessoal, instalação e upgrade próprios.
2. **G4 — pacote pessoal Windows:** permanece obrigatório, mas sem assinatura digital. O aceite passa
   a ser build reproduzível, hash dos artefatos, tamanhos, instalação limpa, upgrade 1.0.10 → 2.0.0,
   rollback, migração/backup/restore e execução dos binários. `UV2-52` (assinatura) e a parte de
   redistribuição de licenças ficam fora do escopo.
3. **Pesos de modelo:** o uso local continua permitido pelos termos aplicáveis; não haverá
   redistribuição do `buffalo_l`. O manifesto deve manter a licença honesta
   `LicenseRef-InsightFace-NonCommercial`. Não é necessário obter permissão comercial, publicar
   `NOTICES` de redistribuição nem substituir o modelo para este escopo.
4. **G5 — macOS:** fica `FORA DE ESCOPO` da V2 Windows pessoal, incluindo CoreML, notarização,
   Apple Developer ID e benchmark M3 Max. O trabalho de traits pode continuar como dívida futura,
   mas não bloqueia a finalização.
5. **Auto-update público (`UV2-53`):** fica fora do escopo. Upgrade/rollback local pelo instalador
   continua obrigatório.
6. **Qualidade e desempenho:** G0, G1, G2, G3, G6 e G7 permanecem obrigatórios. Uso pessoal não
   dispensa qrels, recall, throughput, segurança dos dados ou evidência reproduzível.
7. **Revisão:** a finalização continua exigindo revisor humano nos gates; esta ADR muda o escopo,
   não elimina a regra de duas chaves.

## Consequências

- O ledger de gates deve marcar G5 como `FORA DE ESCOPO` e G4 como **pacote pessoal Windows**, sem
  `verify-signature.ps1`/Authenticode como critério.
- O build pode produzir `UltraVision-Setup.exe` não assinado, desde que tenha hash, manifesto de
  artefatos e smoke test de instalação/upgrade.
- O instalador offline pode manter os pesos locais, inclusive `buffalo_l`, porque não serão
  redistribuídos; o instalador online não deve ser apresentado como produto público.
- A meta da V2 deixa de incluir macOS. Uma versão pública futura exigirá novo ADR e os gates G4/G5
  completos.

## Verificação

- `docs/plano/PLANO-2.0.md` registra a decisão D53 e o escopo de release.
- `docs/plano/progresso/2.0/GATES.md` ajusta G4/G5/G7 ao escopo.
- `cargo xtask plan-check` deve continuar verde.
- O instalador pessoal deve gerar hashes e passar instalação/upgrade/rollback em VM ou diretório de teste.
