# UV2-XX — <título da tarefa>

> Copie este arquivo para `docs/plano/progresso/2.0/evidence/UV2-XX.md` e preencha **todos** os campos.
> Evidência incompleta = tarefa `pendente`, mesmo que o código esteja pronto.

## Identificação

- **Tarefa:** UV2-XX
- **Gate relacionado:** G0 / G1 / G2 / G3 / G4 / G5 / G6 / G7
- **Commit:** `<sha>`
- **Data:** `AAAA-MM-DD`
- **Branch:** `ultravision-opencode`
- **Implementador:**
- **Revisor:**

## Ambiente

- **Hardware:** Dell G15 (Ryzen 7 5800H, 32 GB, RTX 3060 Laptop 6 GB) / MacBook Pro M3 Max 48 GB / outro
- **OS:**
- **Provider ONNX:** CUDA / DirectML / CoreML / CPU
- **Modelos:** `<model_id por papel>`
- **Versão:** `uv-app --version` / `uv-cli --version`

## Comando de aceite

```powershell
<comando exato executado>
```

## Saída

```text
<saída relevante, sem edição. Se for longa, cole o resumo e anexe o JSON completo em artifacts/.>
```

## Artefato

- **Caminho:** `docs/plano/progresso/2.0/artifacts/<arquivo>`
- **SHA-256:** `<hash>`
- **Tamanho:** `<bytes>`

## Critérios de aceite

- [ ] Critério 1 do plano
- [ ] Critério 2 do plano
- [ ] Critério 3 do plano

## Regressões verificadas

- [ ] `eval compare` sem queda > 2% no split de teste
- [ ] `bench search` dentro do orçamento
- [ ] `bench ingest` dentro do orçamento
- [ ] Nenhum artefato determinístico no caminho real
- [ ] Nenhum teste ignorado sem justificativa

## Desvios

Se a implementação diferiu do plano:

- **ADR:** `docs/adr/ADR-00X-*.md`
- **Motivo:**
- **Impacto:**
- **Plano atualizado em:** `docs/plano/PLANO-2.0.md` §X

## Observações

<notas, riscos residuais, follow-ups>
