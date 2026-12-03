# Handoff — continuidade V2 para GPT-6.1 Terra

## Prompt para copiar

> Assuma a continuidade do UltraVision V2 em `E:\projetos\ultavision-max`, branch `ultravision-opencode`. Leia este handoff, `AGENTS.md`, `docs/plano/PLANO-2.0.md`, `docs/plano/progresso/2.0/GATES.md`, `execucao/IMPEDIMENTOS.md`, ADR-006/007 e o registro do candidato Windows. Verifique HEAD, worktree e processos antes de agir. Continue pelas prioridades abaixo, registre comandos/resultados e mantenha os gates honestos. Não instale sobre o aplicativo nem altere a biblioteca ativa sem autorização; use cópias isoladas. Um único workload GPU por vez. Não copie corpus ou pesos privados ao Git.

## Estado em 2026-12-03

- Raiz canônica `E:\projetos\ultavision-max` (sem o `r` extra); branch `ultravision-opencode`. HEAD observado `90a5f17` (proveniência); `690a71a` fixa BLAKE3, `dbce004` registra pacote, `dbf2d5f` integra PT-BR, `4343ef3` isola saída e `ba6ff89` documenta ADR-007. Confira novamente `git status --short`, `git rev-parse HEAD` e `git worktree list`. Havia `execucao/scripts/__pycache__/` não rastreado; não remova trabalho alheio.
- Uso local pessoal Windows x64/CUDA, RTX 3060 Laptop 6 GiB; sem distribuição/assinatura, macOS futuro fora de escopo (ADR-006). ADR-007 escolhe Parakeet PT-BR INT8 no app; manter pesos antigos para rollback. Ausência dos pesos PT-BR permite compatibilidade legada; checksum inválido falha. `ULTRAVISION_ASR_MODEL=legacy` no ambiente do processo seleciona legado. As transcrições antigas não mudam sozinhas: selecionar poucos arquivos e usar **Reprocessar IA**.
- `cargo xtask ci-local` verde foi anterior à troca; testes focais PT-BR e smoke nativo posterior não substituem CI hermética no commit atual. Saídas PT-BR CUDA e legado CPU em `target/uv2-runs/asr-ptbr-release-smoke-20261203/`. Não são avaliação no acervo nem smoke instalado. Consulte o registro para proveniência e limites.
- G0 e G4 seguem em andamento; G1–G3 e G7 bloqueados; G6 em andamento; G5 fora de escopo. G0-B precisa validation e revisão humana residual: inventário de impedimentos registra 52 consultas (41 dev, 11 test, zero validation), classes/grupos e adjudicação ausentes. Não abrir test lacrado prematuramente; não inventar avaliações. G4 ainda requer upgrade real 1.0.10, rollback e aceite do proprietário; UV2-143 depende de UV2-140/141/142. Gates exigem evidência, comando, commit e revisor.

## Candidato histórico

`E:\projetos\ultavision-max\target\uv2-runs\v2-ptbr-cuda-dbf2d5f\UltraVision-Setup-CUDA.exe`: 3.333.682.327 bytes; SHA-256 `a012f412a5056804d121fc3a1c734ddbf5b55fd81b94107570756fe1ab450bde`. Manifesto `build-manifest.json` e `SHA256SUMS.txt` estão na mesma pasta. Build partiu de `dbf2d5f`; durante o preparo, setup acrescentou BLAKE3 aos cinco arquivos no manifesto de modelos sem alterar SHA-256/pesos, fixado depois em `690a71a`. O verificador e dry-run passaram no momento do build; não houve instalação. Registro: `execucao/registros/Windows-CUDA-Parakeet-PTBR.md`.

Para conferir o artefato histórico após HEAD avançar, não use `-CheckGitHead`: compare o commit registrado no manifesto com `dbf2d5f` e valide hashes assim (workdir raiz):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File installer/verify-artifacts.ps1 -DistDir 'E:\projetos\ultavision-max\target\uv2-runs\v2-ptbr-cuda-dbf2d5f' -ExpectVariants Offline-CUDA
Get-Content 'E:\projetos\ultavision-max\target\uv2-runs\v2-ptbr-cuda-dbf2d5f\build-manifest.json'
powershell -NoProfile -ExecutionPolicy Bypass -File installer/smoke-install.ps1 -SetupPath 'E:\projetos\ultavision-max\target\uv2-runs\v2-ptbr-cuda-dbf2d5f\UltraVision-Setup-CUDA.exe' -Variant CUDA -DryRun
```

O verificador pode criar `SHA256SUMS.txt` se estiver ausente. A aprovação parcial da variante CUDA não verifica limites Online/Full nem fecha G4.

## Próximas ações

1. Preparar smoke instalado CUDA em VM/usuário isolado, após conferir espaço, backup e processos. `smoke-install.ps1` usa AppId compartilhado e altera temporariamente a chave HKCU de desinstalação, embora tente exportar/restaurar; diretório temporário sozinho não isola o registro. Não instalar sobre o usuário nem tocar biblioteca ativa sem autorização. Leia script e plano de recuperação antes; dry-run não é smoke real. Validar separadamente upgrade 1.0.10 e rollback em cópias verificadas; não presumir que smoke limpo cobre upgrade.
2. Numa cópia isolada, avaliar 3–5 recortes reais autorizados, comparar transcrição literal e tempos e registrar modelo/provider e limites; testar reprocessamento seletivo e preservação dos demais itens. Um workload GPU por vez; sem fallback determinístico implícito. Evitar dados privados no Git.
3. Executar `cargo xtask ci-local` no estado integrado, registrar commit e saída; usar `cargo xtask plan-check` para documentação. Executar `cargo xtask ci` quando capacidade e recursos reais estiverem disponíveis; não presumir testes GPU.
4. Avançar G0-B com coordenador e contribuidores humanos: guideline, split validation, cobertura/classes e revisão residual/adjudicação conforme `IMPEDIMENTOS.md` e `PROTOCOLO-BASELINE.md`. Formalizar evidências e solicitar revisão, sem promover gates antecipadamente.
