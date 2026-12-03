# Candidato Windows CUDA — Parakeet PT-BR

- Data: 2026-12-03; commit `dbf2d5f259b6ba8fb1fec41b6919a72b7f169e30`.
- Durante a preparação, `setup --bundle-cuda` acrescentou automaticamente hashes BLAKE3 aos cinco novos arquivos no manifesto rastreado; os SHA-256 e modelos não foram alterados.
- Escopo: candidato pessoal Windows x64, variante Offline-CUDA, com pesos PT-BR e legados incluídos. Testes foram omitidos no build com `-SkipTests`.
- Diretório isolado: `E:\projetos\ultavision-max\target\uv2-runs\v2-ptbr-cuda-dbf2d5f`.
- Instalador: `UltraVision-Setup-CUDA.exe`, 3.333.682.327 bytes, SHA-256 `a012f412a5056804d121fc3a1c734ddbf5b55fd81b94107570756fe1ab450bde`.
- Manifesto: `target/uv2-runs/v2-ptbr-cuda-dbf2d5f/build-manifest.json`; somas: `target/uv2-runs/v2-ptbr-cuda-dbf2d5f/SHA256SUMS.txt`.

## Comandos e resultados

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File installer/build-installer.ps1 -Version 2.0.0 -Variant Cuda -DistDir 'E:\projetos\ultavision-max\target\uv2-runs\v2-ptbr-cuda-dbf2d5f' -SkipTests
powershell -NoProfile -ExecutionPolicy Bypass -File installer/verify-artifacts.ps1 -DistDir 'E:\projetos\ultavision-max\target\uv2-runs\v2-ptbr-cuda-dbf2d5f' -CheckGitHead -ExpectVariants Offline-CUDA
powershell -NoProfile -ExecutionPolicy Bypass -File installer/smoke-install.ps1 -SetupPath 'E:\projetos\ultavision-max\target\uv2-runs\v2-ptbr-cuda-dbf2d5f\UltraVision-Setup-CUDA.exe' -Variant CUDA -DryRun
```

Os três comandos terminaram com código 0. O build verificou o bundle CUDA estritamente e o ISCC incluiu arquivos PT-BR e legados. O verificador confirmou tamanho, SHA-256 e commit HEAD, gerando o arquivo de somas; os orçamentos das variantes Online e Full DirectML não foram avaliados nesta build. O dry-run identificou o instalador e seu plano, sem executar instalação ou remoção.

As saídas do smoke nativo PT-BR CUDA e legado CPU estão em `target/uv2-runs/asr-ptbr-release-smoke-20261203/` (`ptbr-cuda-g1.json`, `ptbr-cuda-silence.json` e `legacy-cpu-g1.json`). Não representam teste instalado nem avaliação de qualidade no acervo real.

## Pendências

Priorizar validação segura de instalação, upgrade e rollback em ambiente isolado e reprocessamento seletivo de poucos arquivos. Os demais critérios, evidências e revisões dos gates continuam pendentes; este registro não declara G4 ou release aprovado.
