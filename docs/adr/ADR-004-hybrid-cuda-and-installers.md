# ADR-004: Execução Híbrida CUDA 13 / DirectML / CPU, Troca Pós-Instalação e Matriz de Instaladores

- **Status:** Aceito (2026-11-13)
- **Contexto:**
  1. Máquinas com GPU NVIDIA (ex.: RTX 3060 6 GB) obtêm ganho expressivo de latência e estabilidade em todos os 7 papéis ONNX usando **CUDA 13 + cuDNN 9** em vez de DirectML, mas nem todo usuário final possui hardware NVIDIA nem o CUDA Toolkit instalado globalmente no Windows.
  2. No `onnxruntime-win-x64-gpu_cuda13` (v1.24.4), `onnxruntime_providers_cuda.dll` depende de `cudnn64_9.dll` e das DLLs de runtime `cudart64_13.dll`, `cublas64_13.dll`, `cublasLt64_13.dll` e `cufft64_12.dll`. Sem resolução explícita do diretório no loader do Windows (`SetDllDirectoryW` + `preload_dylibs`), o provedor CUDA aborta ao tentar carregar símbolos cuDNN.
  3. A biblioteca `ort` inicializa o ambiente ONNX (`ORT_ENV`) via `OnceLock` global único por processo, impedindo carregar duas `onnxruntime.dll` distintas (`DirectML` e `CUDA`) simultaneamente na mesma instância de processo.

## Decisão

1. **Ordem de prioridade de execução (`uv-ml/src/ort_runtime.rs`):**
   - **Modos `Auto` e `Cuda`:** sondam o hardware via `detect_nvidia_cuda_hardware()` (`nvidia-smi` sem janela via `CREATE_NO_WINDOW`, com fallback para `C:\Windows\System32\nvcuda.dll`) e verificam a completude do runtime via `inspect_cuda_runtime()` (`ORT_CUDA_REQUIRED_DLLS`, `CUDNN_REQUIRED_DLLS` e `CUDA_TOOLKIT_REQUIRED_DLLS`).
   - Quando GPU NVIDIA e `models/cuda/` completo estão presentes, `ensure_ort_environment()` seleciona `models/cuda/onnxruntime.dll` como prioritário, aplica `SetDllDirectoryW` no Windows e chama `ep::cuda::preload_dylibs()`.
   - Quando falta hardware NVIDIA ou runtime CUDA válido, o provedor cai automaticamente e sem erro fatal para **DirectML** e, por último, **CPU**.
   - Tentativas de sessão em CUDA são bloqueadas preventivamente se a verificação de diretório completo falhar.

2. **Provisionamento nativo e troca pós-instalação (`uv-ml/src/downloader.rs`, `uv-app`):**
   - Implementado extrator ZIP/WHL/NUPKG puro em Rust (`extract_matching_dlls_from_zip` usando `flate2`, sem depender de ferramentas externas) e `ensure_cuda_runtime_provisioned()` / `ensure_directml_runtime_provisioned()`, sem limite artificial de banda em `download_file_resumable()`.
   - Na UI (*Configurações & Modelos*), alternar o provedor para **CUDA** em uma instalação DirectML:
     - **Com GPU NVIDIA:** dispara o download/extração automática em segundo plano para `<models_dir>/cuda/`. Se `is_ort_env_initialized()` já tiver vinculado DirectML no processo atual, a UI exibe aviso e botão de 1 clique (`🔄 Reiniciar UltraVision em CUDA agora`) para reiniciar imediatamente em CUDA.
     - **Sem GPU NVIDIA:** não baixa arquivos CUDA, emite mensagem explicativa de incompatibilidade de hardware e mantém fallback **DirectML → CPU**.

3. **Três variantes de instalador Inno Setup 6 (`installer/`):**
   - `Offline DirectML + CPU` (`UltraVision-Setup.exe`): `BundleModels=1`, `BundleCuda=0` (exclui `models/cuda/`), gerando executável final de **1.514,13 MB** (~1,51 GB).
   - `Offline 100% CUDA` (`UltraVision-Setup-CUDA.exe`): `BundleModels=1`, `BundleCuda=1`, validado em build por `uv-cli setup --models-dir models --bundle-cuda --strict`, incluindo todas as DLLs CUDA 13 / cuDNN 9 + DirectML/CPU, gerando executável final de **2.606,23 MB** (~2,61 GB).
   - `Online Híbrido` (`UltraVision-Setup-Online.exe`): `BundleModels=0`, executa `setup-dependencies.ps1` com `uv-cli setup --strict --auto-cuda` (e `--latest` opcional via `-LatestHfWeights`), provisionando `models/cuda/` automaticamente quando detecta GPU NVIDIA, gerando instalador de **19,07 MB**.
   - Todas as variantes preservam o mesmo `AppId`, encerram instâncias anteriores em `PrepareToInstall`, limpam `{app}\models` legado em `[InstallDelete]` e preservam bibliotecas/catálogo do usuário em `%LOCALAPPDATA%\UltraVision`.

## Consequências

- **Positivas:** Máxima compatibilidade out-of-the-box em máquinas sem NVIDIA (`UltraVision-Setup.exe` e `Online`), zero dependência de instalação manual de CUDA/cuDNN pelo usuário final (`UltraVision-Setup-CUDA.exe`, `Online` NVIDIA e troca pós-instalação in-app), e prioridade automática de CUDA onde disponível.
- **Negativas:** A troca `DirectML -> CUDA` em uma sessão que já executou inferência exige reinício rápido do processo devido ao `OnceLock` único da `onnxruntime.dll` no Windows; além disso, o instalador `Offline 100% CUDA` (~2,61 GB) é maior por embarcar as bibliotecas CUDA 13 + cuDNN 9 autocontidas.

## Nota de Verificação e Entrega Consolidada (2026-11-14)

1. **Stack de IA em CUDA:**
   - `SigLIP 2 Base 224` (`768d` alinhado, `pooler_output`, truncamento Matryoshka para `256d` com renormalização L2 unitária).
   - `UncensoredCaptioner` (Florence-2 INT8 + vocabulário sintetizado PT-BR/EN com cache `OnceLock` sem censura).
   - `ParakeetTranscriber` + `SileroVadDetector` (ASR PT-BR sem limite de tempo, `max_audio_transcribe_secs = 0`).
   - `PpOcrRecognizer` (frames `thumb_1024`, CTC probability decoding calibrado em 0.35).
   - `SCRFD 10G` + `ArcFace R100` (`512d`, clusterização facial tolerante a poses com até 5 protótipos de pose por pessoa, `locked_person`, `MergePeople`, `AssignFaceToPerson`, auto-merge em renomeações com mesmo nome, `suggested_merges`).
   - `BgeReranker` (BGE-Reranker-v2-m3 Q8) sempre ativo em CUDA nos modos `Fast` (Top-20) e `Deep` (Top-60).
2. **Suíte de Testes Verificada:**
   - `crates/uv-ml`: **21/21 passed**, incluindo **9/9** testes de inferência real em hardware GPU CUDA e DirectML (`real_siglip2_visual_text_alignment_ptbr_and_en`, `real_uncensored_vlm_and_tagger_cuda`, `real_asr_parakeet_tdt_transcription_cuda`, `real_ppocr_detection_and_recognition_cuda`, `real_face_detection_and_arcface_recognition_cuda`, `real_bge_reranker_cuda_batching`, `real_directml_inference_all_models_smoke`, etc.).
   - Workspace total: **89 passed; 0 failed; 0 ignored** (`cargo test --workspace -- --test-threads=1`).
3. **Instaladores Validados:** Gerados via `installer/build-installer.ps1 -Variant All` em `dist/`.
