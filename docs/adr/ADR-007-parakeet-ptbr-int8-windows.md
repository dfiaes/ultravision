# ADR-007: Parakeet PT-BR INT8 como padrão no Windows

- **Status:** aceito pelo proprietário; implementação e validação pendentes
- **Data:** 2026-12-03
- **Referências:** `docs/plano/PLANO-2.0.md` §15, UV2-120, UV2-121 e UV2-143; ADR-006.

## Contexto

O proprietário decidiu antecipar a adoção do Parakeet PT-BR INT8 para acelerar a entrega pessoal Windows V2, antes do fechamento da avaliação comparativa formal. O baseline atual é Parakeet TDT 0.6B v3 INT8; a avaliação e a integração do candidato PT-BR continuam pendentes.

## Decisão

1. O padrão de ASR pretendido para a V2 pessoal Windows passa a ser Parakeet PT-BR INT8, com origem prevista `alefiury/parakeet-tdt-v3-ptBR-30s-onnx`.
2. Preservar os pesos e a possibilidade de retorno ao modelo anterior; não substituir silenciosamente por outro modelo ou fallback determinístico.
3. A decisão autoriza implementar a troca antes de concluir a comparação formal. Não é evidência de qualidade, compatibilidade, paridade ou funcionamento instalado.
4. Permanecem necessários verificar origem, licença e hashes reais, compatibilidade do runtime e tokenizer, paridade de saída, comportamento e qualidade PT-BR, timestamps, desempenho e execução no Windows alvo, bem como a presença correta dos pesos e o smoke dos pacotes.
5. Os critérios e dependências existentes de G0–G4, G6–G7 e UV2-143, incluindo revisão, evidência e upgrade/rollback, permanecem intactos; G5 segue fora de escopo conforme ADR-006. A decisão não autoriza declarar o release concluído.

## Consequências e verificação

A implementação deve manter rastreabilidade de modelo e provider, permitir rollback e registrar falhas reais. Executar os testes e avaliações aplicáveis de UV2-120/121 e o fluxo de build/verificação/smoke Windows de UV2-143 após a integração; registrar comandos, resultados e limites nas evidências correspondentes. Enquanto essas verificações e os gates exigidos não forem aceitos, o release permanece pendente.

## Operação e rollback

O aplicativo usa PT-BR como padrão quando os novos pesos estão disponíveis; o pacote deve incluir os arquivos novos. Para compatibilidade, se os pesos PT-BR estiverem ausentes, usa-se o modelo legado. Um checksum inválido deve produzir falha, sem recorrer ao legado por esse motivo. Para selecionar explicitamente o modelo anterior no aplicativo, definir `ULTRAVISION_ASR_MODEL=legacy` no ambiente do processo antes de iniciá-lo.

Para um smoke da CLI com o candidato e CUDA, enviar a solicitação JSON por stdin a `uv-cli asr transcribe --model ptbr --provider cuda --models-dir models`. O comando e o pacote novo ainda precisam ser verificados no ambiente alvo; esta ADR não declara o smoke aprovado.

As transcrições existentes não mudam automaticamente com a troca. Para obter novas transcrições, selecionar poucos arquivos no aplicativo e usar o botão **Reprocessar IA**.
