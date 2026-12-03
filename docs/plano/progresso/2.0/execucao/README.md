# Execução coordenada UV2-109–147

Continuidade e prompt para o próximo agente: [HANDOFF-TERRA.md](HANDOFF-TERRA.md).

## Escopo
Release inicial pessoal/local Windows x64, CUDA, RTX 3060 Laptop 6 GiB. Aceite: 50k biblioteca mista foto/áudio/vídeo, 100k escala, 500k stress; clipes curtos, 10–60 min e stress >1h. Encontrar momento correto em fala, OCR, ações visuais e sons comuns não verbais. “Enquanto” requer evidência sobreposta; pista única é parcial. Preservar a transcrição literal em PT-BR, incluindo verbos, gíria e palavrões. Datasets/pesos privados; sem assinatura/distribuição pública. TXT/MD/PDF textual primeiro, depois scans/layout; arbitrários começam por metadados. macOS Apple Silicon Pro é futuro e não bloqueia release, conforme ADR-006.

## Protocolo
- Só coordenador edita PLANO, STATUS, GATES e evidence. Workers entregam diff e saídas, sem commit/stage.
- Um owner por arquivo; até 3 workers + coordenador; somente um workload pesado RTX.
- Runs/bibliotecas/saídas locais exclusivos; sem escrita compartilhada de manifest, migration ou aggregator.
- Um concern por commit; modelo/schema/ranking separados. UV2-104 é owner do schema; não editar/reescrever migrations 0009/0010.
- Cada registro inclui base, worktree, arquivos, comandos, resultado e próxima ação. Impedimentos incluem condição e owner.
- Desvio: proposta → ADR → atualizar plano antes de codificar.
- Handoff lê git status, rev-parse HEAD e worktree list. Gates precisam comando, evidência conforme evidence/TEMPLATE.md, commit e assinaturas.
- Não inventar checks concluídos nem rótulos humanos. Ausência de dados é bloqueio explícito.

Comandos disponíveis: cargo xtask plan-check; cargo xtask ci-local; cargo xtask ci. Cartões identificam comandos específicos futuros para coordenador refinar no dispatch.
