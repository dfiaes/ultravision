# Protocolo de baseline isolada — UV2-113

> Estado: protocolo proposto; nenhum run executado nesta tarefa. Paths de exemplo são locais para uma cópia de trabalho. A origem é somente leitura; não usar E:/avaliacao-uv como --set, não abrir lockbox e não alterar a origem.

## O que existe no código

Inspecionado em crates/uv-cli/src/cli.rs, eval_set.rs, audit.rs e ablate.rs:

- Comandos existentes: uv-cli eval freeze, eval run e eval audit. eval run aceita --set, --split, --mode fast|deep, --profile full|m0, --require-real e --json.
- eval run valida queries/labels e frozen.json se presente, recria uma biblioteca de avaliação descartável em .eval e grava baseline-<split>.json dentro do diretório passado em --set. Uma nova execução com o mesmo set/split substitui o baseline anterior.
- eval audit lê o baseline e a biblioteca que ele aponta; os flags strict exigem proveniência real e podem reprovar determinismo ou rótulos de IA.
- eval freeze calcula SHA-256 do conjunto e guarda arquivos, tamanhos e hashes em frozen.json. Não executar freeze --force nesta preparação.
- eval build tem --force; o código pode remover media e arquivos derivados do destino. Não usar contra origem nem contra cópia congelada.
- baseline existente guarda set/split, frozen/set_sha256, caminho do DB, modo, perfil, model_ids, proveniência por papel/índice, métricas e resultados por consulta.
- eval run não fornece sozinho o envelope completo descrito adiante. Commit/dirty, hardware/software, hashes de pesos/configuração, hashes dos outputs, comandos e exit codes exigem um run manifest local complementar. UV2-107 contém um relatório de ablação abrangente, mas isso não significa que eval run já emita o envelope.
- As linhas de preparação são protocolo PowerShell para uso futuro, não executadas. O helper abaixo registra um manifesto complementar após o run; não executa nem valida a avaliação.

## Isolamento e sobrescrita

1. Preparar uma cópia local única do set lendo a origem sem modificá-la. Cópia e outputs permanecem locais. Não versionar corpus, queries, labels, media paths ou hashes por arquivo.
2. Criar um diretório inédito por run/configuração. Não reutilizar, limpar ou selecionar output existente. Não passar E:/avaliacao-uv para eval run, eval freeze, eval build, eval feedback export ou qualquer comando que escreva no set.
3. Copiar o clone local preparado para a pasta exclusiva do run. Executar eval run somente nessa cópia; ela contém o baseline e .eval descartável.
4. Não usar --force. Se destino já existir, parar e escolher novo runId. Antes da avaliação, confirmar ausência de baseline-<split>.json; depois, confirmar que o novo arquivo está dentro de runDir/set.
5. Não copiar nem incluir lockbox. Não usar test/lockbox para calibração. UV2-114 aguarda aceite humano e gates aplicáveis.
6. A cópia é uma barreira operacional, não destino de publicação. Dúvida sobre origem, split ou privacidade interrompe o run.

## Preparação futura em PowerShell

Exemplo não executado. sourceSet aponta para uma cópia local preparada e sem lockbox. Nunca apontar para E:/avaliacao-uv; a origem permanece somente leitura.

~~~powershell
$sourceSet = 'E:/uv2-113-authorized-copy/set'
$protectedSet = 'E:/avaliacao-uv'
$runRoot = 'E:/uv2-113-runs'
$runId = 'dev-full-fast-YYYYMMDD-HHMMSS'
$runDir = Join-Path $runRoot $runId
$setCopy = Join-Path $runDir 'set'

$trimChars = [char[]]@([char]92, '/')
$sourceResolved = [IO.Path]::GetFullPath((Resolve-Path -LiteralPath $sourceSet).Path).TrimEnd($trimChars)
$protectedResolved = [IO.Path]::GetFullPath((Resolve-Path -LiteralPath $protectedSet).Path).TrimEnd($trimChars)
$separator = [IO.Path]::DirectorySeparatorChar
$sourceIsProtected = $sourceResolved.Equals($protectedResolved, [StringComparison]::OrdinalIgnoreCase) -or
    $sourceResolved.StartsWith($protectedResolved + $separator, [StringComparison]::OrdinalIgnoreCase) -or
    $protectedResolved.StartsWith($sourceResolved + $separator, [StringComparison]::OrdinalIgnoreCase)
if ($sourceIsProtected) {
    throw 'Origem coincide com E:/avaliacao-uv, está dentro dela ou a contém; usar clone local preparado separado.'
}
if (Test-Path -LiteralPath $runDir) {
    throw 'runDir já existe; escolha novo runId. Não reutilize/limpe runs.'
}
New-Item -ItemType Directory -Path $runDir | Out-Null
Copy-Item -LiteralPath $sourceSet -Destination $setCopy -Recurse
if (Test-Path -LiteralPath (Join-Path $setCopy 'baseline-dev.json')) {
    throw 'A cópia já contém baseline-dev.json; preserve-a e prepare novo run isolado.'
}
if (-not (Test-Path -LiteralPath (Join-Path $setCopy 'frozen.json'))) {
    throw 'Set sem freeze; interrompa para revisão. Não rode freeze automaticamente.'
}
~~~

Antes da inferência, verificar que a cópia não contém lockbox e que o split foi revisado. Se não for possível estabelecer isso sem inspecionar conteúdo fora do escopo, parar.

## Execução futura em clone isolado

Usar quando o plano/gate da execução permitir, após revisão humana do split e agendamento de recursos. O comando da CLI existe; não foi executado nesta tarefa:

~~~powershell
$stdout = Join-Path $runDir 'eval-run.json'
$stderr = Join-Path $runDir 'eval-run.stderr.txt'
& cargo run --release -p uv-cli -- eval run --set $setCopy --split dev --profile full --mode fast --require-real --json 1> $stdout 2> $stderr
$runExit = $LASTEXITCODE
if ($runExit -ne 0) { throw "eval run falhou: exit $runExit; preserve saídas e não repita no mesmo run." }
$baseline = Join-Path $setCopy 'baseline-dev.json'
if (-not (Test-Path -LiteralPath $baseline)) { throw 'Baseline não foi criado no setCopy esperado.' }
~~~

Outra combinação de profile/mode/split recebe outro runId e setCopy. Não compartilhar baseline, biblioteca .eval, manifest mutável ou output. eval run pode usar GPU conforme modelos/provider; agendar um run pesado por vez.

Auditoria existente, somente depois de baseline íntegro:

~~~powershell
& cargo run --release -p uv-cli -- eval audit --set $setCopy --split dev --require-real --fail-on-deterministic --fail-on-ai-labels --json 1> (Join-Path $runDir 'eval-audit.json') 2> (Join-Path $runDir 'eval-audit.stderr.txt')
$auditExit = $LASTEXITCODE
~~~

Capturar exit codes/saídas no run local. Evitar publicar saída detalhada que possa conter consulta ou path privado.

## Run manifest complementar

Nome proposto: run-manifest.json, exclusivo no diretório local do run. Não é produzido automaticamente por eval run. Manter a versão completa local; compartilhar somente agregados autorizados, sem consultas, labels, nomes/path de mídia ou hashes por arquivo.

| Grupo | Campos mínimos |
|---|---|
| Identidade | schema_version, run_id, timestamps UTC, task_id, host pseudônimo local |
| Código/ferramenta | git commit completo, dirty, argv literal, exit code de cada comando, versão/build de uv-cli, SHA-256 do binário; se --version não existir, registrar indisponibilidade e hash do executável |
| Hardware/OS | Windows build, CPU, RAM, GPU/VRAM, driver NVIDIA, versões CUDA/cuDNN/ONNX Runtime efetivamente disponíveis |
| Dataset | ID pseudônimo, split, set_sha256 e manifest_sha256 de frozen.json, contagens agregadas, referência ao inventário local; não compartilhar paths. frozen.json registra lista de arquivos/bytes/SHA. moments.jsonl entra no hash somente quando o suporte estiver implementado e o arquivo fizer parte do freeze |
| Configuração | profile, mode, filtros/limites/seeds, config efetiva e config_sha256, schema/index format, geração publicada, protocolo temporal/qrels |
| Modelo/runtime | por papel e index.*: model_id, provider observado, dtype, mode/compact e dimensão quando disponível; hash do manifest de modelos; arquivos de pesos/tokenizer carregados com path relativo local, bytes, hash declarado e SHA-256 real |
| Resultados | baseline/audit paths relativos e hashes/bytes, métricas agregadas e contagens por classe somente se publicáveis, warnings/erros/limitações. Nunca incluir textos ou saída individual no resumo compartilhado. |

Baseline é fonte da proveniência realmente observada por papel/índice. Hardware, build, commit, hashes de peso/config e comandos vêm do envelope complementar. Se campo não puder ser medido, registrar null e motivo, nunca reutilizar valor de outra execução. Provider não é inferido pela GPU instalada.

### Registro local após um run

O helper `scripts/write-run-manifest.ps1` recebe arquivos existentes e cria `run-manifest.json` no diretório existente do run, com criação exclusiva (não sobrescreve). Não executa eval nem copia mídia. Exemplo de sintaxe para uso futuro, com paths locais escolhidos pelo operador:

~~~powershell
& 'E:/projetos/ultavision-max/docs/plano/progresso/2.0/execucao/scripts/write-run-manifest.ps1' `
  -RunDir $runDir -Frozen (Join-Path $setCopy 'frozen.json') `
  -Baseline $baseline -Context (Join-Path $runDir 'context.json') `
  -Audit (Join-Path $runDir 'eval-audit.json') -Config $configPath -Binary $binaryPath
~~~

`Frozen`, `Baseline` e `Context` são obrigatórios; `Audit`, `Config` e `Binary` são opcionais, mas todo path fornecido deve apontar para arquivo existente. O contexto deve ser objeto JSON local preparado pelo operador, com identidade, timestamps do run, commit completo/dirty, comandos e exit codes, hardware/runtime, dataset, configuração, modelos/pesos observados, resultados e limitações conforme a tabela acima. Para cada dado indisponível, usar `null` e registrar o motivo no contexto. Inclua hashes reais dos pesos efetivamente carregados e demais hashes necessários no contexto quando aplicável. O helper registra SHA-256 e bytes dos arquivos fornecidos e armazena seus paths absolutos locais; não interpreta seus conteúdos nem confere a veracidade ou completude do contexto, proveniência, freeze ou isolamento. A data gerada é a do manifesto, não do run. A ausência de audit/config/binário fica como `null` e precisa de motivo no contexto.

O manifesto pode conter paths, hashes e outros dados privados: mantenha-o e o contexto fora do Git, junto ao run local protegido. Compartilhe apenas agregados autorizados. A criação do arquivo não significa que o envelope esteja completo nem satisfaz, por si só, critério de execução, aceite ou gate; revise todos os campos e preserve a parada se o envelope completo não puder ser estabelecido.
## Hashes e reprodutibilidade

Na execução futura do plano, registrar set_sha256 do freeze, SHA-256 de baseline/audit, config e binário. Conferir hash real dos pesos referenciados pelo runtime, não só o declarado no manifest. Lista detalhada de arquivos e hashes permanece local e protegida. Comparações só são pareadas se hash do set, config, pesos, split, profile, mode e geração coincidirem. Um split ou artefato diferente é outro run.

Comandos de inventário que podem integrar dispatch aprovado; não executados aqui:

~~~powershell
git rev-parse HEAD
git status --short
Get-ComputerInfo | Select-Object WindowsProductName, WindowsVersion, OsBuildNumber
Get-CimInstance Win32_Processor | Select-Object -ExpandProperty Name
Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion, AdapterRAM
Get-FileHash -Algorithm SHA256 -LiteralPath $baseline
Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $setCopy 'frozen.json')
~~~

Versões CUDA/cuDNN/ORT e modelo vêm do runtime/log e manifest local; registrar provider/dtype/mode observados no baseline/audit. Peso tem que ser hash do arquivo efetivamente carregado.

## Inventário histórico agregado e limites

Os itens abaixo vêm do status/evidências existentes e não foram recalculados nesta tarefa:

- Baseline histórico M0/test de 2026-11-18: 11 consultas; métricas antigas Recall@10 0,0850, MRR 0,1917 e nDCG@10 0,0916. É histórico e usa definições anteriores; não representa qualidade temporal.
- Baseline real Full/Deep dev: 41 consultas, proveniência ONNX/CUDA na evidência UV2-03; Recall@10 0,4143, Success@10 1,0, MRR@10 0,7042, nDCG@10 0,5301, judged@10 0,5075, candidate recall@100 0,8719 e p95 9,28 s. Avaliação real histórica, não qrels temporais adjudicados.
- UV2-30 contém harness sintético de 50k/100k/500k. É orçamento de engenharia, não substitui biblioteca real nem qualidade semântica.
- UV2-103 contém 50 fotos reais de 12,17–16,78 MP e busca concorrente à ingestão de 32 fotos; warm p95 reportado 100,67 ms. Não é baseline temporal nem teste de 50k misto.
- Estado agregado comunicado pelo coordenador: E:/avaliacao-uv tem 52 consultas (41 dev, 11 test), 0 validation, 0 classes/grupos e 2 negativas sem categoria; 757 labels têm source, sem annotator/reviewed_by/adjudicated_by/guideline e sem intervalos temporais. Nenhuma linha, consulta ou nome individual foi copiado.
- Portanto, não existe baseline temporal adjudicado. Não inferir classe, intervalos, validation ou split temporal das métricas/labels atuais.

## Critérios de parada

Parar, registrar condição e responsável, se:

- origem for E:/avaliacao-uv, não for cópia local separada, paths coincidirem ou houver dúvida de junction/redirect;
- destino existir, já houver baseline, lockbox estiver presente ou não for possível provar que foi excluído;
- split/grupo/classe não estiver definido, inputs mudaram após freeze ou qrels não tiverem revisão humana;
- provider/peso real não puder ser confirmado, hash de peso divergir, modelos/runtime faltarem ou GPU estiver ocupada;
- código estiver dirty sem registro, set mudar de hash ou comando escrever fora de runDir;
- saída puder expor consulta/path privada;
- não houver mecanismo de manifest completo: não fingir sucesso; registrar os campos faltantes e pedir harness/dispatch.

## Próximos passos UV2-114

UV2-114 depende de UV2-110/111/112/113. Esperar guideline/piloto/qrels temporais humanos, parser e métricas validados e protocolo revisado. Coordenador seleciona a cópia local isolada, confirma lockbox ausente, freeze, split revisado, destino vazio, owners e agenda de GPU; cria runDir exclusivo; executa eval real só na cópia e coleta manifest. Se não houver validation e adjudicação temporal, G0-B continua bloqueado. Fechamento requer comandos/exit codes, hashes autorizados, resultados e assinatura. Este protocolo não fecha tarefa ou gate.
