[CmdletBinding()]
param(
    [string]$Destination
)
$ErrorActionPreference = 'Stop'
$ProjectRoot = 'E:\projetos\ultavision-max'
$RunsRoot = Join-Path $ProjectRoot 'target\uv2-runs'
$Rate = 16000
$VoiceName = 'Microsoft Maria Desktop'
$sentences = @(
    'A câmera registrou um veículo azul entrando na rua principal.',
    'Pouco depois, uma pessoa atravessou a faixa perto da praça.',
    'O veículo parou diante do mercado e seguiu em direção à ponte.',
    'No fim da gravação, as luzes desapareceram atrás dos prédios.'
)
$reference = ($sentences -join ' ')
if (-not $Destination) {
    $stamp = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ')
    $Destination = Join-Path $RunsRoot ("asr-ptbr-fixtures-{0}-{1}" -f $stamp, ([Guid]::NewGuid().ToString('N').Substring(0,8)))
}
$fullDestination = [IO.Path]::GetFullPath($Destination)
$fullRunsRoot = [IO.Path]::GetFullPath($RunsRoot).TrimEnd('\') + '\'
if (-not $fullDestination.StartsWith($fullRunsRoot, [StringComparison]::OrdinalIgnoreCase)) {
    throw "Destino deve estar dentro de $RunsRoot"
}
[IO.Directory]::CreateDirectory($RunsRoot) | Out-Null
if (Test-Path -LiteralPath $fullDestination) { throw "Destino já existe: $fullDestination" }
[IO.Directory]::CreateDirectory($fullDestination) | Out-Null
Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $voice = $synth.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Name -eq $VoiceName } | Select-Object -First 1
    if (-not $voice) { throw "Voz SAPI exigida indisponível: $VoiceName" }
    $synth.SelectVoice($VoiceName)
    $synth.Rate = 0
    $synth.Volume = 100
    $synth.SetOutputToNull()
    $synth.SetOutputToWaveFile((Join-Path $fullDestination 'probe.wav'),
        [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new($Rate, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono))
    $synth.Speak('Teste.')
    $synth.SetOutputToNull()
    Remove-Item -LiteralPath (Join-Path $fullDestination 'probe.wav') -Force
    $parts = New-Object 'System.Collections.Generic.List[System.Int16]'
    $events = New-Object 'System.Collections.Generic.List[object]'
    $startSample = 0
    for ($i = 0; $i -lt $sentences.Count; $i++) {
        $tmp = Join-Path $fullDestination ("_part-{0}.wav" -f $i)
        $synth.SetOutputToWaveFile($tmp,
            [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new($Rate, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono))
        $synth.Speak($sentences[$i])
        $synth.SetOutputToNull()
        $bytes = [IO.File]::ReadAllBytes($tmp)
        if ($bytes.Length -lt 44 -or [Text.Encoding]::ASCII.GetString($bytes,0,4) -ne 'RIFF' -or [Text.Encoding]::ASCII.GetString($bytes,8,4) -ne 'WAVE') { throw 'SAPI gerou WAV inválido.' }
        $dataOffset = 12
        $dataLength = 0
        while ($dataOffset + 8 -le $bytes.Length) {
            $chunkId = [Text.Encoding]::ASCII.GetString($bytes,$dataOffset,4)
            $chunkLength = [BitConverter]::ToInt32($bytes,$dataOffset+4)
            if ($chunkId -eq 'data') { $dataOffset += 8; $dataLength = $chunkLength; break }
            $dataOffset += 8 + $chunkLength + ($chunkLength % 2)
        }
        if ($dataLength -le 0 -or $dataOffset + $dataLength -gt $bytes.Length -or ($dataLength % 2) -ne 0) { throw 'Bloco PCM da saída SAPI inválido.' }
        if ([BitConverter]::ToInt32($bytes,24) -ne $Rate -or [BitConverter]::ToInt16($bytes,22) -ne 1 -or [BitConverter]::ToInt16($bytes,34) -ne 16) { throw 'SAPI não respeitou 16 kHz mono PCM16.' }
        $count = [int]($dataLength / 2)
        for ($n = 0; $n -lt $count; $n++) { $parts.Add([BitConverter]::ToInt16($bytes, $dataOffset + 2*$n)) }
        $events.Add([ordered]@{ event_id=("sentence_{0}" -f ($i+1)); text=$sentences[$i]; start_sample=$startSample; end_sample=($startSample+$count); start_seconds=[Math]::Round($startSample/$Rate,6); end_seconds=[Math]::Round(($startSample+$count)/$Rate,6) })
        $startSample += $count
        if ($i -lt $sentences.Count-1) {
            $gap = [int]($Rate * 0.18)
            for ($n=0; $n -lt $gap; $n++) { $parts.Add([int16]0) }
            $startSample += $gap
        }
        Remove-Item -LiteralPath $tmp -Force
    }
    $source = $parts.ToArray()
    if ($source.Length -eq 0) { throw 'Síntese SAPI vazia.' }
    $cutSamples = @($events[1].end_sample, $events[2].end_sample)
    function Write-Wav([string]$Path, [int16[]]$Samples) {
        $fs = [IO.File]::Open($Path, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None)
        try {
            $bw = New-Object IO.BinaryWriter($fs)
            try {
                $dataBytes = $Samples.Length * 2
                $bw.Write([Text.Encoding]::ASCII.GetBytes('RIFF')); $bw.Write([int](36 + $dataBytes)); $bw.Write([Text.Encoding]::ASCII.GetBytes('WAVE'))
                $bw.Write([Text.Encoding]::ASCII.GetBytes('fmt ')); $bw.Write([int]16); $bw.Write([int16]1); $bw.Write([int16]1); $bw.Write([int]$Rate); $bw.Write([int]($Rate*2)); $bw.Write([int16]2); $bw.Write([int16]16)
                $bw.Write([Text.Encoding]::ASCII.GetBytes('data')); $bw.Write([int]$dataBytes)
                foreach ($sample in $Samples) { $bw.Write([int16]$sample) }
            } finally { $bw.Dispose() }
        } finally { if ($fs) { $fs.Dispose() } }
    }
    function Save-Record([string]$Id, [int16[]]$Samples, [string]$Ref, [hashtable]$Extra) {
        $path = Join-Path $fullDestination ($Id + '.wav')
        Write-Wav $path $Samples
        $hash = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
        $script:rows.Add([ordered]@{clip_id=$Id; audio_path=($Id+'.wav'); reference=$Ref})
        $actualEvents = @($events.ToArray() | Where-Object { $_.end_sample -le $Samples.Length })
        $retainedReference = ($actualEvents | ForEach-Object { $_.text }) -join ' '
        $script:records.Add([ordered]@{clip_id=$Id; file=($Id+'.wav'); sha256=$hash; frames=$Samples.Length; duration_seconds=[Math]::Round($Samples.Length/$Rate,6); channels=1; sample_rate_hz=$Rate; sample_format='PCM signed 16-bit little-endian'; original_reference=$reference; retained_reference=$retainedReference; actual_spoken_events=$actualEvents; metadata=$Extra})
    }
    $rows = New-Object 'System.Collections.Generic.List[object]'
    $records = New-Object 'System.Collections.Generic.List[object]'
    Save-Record 'speech_full' $source $reference @{condition='continuous_speech'; source='SAPI Microsoft Maria Desktop'}
    $mixed = New-Object 'System.Int16[]' $source.Length
    $musicPeak = 0.03
    for ($i = 0; $i -lt $source.Length; $i++) {
        $music = $musicPeak * ([Math]::Sin(2*[Math]::PI*220*$i/$Rate) + 0.5*[Math]::Sin(2*[Math]::PI*329.63*$i/$Rate))
        $value = [Math]::Round($source[$i] + 32767*$music)
        $value = [Math]::Max(-32768, [Math]::Min(32767, $value))
        $mixed[$i] = [int16]$value
    }
    Save-Record 'speech_music' $mixed $reference @{condition='continuous_speech_plus_synthetic_music'; music_components_hz=@(220,329.63); music_peak_amplitude_full_scale=0.045; music_definition='0.03*sin(220 Hz) + 0.015*sin(329.63 Hz), amplitudes relative to full scale'}
    Save-Record 'silence' ([int16[]]::new($Rate*3)) '' @{condition='digital_silence'; sample_value=0}
    foreach ($cut in $cutSamples) {
        $sentenceNumber = if ($cut -eq $cutSamples[0]) { 2 } else { 3 }
        $id = 'speech_cut_after_sentence_{0}' -f $sentenceNumber
        $prefix = New-Object 'System.Int16[]' $cut
        [Array]::Copy($source,$prefix,$cut)
        $omitted = @($events | Where-Object { $_.start_sample -ge $cut } | ForEach-Object { $_.text })
        Save-Record $id $prefix $reference @{condition='temporal_truncation'; cut_sample=$cut; cut_seconds=[Math]::Round($cut/$Rate,6); origin_reference=$reference; omitted_events=$omitted; expected_omission='A referência da origem permanece íntegra por projeto; omitted_events foram falados na origem e estão ausentes após este corte.'}
    }
    $manifest = [ordered]@{schema_version=1; dataset='synthetic_ptbr_sapi'; generated_at_utc=[DateTime]::UtcNow.ToString('o'); voice=$VoiceName; voice_culture='pt-BR'; synthesis='Windows SAPI System.Speech; offline'; sample_rate_hz=$Rate; channels=1; sample_format='PCM signed 16-bit little-endian'; reference_origin_text=$reference; event_intervals=$events; files=$records; notes=@('Silêncio é digital, todos os samples zero.','Música é soma de senos gerados localmente com amplitudes fixas conhecidas; não é gravação.','Variantes de corte conservam a referência completa da fala de origem e identificam os eventos realmente removidos.','A síntese pode variar entre versões/instalações do SAPI; hash publicado identifica exatamente cada arquivo gerado.') }
    $json = $manifest | ConvertTo-Json -Depth 32
    [IO.File]::WriteAllText((Join-Path $fullDestination 'manifest.json'),$json,(New-Object Text.UTF8Encoding($false)))
    $jsonl = ($rows | ForEach-Object { $_ | ConvertTo-Json -Compress -Depth 16 }) -join [Environment]::NewLine
    [IO.File]::WriteAllText((Join-Path $fullDestination 'manifest.jsonl'),$jsonl+[Environment]::NewLine,(New-Object Text.UTF8Encoding($false)))
    $pairs = [ordered]@{pairs=@([ordered]@{clip_id='speech_music'; control_id='speech_full'; condition='synthetic_music'},[ordered]@{clip_id='speech_cut_after_sentence_2'; control_id='speech_full'; condition='temporal_cut_after_sentence_2'},[ordered]@{clip_id='speech_cut_after_sentence_3'; control_id='speech_full'; condition='temporal_cut_after_sentence_3'}); silence_ids=@('silence')}
    [IO.File]::WriteAllText((Join-Path $fullDestination 'pairs.json'),($pairs | ConvertTo-Json -Depth 16),(New-Object Text.UTF8Encoding($false)))
    Write-Output "Fixtures geradas e manifestadas em $fullDestination"
} finally { $synth.Dispose() }
