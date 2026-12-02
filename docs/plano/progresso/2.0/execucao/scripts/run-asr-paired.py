#!/usr/bin/env python3
"""Runner ASR experimental: manifesto JSONL, config JSON e destino novo.

Config: {"backends": [{"id": "nome", "argv": ["executavel", "arg"]}, ...]}.
Cada processo recebe JSON {clip_id, audio_path} no stdin e devolve JSON
{hypothesis: texto, inclusive vazio} no stdout. Não usa shell nem fallback.
Os pares e o relatório contêm dados sensíveis: mantenha-os em local protegido.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import time
import wave


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_manifest(path):
    rows, seen = [], set()
    with path.open(encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or set(row) != {'clip_id', 'audio_path', 'reference'}:
                    raise ValueError('campos esperados: clip_id, audio_path, reference')
                cid, audio, reference = row['clip_id'], row['audio_path'], row['reference']
                if not isinstance(cid, str) or not cid.strip() or cid in seen:
                    raise ValueError('clip_id vazio ou duplicado')
                if not isinstance(audio, str) or not audio.strip() or not isinstance(reference, str):
                    raise ValueError('audio_path deve ser texto não vazio e reference texto')
                audio = Path(audio)
                if not audio.is_absolute():
                    audio = path.parent / audio
                audio = audio.resolve(strict=True)
                if audio.suffix.lower() != '.wav' or not audio.is_file():
                    raise ValueError('áudio deve ser arquivo WAV')
                with wave.open(str(audio), 'rb') as wav:
                    if wav.getnchannels() < 1 or wav.getframerate() < 1 or wav.getnframes() < 1:
                        raise ValueError('WAV vazio ou inválido')
                    # Detecta truncamento dos quadros declarados.
                    remaining = wav.getnframes()
                    frame_size = wav.getnchannels() * wav.getsampwidth()
                    while remaining:
                        count = min(remaining, 65536)
                        if len(wav.readframes(count)) != count * frame_size:
                            raise ValueError('WAV truncado')
                        remaining -= count
                seen.add(cid)
                rows.append({'clip_id': cid, 'audio_path': str(audio), 'reference': reference,
                             'sha256': digest(audio)})
            except (ValueError, TypeError, OSError, EOFError, wave.Error) as exc:
                raise ValueError(f'manifesto linha {number}: inválido ({type(exc).__name__})') from exc
    if not rows:
        raise ValueError('manifesto vazio')
    return rows


def load_config(path):
    config = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(config, dict) or set(config) != {'backends'} or not isinstance(config['backends'], list) or not config['backends']:
        raise ValueError('config requer lista backends não vazia')
    seen = set()
    for backend in config['backends']:
        if not isinstance(backend, dict) or set(backend) != {'id', 'argv'}:
            raise ValueError('backend requer id e argv')
        name, argv = backend['id'], backend['argv']
        if (not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', name)
                or name.lower() in seen or re.fullmatch(r'(?i:con|prn|aux|nul|com[1-9]|lpt[1-9])', name)):
            raise ValueError('id de backend inválido ou duplicado')
        if not isinstance(argv, list) or not argv or any(not isinstance(arg, str) or not arg for arg in argv):
            raise ValueError('argv deve ser lista de textos não vazios')
        seen.add(name.lower())
    return config['backends']


def run(manifest, config, destination, timeout):
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('timeout deve ser positivo e finito')
    rows = load_manifest(manifest.resolve(strict=True))
    backends = load_config(config.resolve(strict=True))
    destination.mkdir()  # Exclusivo; nunca reutiliza nem sobrescreve um run.
    report = {'clips': [{'clip_id': row['clip_id'], 'sha256': row['sha256']} for row in rows],
              'backends': []}
    failed = False
    for backend in backends:
        result = {'id': backend['id'], 'clips': []}
        report['backends'].append(result)
        with (destination / (backend['id'] + '.pairs.jsonl')).open('x', encoding='utf-8', newline='\n') as pairs:
            for row in rows:
                event = {'clip_id': row['clip_id']}
                result['clips'].append(event)
                started = time.monotonic()
                try:
                    if digest(Path(row['audio_path'])) != row['sha256']:
                        raise ValueError('audio_alterado')
                    request = json.dumps({'clip_id': row['clip_id'], 'audio_path': row['audio_path']}, ensure_ascii=False)
                    proc = subprocess.run(backend['argv'], input=request, capture_output=True,
                                          text=True, encoding='utf-8', timeout=timeout, check=False)
                    if proc.returncode != 0:
                        event['exit_code'] = proc.returncode
                        raise ValueError('processo_falhou')
                    try:
                        response = json.loads(proc.stdout)
                    except (json.JSONDecodeError, UnicodeError):
                        raise ValueError('resposta_invalida') from None
                    if not isinstance(response, dict) or not isinstance(response.get('hypothesis'), str):
                        raise ValueError('hipotese_invalida')
                    if 'clip_id' in response and response['clip_id'] != row['clip_id']:
                        raise ValueError('clip_id_divergente')
                    for field in ('model_id', 'provider'):
                        if field in response:
                            value = response[field]
                            if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9._:/@+\-]{1,160}', value):
                                raise ValueError('proveniencia_invalida')
                            event[field] = value
                    pairs.write(json.dumps({'clip_id': row['clip_id'], 'reference': row['reference'],
                                            'hypothesis': response['hypothesis']}, ensure_ascii=False) + '\n')
                    event['status'] = 'ok'
                except subprocess.TimeoutExpired:
                    event.update(status='erro', motivo='timeout')
                    failed = True
                except (ValueError, OSError, UnicodeError) as exc:
                    reason = str(exc) if isinstance(exc, ValueError) and str(exc) in {
                        'audio_alterado', 'processo_falhou', 'resposta_invalida', 'hipotese_invalida',
                        'clip_id_divergente', 'proveniencia_invalida'} else 'erro_execucao'
                    event.update(status='erro', motivo=reason)
                    failed = True
                event['latency_seconds'] = round(time.monotonic() - started, 6)
    for result in report['backends']:
        result['successes'] = sum(event['status'] == 'ok' for event in result['clips'])
        result['eligible'] = len(rows)
        result['coverage'] = result['successes'] / len(rows)
    report['paired_complete'] = all(result['successes'] == len(rows) for result in report['backends'])
    with (destination / 'report.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    return 1 if failed else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifesto', type=Path)
    parser.add_argument('config', type=Path)
    parser.add_argument('destino', type=Path)
    parser.add_argument('--timeout', type=float, default=60.0)
    args = parser.parse_args()
    try:
        return run(args.manifesto, args.config, args.destino, args.timeout)
    except (ValueError, OSError, UnicodeError) as exc:
        parser.exit(2, f'erro: {exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
