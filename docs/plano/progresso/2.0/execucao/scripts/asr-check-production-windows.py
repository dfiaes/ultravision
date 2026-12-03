#!/usr/bin/env python3
"""Diagnóstico exploratório de janelas de produção; não executa ASR."""
import argparse
import json
from pathlib import Path


def windows(intervals, frames, rate):
    # extract_speech_snippets em crates/uv-app/src/service/mod.rs
    chunks = []
    previous = -1
    for segment in intervals:
        start, end = segment['start_ms'], segment['end_ms']
        if any(isinstance(v, bool) or not isinstance(v, int) for v in (start, end)):
            raise ValueError('limites VAD devem ser inteiros em milissegundos')
        if start < previous or start < 0 or end <= start or end * rate > frames * 1000:
            raise ValueError('intervalo VAD inválido, fora de ordem ou do áudio')
        previous = start
        s, e = max(start - 250, 0), end + 250
        if chunks and s - chunks[-1][1] <= 1200 and e - chunks[-1][0] <= 25000:
            chunks[-1][1] = max(chunks[-1][1], e)
        else:
            chunks.append([s, e])
    result = []
    for start, end in chunks:
        a = min(max(start * rate // 1000, 0), frames)
        b = min(max(end * rate // 1000, a), frames)
        result.append({'start_ms': start, 'end_ms': end, 'start_sample': a,
                       'end_sample': b, 'processed': b > a + rate // 10,
                       'over_25_seconds': end - start > 25000,
                       'end_clamped_to_audio': end * rate // 1000 > frames})
    return result


def complement(start, end, spans):
    gaps, cursor = [], start
    for a, b in sorted(spans):
        a, b = max(a, start), min(b, end)
        if b <= a:
            continue
        if a > cursor:
            gaps.append([cursor, a])
        cursor = max(cursor, b)
    if cursor < end:
        gaps.append([cursor, end])
    return gaps


def run(manifest, observations):
    if manifest.get('dataset') != 'synthetic_ptbr_sapi':
        raise ValueError('manifesto deve ser a fixture sintética SAPI')
    records, by_id = manifest['files'], {}
    for row in observations:
        ident = row['clip_id']
        if ident in by_id:
            raise ValueError('clip_id duplicado nas observações')
        by_id[ident] = row['intervals']
    if len({r['clip_id'] for r in records}) != len(records) or set(by_id) != {r['clip_id'] for r in records}:
        raise ValueError('IDs do manifesto e das observações divergem')
    results = []
    for record in records:
        rate, frames = record['sample_rate_hz'], record['frames']
        if not isinstance(rate, int) or not isinstance(frames, int) or rate <= 0 or frames <= 0:
            raise ValueError('taxa ou frames inválidos')
        chunks = windows(by_id[record['clip_id']], frames, rate)
        spans = [(c['start_sample'], c['end_sample']) for c in chunks if c['processed']]
        events = []
        for event in record['actual_spoken_events']:
            start, end = event['start_sample'], event['end_sample']
            if not (isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= frames):
                raise ValueError('evento de síntese inválido')
            gaps = complement(start, end, spans)
            uncovered = sum(b - a for a, b in gaps)
            events.append({'event_id': event['event_id'], 'start_sample': start, 'end_sample': end,
                           'covered_samples': end - start - uncovered,
                           'coverage': (end - start - uncovered) / (end - start),
                           'uncovered_samples': gaps})
        results.append({'clip_id': record['clip_id'], 'sample_rate_hz': rate, 'frames': frames,
                        'chunks': chunks, 'uncovered_audio_samples': complement(0, frames, spans),
                        'events': events})
    return {'description': 'Janelas no eixo original; eventos são intervalos de síntese por frase, não timestamps de palavras.',
            'timestamp_note': 'O app soma chunk_start_ms aos timestamps relativos do ASR; nenhum timestamp ASR foi avaliado.',
            'clips': results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('observations', type=Path)
    args = parser.parse_args()
    try:
        manifest = json.loads(args.manifest.read_text(encoding='utf-8-sig'))
        observations = [json.loads(line) for line in args.observations.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
        print(json.dumps(run(manifest, observations), ensure_ascii=False, indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f'Erro: {exc}\n')


if __name__ == '__main__':
    main()
