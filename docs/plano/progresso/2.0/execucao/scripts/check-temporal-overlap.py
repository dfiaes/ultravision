#!/usr/bin/env python3
"""Classifica evidência temporal estruturada de desenvolvimento, sem gerar rótulos."""
import argparse
import json
from pathlib import Path


def integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def classify(row):
    if not isinstance(row, dict):
        raise ValueError('registro deve ser objeto')
    allowed = {'candidate_id', 'start_ms', 'end_ms', 'left', 'right',
               'left_complete', 'right_complete'}
    if set(row) - allowed:
        raise ValueError('campos desconhecidos')
    cid = row.get('candidate_id')
    if not isinstance(cid, str) or not cid.strip():
        raise ValueError('candidate_id deve ser texto não vazio')
    start, end = row.get('start_ms'), row.get('end_ms')
    if not integer(start) or not integer(end) or start < 0 or start >= end:
        raise ValueError('janela inválida')
    sides = []
    complete = []
    for side in ('left', 'right'):
        flag = row.get(side + '_complete', False)
        if not isinstance(flag, bool):
            raise ValueError('cobertura deve ser booleana')
        intervals = row.get(side)
        if intervals is None:
            if side in row or flag:
                raise ValueError('cobertura conflita com evidência ausente')
            sides.append([])
            complete.append(False)
            continue
        if not isinstance(intervals, list):
            raise ValueError('intervalos devem ser array')
        parsed = []
        for item in intervals:
            if not isinstance(item, dict) or set(item) != {'start_ms', 'end_ms'}:
                raise ValueError('intervalo inválido')
            a, b = item['start_ms'], item['end_ms']
            if not integer(a) or not integer(b) or a < 0 or a >= b:
                raise ValueError('limites inválidos')
            parsed.append((a, b))
        if len(set(parsed)) != len(parsed):
            raise ValueError('intervalo duplicado')
        sides.append(parsed)
        complete.append(flag)
    intersections = set()
    for a, b in sides[0]:
        for c, d in sides[1]:
            lo, hi = max(start, a, c), min(end, b, d)
            if lo < hi:
                intersections.add((lo, hi))
    if intersections:
        status, reason = 'overlap', 'intersecao_observada'
    elif all(complete):
        status, reason = 'no_overlap', 'cobertura_completa_sem_intersecao'
    else:
        status, reason = 'abstain', 'evidencia_incompleta'
    return {'candidate_id': cid, 'status': status,
            'intersections': [{'start_ms': a, 'end_ms': b} for a, b in sorted(intersections)],
            'reason': reason}


def run(source, destination):
    results, seen = [], set()
    with Path(source).open(encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            try:
                result = classify(json.loads(line))
                if result['candidate_id'] in seen:
                    raise ValueError('candidate_id duplicado')
                seen.add(result['candidate_id'])
                results.append(result)
            except (ValueError, TypeError) as exc:
                raise ValueError(f'linha {number}: {exc}') from exc
    with Path(destination).open('x', encoding='utf-8', newline='\n') as stream:
        for result in results:
            stream.write(json.dumps(result, ensure_ascii=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_jsonl')
    parser.add_argument('output_jsonl')
    args = parser.parse_args()
    try:
        run(args.input_jsonl, args.output_jsonl)
    except (ValueError, OSError) as exc:
        parser.exit(2, f'erro: {exc}\n')


if __name__ == '__main__':
    main()
