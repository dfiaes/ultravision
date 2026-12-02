#!/usr/bin/env python3
"""Compara um score ASR com pares declarados e silêncios, sem texto.

Uso: compare-asr-conditions.py SCORE.json PARES.json SAIDA.json
PARES contém exatamente {"pairs": [{"clip_id": ..., "control_id": ...,
"condition": ...}], "silence_ids": [...]}.
A preparação deve garantir referências textualmente idênticas para cada par;
contagens iguais de palavras não comprovam essa identidade. Nos cortes, o
controle é a fala original e a referência inclui as palavras removidas.
A diferença de deleções é assinada (condição menos controle): o alinhamento
Levenshtein pode mudar com a hipótese, portanto não identifica palavras perdidas.
"""
import argparse
import json
import math
from pathlib import Path


KEYS = ('reference_words', 'hypothesis_words', 'substitutions', 'deletions', 'insertions')


def identifier(value):
    return isinstance(value, str) and bool(value.strip())


def validate_metrics(row):
    if any(type(row.get(k)) is not int or row[k] < 0 for k in KEYS):
        raise ValueError('contagens devem ser inteiros não negativos')
    n, h, s, d, i = (row[k] for k in KEYS)
    if s + d > n or s + i > h or h != n - d + i:
        raise ValueError('contagens de edição inconsistentes')
    expected = (s + d + i) / n if n else None
    actual = row.get('wer')
    if expected is None:
        if actual is not None:
            raise ValueError('WER deve ser nulo sem palavras de referência')
    elif type(actual) not in (int, float) or not math.isfinite(actual) or not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError('WER inconsistente')


def compare(report, manifest):
    if not isinstance(report, dict) or set(report) != {'clips', 'aggregate'} or not isinstance(report['clips'], list):
        raise ValueError('formato de relatório inválido')
    clips = {}
    for row in report['clips']:
        if not isinstance(row, dict) or set(row) != {'clip_id', 'wer', *KEYS} or not identifier(row['clip_id']) or row['clip_id'] in clips:
            raise ValueError('clip inválido ou duplicado')
        validate_metrics(row)
        clips[row['clip_id']] = row
    aggregate = report['aggregate']
    if not isinstance(aggregate, dict) or set(aggregate) != {'clips', 'wer', *KEYS} or type(aggregate['clips']) is not int or aggregate['clips'] != len(clips):
        raise ValueError('agregado inválido')
    validate_metrics(aggregate)
    if any(aggregate[k] != sum(row[k] for row in clips.values()) for k in KEYS):
        raise ValueError('agregado diverge dos clips')
    if not isinstance(manifest, dict) or set(manifest) != {'pairs', 'silence_ids'} or not isinstance(manifest['pairs'], list) or not isinstance(manifest['silence_ids'], list):
        raise ValueError('formato de pares inválido')
    pairs, seen, used, conditions = [], set(), set(), {}
    for pair in manifest['pairs']:
        if not isinstance(pair, dict) or set(pair) != {'clip_id', 'control_id', 'condition'} or not all(identifier(pair[k]) for k in pair):
            raise ValueError('par inválido')
        cid, control, condition = pair['clip_id'], pair['control_id'], pair['condition']
        if cid == control or cid not in clips or control not in clips or cid in seen:
            raise ValueError('IDs de par inválidos, ausentes ou repetidos')
        seen.add(cid)
        used.update((cid, control))
        row, base = clips[cid], clips[control]
        if row['reference_words'] == 0 or row['reference_words'] != base['reference_words']:
            raise ValueError('par requer denominadores de referência iguais e positivos')
        delta = row['deletions'] - base['deletions']
        pairs.append({**pair, 'reference_words': row['reference_words'], 'control_wer': base['wer'],
                      'condition_wer': row['wer'], 'wer_delta': row['wer'] - base['wer'],
                      'control_deletions': base['deletions'], 'condition_deletions': row['deletions'],
                      'deletions_delta': delta})
        group = conditions.setdefault(condition, {'pairs': 0, 'reference_words': 0, 'control_errors': 0,
                                                  'condition_errors': 0, 'deletions_delta': 0})
        group['pairs'] += 1
        group['reference_words'] += row['reference_words']
        group['control_errors'] += sum(base[k] for k in ('substitutions', 'deletions', 'insertions'))
        group['condition_errors'] += sum(row[k] for k in ('substitutions', 'deletions', 'insertions'))
        group['deletions_delta'] += delta
    if seen & {p['control_id'] for p in manifest['pairs']}:
        raise ValueError('controle não pode ser também condição')
    silence = []
    for cid in manifest['silence_ids']:
        if not identifier(cid) or cid not in clips or cid in used:
            raise ValueError('ID de silêncio inválido, ausente ou repetido')
        used.add(cid)
        row = clips[cid]
        if row['reference_words'] != 0:
            raise ValueError('silêncio requer referência vazia')
        silence.append({'clip_id': cid, 'insertions': row['insertions']})
    if used != set(clips):
        raise ValueError('relatório contém IDs não declarados')
    for group in conditions.values():
        n = group['reference_words']
        group['control_wer'] = group['control_errors'] / n
        group['condition_wer'] = group['condition_errors'] / n
        group['wer_delta'] = group['condition_wer'] - group['control_wer']
    return {'pairs': pairs, 'conditions': conditions, 'silence': silence,
            'silence_totals': {'clips': len(silence), 'insertions': sum(x['insertions'] for x in silence)}}


def run(score_path, manifest_path, output_path):
    with Path(score_path).open(encoding='utf-8') as stream:
        report = json.load(stream)
    with Path(manifest_path).open(encoding='utf-8') as stream:
        manifest = json.load(stream)
    result = compare(report, manifest)
    with Path(output_path).open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('score_json')
    parser.add_argument('pairs_json')
    parser.add_argument('output_json')
    args = parser.parse_args()
    try:
        run(args.score_json, args.pairs_json, args.output_json)
    except (ValueError, OSError, UnicodeError) as exc:
        parser.exit(2, f'erro: {exc}\n')


if __name__ == '__main__':
    main()
