#!/usr/bin/env python3
"""Calcula WER experimental para pares de transcrições em JSONL, sem divulgar texto."""
import argparse
import json
from pathlib import Path
import unicodedata


def tokens(text):
    """NFC e casefold; pontuação Unicode separa palavras, sem remover acentos."""
    text = unicodedata.normalize('NFC', text).casefold()
    text = unicodedata.normalize('NFC', text)
    return ''.join(' ' if unicodedata.category(char).startswith('P') else char
                   for char in text).split()


def counts(reference, hypothesis):
    """Levenshtein; no retrocesso empates preferem igualdade, substituição, exclusão, inserção."""
    n, m = len(reference), len(hypothesis)
    distance = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        distance[i][0] = i
    for j in range(m + 1):
        distance[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            distance[i][j] = min(distance[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1]),
                                 distance[i - 1][j] + 1, distance[i][j - 1] + 1)
    substitutions = deletions = insertions = 0
    i, j = n, m
    while i or j:
        if i and j and reference[i - 1] == hypothesis[j - 1] and distance[i][j] == distance[i - 1][j - 1]:
            i -= 1
            j -= 1
        elif i and j and distance[i][j] == distance[i - 1][j - 1] + 1:
            substitutions += 1
            i -= 1
            j -= 1
        elif i and distance[i][j] == distance[i - 1][j] + 1:
            deletions += 1
            i -= 1
        else:
            insertions += 1
            j -= 1
    return substitutions, deletions, insertions


def metrics(reference_words, hypothesis_words, substitutions, deletions, insertions):
    return {'reference_words': reference_words, 'hypothesis_words': hypothesis_words,
            'substitutions': substitutions, 'deletions': deletions, 'insertions': insertions,
            'wer': ((substitutions + deletions + insertions) / reference_words
                    if reference_words else None)}


def run(source, destination):
    results, seen = [], set()
    with Path(source).open(encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or set(row) != {'clip_id', 'reference', 'hypothesis'}:
                    raise ValueError('esperados exatamente clip_id, reference e hypothesis')
                cid = row['clip_id']
                if not isinstance(cid, str) or not cid.strip():
                    raise ValueError('clip_id deve ser texto não vazio')
                if cid in seen:
                    raise ValueError('clip_id duplicado')
                if not isinstance(row['reference'], str) or not isinstance(row['hypothesis'], str):
                    raise ValueError('reference e hypothesis devem ser textos')
                seen.add(cid)
                ref, hyp = tokens(row['reference']), tokens(row['hypothesis'])
                results.append({'clip_id': cid, **metrics(len(ref), len(hyp), *counts(ref, hyp))})
            except (ValueError, TypeError) as exc:
                raise ValueError(f'linha {number}: {exc}') from exc
    keys = ('reference_words', 'hypothesis_words', 'substitutions', 'deletions', 'insertions')
    totals = [sum(row[key] for row in results) for key in keys]
    output = {'clips': results, 'aggregate': {'clips': len(results), **metrics(*totals)}}
    with Path(destination).open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(output, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_jsonl')
    parser.add_argument('output_json')
    args = parser.parse_args()
    try:
        run(args.input_jsonl, args.output_json)
    except (ValueError, OSError, UnicodeError) as exc:
        parser.exit(2, f'erro: {exc}\n')


if __name__ == '__main__':
    main()
