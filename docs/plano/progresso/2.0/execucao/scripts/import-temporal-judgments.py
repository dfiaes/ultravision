#!/usr/bin/env python3
"""Importa decisões locais em uma fila de triagem; não produz gold."""
import argparse
import json
import sys
from pathlib import Path


def read_jsonl(path):
    rows = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"JSON inválido em {path.name}:{number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Objeto esperado em {path.name}:{number}")
            rows.append(row)
    return rows


def string(row, key, limit=1024):
    value = row.get(key)
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f"Campo {key} deve ser texto não vazio de até {limit} caracteres")
    return value


def run(args):
    judges = args.judge_id
    if len(judges) != 2 or any(not j.strip() or j != j.strip() for j in judges) or judges[0] == judges[1]:
        raise ValueError("Declare exatamente dois --judge-id distintos e não vazios")
    candidates = {}
    intervals = set()
    for row in read_jsonl(args.candidates):
        cid = string(row, "candidate_id")
        if cid in candidates:
            raise ValueError("candidate_id duplicado")
        string(row, "query_id")
        string(row, "media")
        if row.get("split") != "dev":
            raise ValueError("Somente split dev explícito é permitido")
        start, end = row.get("start_ms"), row.get("end_ms")
        if type(start) is not int or type(end) is not int or not (0 <= start < end <= 9223372036854775807):
            raise ValueError("Intervalo inválido")
        interval = (row["query_id"], row["media"], start, end)
        if interval in intervals:
            raise ValueError("Intervalo duplicado para consulta e mídia")
        intervals.add(interval)
        candidates[cid] = row
    decisions = {}
    for row in read_jsonl(args.decisions):
        cid, judge = string(row, "candidate_id"), string(row, "judge_id")
        if cid not in candidates or judge not in judges:
            raise ValueError("candidate_id ou judge_id desconhecido")
        key = (cid, judge)
        if key in decisions:
            raise ValueError("Decisão duplicada")
        string(row, "model_revision")
        grade = row.get("grade")
        if not (grade == "abstain" or (type(grade) is int and 0 <= grade <= 3)):
            raise ValueError("grade deve ser inteiro 0–3 ou abstain")
        # Evidence is required even for abstentions: it records the reason.
        string(row, "evidence", 500)
        decisions[key] = row
    moments, review, accepted = [], [], []
    for cid, candidate in candidates.items():
        pair = [decisions.get((cid, judge)) for judge in judges]
        if None in pair:
            reason = "missing_decision"
        elif any(item["grade"] == "abstain" for item in pair):
            reason = "abstain"
        elif pair[0]["grade"] != pair[1]["grade"]:
            reason = "disagreement"
        else:
            moments.append({key: candidate[key] for key in ("query_id", "media", "start_ms", "end_ms")})
            moments[-1].update(grade=pair[0]["grade"], source="ai_prelabel", annotator="ai_prelabel")
            accepted.append({"candidate": candidate, "decisions": pair})
            continue
        review.append({"candidate": candidate, "reason": reason, "decisions": [x for x in pair if x is not None]})
    # Atomic mkdir prevents overwriting even if another process creates the directory.
    args.output.mkdir()
    for name, rows in (("moments.jsonl", moments), ("review.jsonl", review), ("accepted.jsonl", accepted)):
        with (args.output / name).open("x", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"candidatos={len(candidates)} moments={len(moments)} review={len(review)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--judge-id", action="append", required=True, help="Declare duas vezes, uma por juiz")
    parser.add_argument("--output", type=Path, required=True, help="Diretório novo de triagem")
    args = parser.parse_args()
    try:
        run(args)
    except (ValueError, OSError) as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
