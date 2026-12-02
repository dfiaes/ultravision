#!/usr/bin/env python3
"""Amostra a triagem para revisão humana, sem copiar evidências ou transcrições.

Estratos: aceitos por grade e casos de revisão por reason. A classe do
candidato não é usada. Revise cada intervalo independentemente; aceitos são
pré-rótulos, não gold. A mídia é apenas o identificador informado na triagem.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"JSON inválido em {path.name}:{number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Objeto esperado em {path.name}:{number}")
            yield row


def required_text(row, key):
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Campo {key} inválido")
    return value


def sample(args):
    strata = {}
    seen = set()
    for status in ("accepted", "review"):
        for row in read_rows(args.triage / (status + ".jsonl")):
            candidate = row.get("candidate")
            if not isinstance(candidate, dict):
                raise ValueError("Candidato inválido")
            cid = required_text(candidate, "candidate_id")
            if cid in seen:
                raise ValueError("candidate_id duplicado")
            seen.add(cid)
            query = required_text(candidate, "query_id")
            media = required_text(candidate, "media")
            start, end = candidate.get("start_ms"), candidate.get("end_ms")
            if type(start) is not int or type(end) is not int or not 0 <= start < end <= 9223372036854775807:
                raise ValueError("Intervalo inválido")
            if status == "accepted":
                decisions = row.get("decisions")
                if not isinstance(decisions, list) or len(decisions) != 2 or not all(isinstance(d, dict) for d in decisions):
                    raise ValueError("Decisões de aceito inválidas")
                grade = decisions[0].get("grade")
                if type(grade) is not int or grade not in range(4) or type(decisions[1].get("grade")) is not int or decisions[1]["grade"] != grade:
                    raise ValueError("Grade de aceito inválida")
                key = (status, str(grade))
                extra = {"grade": grade}
            else:
                reason = required_text(row, "reason")
                if reason not in ("missing_decision", "abstain", "disagreement"):
                    raise ValueError("Reason inválida")
                key = (status, reason)
                extra = {"reason": reason}
            item = {"candidate_id": cid, "query_id": query, "media": media,
                    "start_ms": start, "end_ms": end, "status": status, **extra}
            strata.setdefault(key, []).append(item)
    selected = []
    for key, rows in sorted(strata.items()):
        def rank(row):
            data = json.dumps([args.seed, row["candidate_id"]], ensure_ascii=False, separators=(",", ":"))
            return hashlib.sha256(data.encode("utf-8")).digest(), row["candidate_id"]
        count = min(args.per_stratum, len(rows))
        for row in sorted(rows, key=rank)[:count]:
            selected.append({**row, "stratum_size": len(rows), "sample_size": count})
        print(f"estrato={key[0]}:{key[1]} total={len(rows)} amostra={count}")
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        for row in selected:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--triage", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="Arquivo JSONL novo")
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--per-stratum", type=int, default=2, choices=range(1, 101), metavar="1..100")
    args = parser.parse_args()
    try:
        sample(args)
    except (ValueError, OSError) as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
