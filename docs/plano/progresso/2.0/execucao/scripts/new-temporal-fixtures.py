#!/usr/bin/env python3
"""Cria um corpus WAV sintético com intervalos conhecidos, sem dados externos."""
import argparse
import json
import math
import struct
import wave
from pathlib import Path

RATE = 16000
DURATION = 3
# Intervalos semiabertos [início, fim), em amostras exatas.
CASES = [
    ("silencio", []),
    ("tom", [("tom_440hz", 0.5, 2.5, 440)]),
    ("pulsos", [("pulso_880hz", 0.5, 0.75, 880), ("pulso_880hz", 1.5, 1.75, 880)]),
    ("sequenciais", [("tom_440hz", 0.5, 1.0, 440), ("tom_880hz", 1.0, 1.5, 880)]),
    ("simultaneos", [("tom_440hz", 0.5, 1.5, 440), ("tom_880hz", 0.5, 1.5, 880)]),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("saida", type=Path, help="diretório novo que será criado; não pode existir")
    args = parser.parse_args()
    # mkdir exclusivo protege inclusive diretórios existentes vazios.
    args.saida.mkdir(parents=False, exist_ok=False)
    records = []
    for name, events in CASES:
        filename = name + ".wav"
        labels = []
        for label, start, end, frequency in events:
            labels.append({"label": label, "start_sample": int(start * RATE),
                           "end_sample": int(end * RATE), "start_seconds": start,
                           "end_seconds": end, "frequency_hz": frequency})
        samples = bytearray()
        for i in range(RATE * DURATION):
            value = sum(math.sin(2 * math.pi * event[3] * i / RATE)
                        for event in events if int(event[1] * RATE) <= i < int(event[2] * RATE))
            samples.extend(struct.pack("<h", round(12000 * value)))
        with wave.open(str(args.saida / filename), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(RATE)
            wav.writeframes(samples)
        records.append({"audio": filename, "duration_samples": RATE * DURATION, "events": labels})
    manifest = {"kind": "synthetic", "description": "Áudio sintético gerado por construção; não contém qrels humanos e não avalia qualidade real de busca ou ASR.",
                "sample_rate_hz": RATE, "channels": 1, "sample_format": "PCM signed 16-bit little-endian",
                "interval_convention": "half-open [start_sample, end_sample)", "files": records}
    (args.saida / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.saida / "README.txt").write_text(
        "Corpus sintético para testes temporais. Consulte manifest.json para eventos e intervalos semiabertos em amostras.\n"
        "Não representa dados reais, qrels humanos, qualidade de busca ou ASR.\n", encoding="utf-8")
    print(f"Corpus sintético criado em {args.saida}")


if __name__ == "__main__":
    main()
