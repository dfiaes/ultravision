#!/usr/bin/env python3
"""Observa tons do fixture sintético PCM, não classifica sons reais.

Janelas de 10 ms; intervalos são aproximações semiabertas, não limites exatos
quando a mudança ocorre dentro de uma janela. Frequências: 440 e 880 Hz.
"""
import argparse
import json
import math
import struct
import sys
import wave
from pathlib import Path


def intervals(flags, step):
    result = []
    start = None
    for i, active in enumerate(flags + [False]):
        if active and start is None:
            start = i * step
        if not active and start is not None:
            result.append([start, i * step])
            start = None
    return result


def observe(path):
    with wave.open(str(path), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getcomptype()) != (1, 2, 16000, "NONE"):
            raise ValueError("Esperado PCM mono 16 bits, 16000 Hz do fixture sintético")
        frames = wav.getnframes()
        if not frames or frames % 160:
            raise ValueError("Duração deve conter janelas completas de 10 ms")
        data = wav.readframes(frames)
        if len(data) != frames * 2:
            raise ValueError("WAV truncado")
    samples = struct.unpack(f"<{frames}h", data)
    flags = {440: [], 880: []}
    silence = []
    for offset in range(0, frames, 160):
        window = samples[offset:offset + 160]
        silence.append(all(value == 0 for value in window))
        for frequency in flags:
            real = sum(value * math.cos(2 * math.pi * frequency * i / 16000) for i, value in enumerate(window))
            imag = sum(value * math.sin(2 * math.pi * frequency * i / 16000) for i, value in enumerate(window))
            flags[frequency].append(2 * math.hypot(real, imag) / 160 >= 3000)
    both = [a and b for a, b in zip(flags[440], flags[880])]
    # Segmentos em ordem temporal mostram sequências e sobreposição sem inferir causa.
    segments = []
    states = list(zip(flags[440], flags[880], silence))
    begin = 0
    for i in range(1, len(states) + 1):
        if i == len(states) or states[i] != states[begin]:
            a, b, quiet = states[begin]
            segments.append({"start_ms": begin * 10, "end_ms": i * 10,
                             "tons_hz": [f for f, active in ((440, a), (880, b)) if active],
                             "silencio_exato": quiet})
            begin = i
    return {"resolucao_ms": 10, "convencao": "intervalos semiabertos; limites estimados por janela",
            "duracao_ms": frames // 16, "tons_ms": {str(f): intervals(flags[f], 10) for f in flags},
            "silencio_exato_ms": intervals(silence, 10), "simultaneidade_ms": intervals(both, 10),
            "sequencia": segments}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--wav", type=Path, required=True)
    parser.add_argument("--query", required=True)
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--output", type=Path, required=True, help="JSONL novo")
    args = parser.parse_args()
    try:
        if not args.query.strip() or len(args.query) > 10000 or not args.candidate_id.strip() or len(args.candidate_id) > 1024:
            raise ValueError("Consulta ou candidate_id inválido")
        result = observe(args.wav)
        packet = "Observação de sinal do fixture sintético, não classificador de sons reais: " + json.dumps(result, ensure_ascii=False)
        if len(packet) > 50000:
            raise ValueError("Pacote excede limite do driver")
        row = dict(candidate_id=args.candidate_id, split="dev", query=args.query, evidence_packet=packet)
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    except (OSError, ValueError, wave.Error) as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
