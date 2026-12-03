#!/usr/bin/env python3
"""Aplica máscaras de intervalos observados por VAD a WAVs PCM16/16 kHz mono.

Uso:
  python -B make-asr-vad-masked.py MANIFEST.jsonl OBSERVATIONS.jsonl DESTINO_NOVO

A fala dentro dos intervalos é preservada; amostras fora deles viram zero.
O manifesto resultante conserva clip_id e reference e pode ser lido pelo runner.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import wave

RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def read_jsonl(path, description):
    rows = []
    try:
        with path.open(encoding="utf-8-sig") as stream:
            for line_no, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{description}, linha {line_no}: JSON inválido") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"{description}, linha {line_no}: cada linha deve ser objeto JSON")
                rows.append((line_no, row))
    except OSError as exc:
        raise ValueError(f"não foi possível ler {description}") from exc
    if not rows:
        raise ValueError(f"{description} vazio")
    return rows


def load_inputs(manifest_path, observations_path):
    manifest_rows = read_jsonl(manifest_path, "manifesto runner")
    observations = read_jsonl(observations_path, "observações VAD")
    samples = {}
    seen = set()
    base = manifest_path.resolve().parent
    for line_no, row in manifest_rows:
        if set(row) != {"clip_id", "audio_path", "reference"}:
            raise ValueError(f"manifesto linha {line_no}: campos esperados clip_id, audio_path, reference")
        clip_id, audio_path, reference = row["clip_id"], row["audio_path"], row["reference"]
        if not isinstance(clip_id, str) or not clip_id.strip() or clip_id in seen:
            raise ValueError(f"manifesto linha {line_no}: clip_id vazio ou duplicado")
        if not isinstance(audio_path, str) or not audio_path.strip() or not isinstance(reference, str):
            raise ValueError(f"manifesto linha {line_no}: audio_path ou reference inválido")
        source = Path(audio_path)
        if not source.is_absolute():
            source = base / source
        try:
            source = source.resolve(strict=True)
            original = source.read_bytes()
            with wave.open(str(source), "rb") as wav:
                params = wav.getparams()
                if (params.nchannels, params.sampwidth, params.framerate) != (CHANNELS, SAMPLE_WIDTH, RATE):
                    raise ValueError("WAV deve ser mono, PCM16, 16 kHz")
                frames = wav.getnframes()
                pcm = wav.readframes(frames)
                if frames <= 0 or len(pcm) != frames * SAMPLE_WIDTH:
                    raise ValueError("WAV truncado ou vazio")
                if len(original) < 44:
                    raise ValueError("WAV incompleto")
                # A releitura valida que o arquivo não mudou enquanto era carregado.
                if source.read_bytes() != original:
                    raise ValueError("arquivo de origem mudou durante a leitura")
        except (OSError, EOFError, wave.Error) as exc:
            raise ValueError(f"manifesto linha {line_no}: WAV ausente ou inválido") from exc
        seen.add(clip_id)
        samples[clip_id] = {
            "clip_id": clip_id,
            "audio_path": str(source),
            "reference": reference,
            "source_sha256": sha256_bytes(original),
            "source_bytes": original,
            "pcm": pcm,
            "frames": frames,
            "duration_seconds": frames / RATE,
        }

    obs_by_id = {}
    for line_no, row in observations:
        clip_id = row.get("clip_id")
        if not isinstance(clip_id, str) or not clip_id.strip() or clip_id in obs_by_id:
            raise ValueError(f"observações linha {line_no}: clip_id vazio ou duplicado")
        if "intervals" not in row or not isinstance(row["intervals"], list):
            raise ValueError(f"observações linha {line_no}: intervals deve ser uma lista")
        if clip_id not in samples:
            raise ValueError(f"observações linha {line_no}: clip_id não está no manifesto")
        frame_count = samples[clip_id]["frames"]
        duration_ms = frame_count * 1000 / RATE
        parsed = []
        for interval_no, interval in enumerate(row["intervals"], 1):
            if not isinstance(interval, dict) or "start_ms" not in interval or "end_ms" not in interval:
                raise ValueError(f"observações linha {line_no}, intervalo {interval_no}: requer start_ms e end_ms")
            start_ms, end_ms = interval["start_ms"], interval["end_ms"]
            if (isinstance(start_ms, bool) or not isinstance(start_ms, (int, float))
                    or isinstance(end_ms, bool) or not isinstance(end_ms, (int, float))
                    or not math.isfinite(start_ms) or not math.isfinite(end_ms)):
                raise ValueError(f"observações linha {line_no}, intervalo {interval_no}: limites devem ser finitos")
            if start_ms < 0 or end_ms <= start_ms or end_ms > duration_ms:
                raise ValueError(f"observações linha {line_no}, intervalo {interval_no}: limite fora da duração")
            # Intervalo semiaberto em amostras; inclui qualquer amostra tocada pelo intervalo ms.
            start_sample = max(0, math.floor(start_ms * RATE / 1000))
            end_sample = min(frame_count, math.ceil(end_ms * RATE / 1000))
            if end_sample <= start_sample:
                raise ValueError(f"observações linha {line_no}, intervalo {interval_no}: vazio em amostras")
            parsed.append({
                "start_ms": start_ms,
                "end_ms": end_ms,
                "start_sample": start_sample,
                "end_sample": end_sample,
            })
        # Ordena e une sobreposições/contatos para não contar amostras duas vezes.
        parsed.sort(key=lambda x: (x["start_sample"], x["end_sample"]))
        merged = []
        for item in parsed:
            if merged and item["start_sample"] <= merged[-1]["end_sample"]:
                merged[-1]["end_sample"] = max(merged[-1]["end_sample"], item["end_sample"])
                merged[-1]["end_ms"] = max(merged[-1]["end_ms"], item["end_ms"])
            else:
                merged.append(dict(item))
        obs_by_id[clip_id] = {"intervals": row["intervals"], "merged": merged}

    missing = sorted(set(samples) - set(obs_by_id))
    if missing:
        raise ValueError("faltam observações para clip_id: " + ", ".join(missing))
    if len(obs_by_id) != len(samples):
        raise ValueError("quantidade de observações diverge do manifesto")
    return [samples[row[1]["clip_id"]] for row in manifest_rows], obs_by_id, manifest_path, observations_path


def make_masked(records, obs_by_id):
    outputs = []
    for record in records:
        keep = obs_by_id[record["clip_id"]]["merged"]
        masked = bytearray(record["pcm"])
        retained_samples = 0
        cursor = 0
        for interval in keep:
            start = interval["start_sample"]
            end = interval["end_sample"]
            if start > cursor:
                masked[cursor * SAMPLE_WIDTH:start * SAMPLE_WIDTH] = b"\0" * ((start - cursor) * SAMPLE_WIDTH)
            retained_samples += end - start
            cursor = end
        if cursor < record["frames"]:
            masked[cursor * SAMPLE_WIDTH:] = b"\0" * ((record["frames"] - cursor) * SAMPLE_WIDTH)
        outputs.append({
            "clip_id": record["clip_id"],
            "reference": record["reference"],
            "source_sha256": record["source_sha256"],
            "source_bytes": record["source_bytes"],
            "pcm": bytes(masked),
            "frames": record["frames"],
            "source_duration_seconds": record["duration_seconds"],
            "retained_samples": retained_samples,
            "coverage": retained_samples / record["frames"],
            "intervals": obs_by_id[record["clip_id"]]["intervals"],
            "merged_intervals": keep,
        })
    return outputs


def verify_samples(records, outputs):
    """Confere frame a frame: voz dentro dos intervalos, zero fora e duração igual."""
    if len(records) != len(outputs):
        raise ValueError("quantidade de entradas e saídas diverge")
    for record, output in zip(records, outputs):
        if record["clip_id"] != output["clip_id"] or len(record["pcm"]) != len(output["pcm"]):
            raise ValueError(f"identidade ou duração mudou para {record['clip_id']}")
        keep = output["merged_intervals"]
        interval_index = 0
        for sample_index in range(record["frames"]):
            while interval_index < len(keep) and sample_index >= keep[interval_index]["end_sample"]:
                interval_index += 1
            retained = (interval_index < len(keep)
                        and keep[interval_index]["start_sample"] <= sample_index < keep[interval_index]["end_sample"])
            offset = sample_index * SAMPLE_WIDTH
            original_sample = record["pcm"][offset:offset + SAMPLE_WIDTH]
            masked_sample = output["pcm"][offset:offset + SAMPLE_WIDTH]
            if retained and masked_sample != original_sample:
                raise ValueError(f"amostra retida divergente em {record['clip_id']}:{sample_index}")
            if not retained and masked_sample != b"\0\0":
                raise ValueError(f"amostra fora de intervalo não zerada em {record['clip_id']}:{sample_index}")


def write_wav(path, pcm):
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(CHANNELS)
        wav.setsampwidth(SAMPLE_WIDTH)
        wav.setframerate(RATE)
        wav.writeframes(pcm)


def write_outputs(destination, records, outputs, manifest_path, observations_path):
    destination.mkdir(parents=True, exist_ok=False)
    manifest_lines = []
    metadata_lines = []
    filename_ids = set()
    for record, output in zip(records, outputs):
        file_token = hashlib.sha256(output["clip_id"].encode("utf-8")).hexdigest()[:24]
        if file_token in filename_ids:
            raise ValueError("colisão de nomes derivados de clip_id")
        filename_ids.add(file_token)
        filename = "masked-" + file_token + ".wav"
        target = destination / filename
        write_wav(target, output["pcm"])
        with wave.open(str(target), "rb") as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()) != (
                    CHANNELS, SAMPLE_WIDTH, RATE, output["frames"]):
                raise ValueError(f"WAV de saída inválido para {output['clip_id']}")
            restored = wav.readframes(wav.getnframes())
            if len(restored) != output["frames"] * SAMPLE_WIDTH or restored != output["pcm"]:
                raise ValueError(f"PCM de saída divergente para {output['clip_id']}")
        # Confirma que os dados de origem ainda têm o hash usado para gerar a máscara.
        source_path = Path(record["audio_path"])
        if sha256_bytes(source_path.read_bytes()) != output["source_sha256"]:
            raise ValueError(f"SHA-256 de entrada mudou para {output['clip_id']}")
        masked_sha = sha256_bytes(target.read_bytes())
        manifest_lines.append({
            "clip_id": output["clip_id"],
            "audio_path": str(target.resolve()),
            "reference": output["reference"],
        })
        metadata_lines.append({
            "clip_id": output["clip_id"],
            "sample_id": output["clip_id"],
            "source_sha256": output["source_sha256"],
            "masked_sha256": masked_sha,
            "sample_rate_hz": RATE,
            "channels": CHANNELS,
            "sample_format": "PCM signed 16-bit little-endian",
            "duration_source_seconds": output["source_duration_seconds"],
            "duration_masked_seconds": output["frames"] / RATE,
            "duration_retained_seconds": output["retained_samples"] / RATE,
            "duration_retained_ms": output["retained_samples"] * 1000 / RATE,
            "total_samples": output["frames"],
            "retained_samples": output["retained_samples"],
            "coverage": output["coverage"],
            "observed_intervals": output["intervals"],
            "merged_intervals_samples": output["merged_intervals"],
        })
    manifest_text = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in manifest_lines)
    metadata_text = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in metadata_lines)
    (destination / "manifest.jsonl").write_text(manifest_text, encoding="utf-8")
    (destination / "metadata.jsonl").write_text(metadata_text, encoding="utf-8")
    provenance = {
        "schema_version": 1,
        "operation": "vad_interval_mask",
        "sample_rate_hz": RATE,
        "channels": CHANNELS,
        "sample_format": "PCM signed 16-bit little-endian",
        "interval_convention": "half-open [start_sample, end_sample); ms boundaries converted with floor(start), ceil(end)",
        "source_manifest_sha256": sha256_bytes(manifest_path.read_bytes()),
        "observations_sha256": sha256_bytes(observations_path.read_bytes()),
        "files": len(manifest_lines),
        "manifest": "manifest.jsonl",
        "metadata": "metadata.jsonl",
    }
    (destination / "run-metadata.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="manifesto runner com clip_id/audio_path/reference")
    parser.add_argument("observations", type=Path, help="JSONL com clip_id e intervals [{start_ms,end_ms}]")
    parser.add_argument("destination", type=Path, help="diretório novo; sugestão: target/uv2-runs/asr-vad-masked-<id>")
    args = parser.parse_args()
    manifest_path = args.manifest.resolve(strict=True)
    observations_path = args.observations.resolve(strict=True)
    records, observations, manifest_path, observations_path = load_inputs(manifest_path, observations_path)
    outputs = make_masked(records, observations)
    verify_samples(records, outputs)
    write_outputs(args.destination.resolve(), records, outputs, manifest_path, observations_path)
    print(f"Fixtures mascaradas em {args.destination.resolve()}")


if __name__ == "__main__":
    main()
