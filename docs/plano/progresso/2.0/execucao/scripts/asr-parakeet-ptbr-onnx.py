#!/usr/bin/env python3
"""Adapter experimental isolado Parakeet pt-BR ONNX para run-asr-paired.py.

Requer modelo já presente em --model-dir e onnx-asr instalado no ambiente ativo.
Nunca resolve nomes do Hub. Provider é obrigatório e validado antes/depois da inferência.
"""
import argparse
import json
import sys
import wave
from pathlib import Path

MODEL_TYPE = "nemo-conformer-tdt"
MODEL_ID = "alefiury/parakeet-tdt-v3-ptBR-30s-onnx"
MAX_AUDIO_SECONDS = 30.0


class AdapterError(ValueError):
    """Falha de contrato local; mensagem adequada para stderr."""


def validate_request(payload):
    if not isinstance(payload, dict) or set(payload) != {"clip_id", "audio_path"}:
        raise AdapterError("esperados exatamente clip_id e audio_path")
    clip_id = payload["clip_id"]
    audio_path = payload["audio_path"]
    if not isinstance(clip_id, str) or not clip_id.strip():
        raise AdapterError("clip_id deve ser texto não vazio")
    if not isinstance(audio_path, str) or not audio_path.strip():
        raise AdapterError("audio_path deve ser texto não vazio")
    path = Path(audio_path).resolve(strict=True)
    if not path.is_file() or path.suffix.lower() != ".wav":
        raise AdapterError("audio_path deve apontar para arquivo WAV existente")
    try:
        with wave.open(str(path), "rb") as wav:
            if wav.getnchannels() < 1 or wav.getframerate() < 1 or wav.getnframes() < 1:
                raise AdapterError("WAV vazio ou inválido")
            if wav.getnframes() / wav.getframerate() > MAX_AUDIO_SECONDS:
                raise AdapterError("WAV excede janela suportada de 30 segundos; não há VAD neste adapter")
    except (wave.Error, EOFError) as exc:
        raise AdapterError("WAV inválido ou truncado") from exc
    return clip_id, path


def _model_sessions(model):
    """Retorna as duas sessões ONNX usadas pelo decoder TDT NeMo."""
    asr = getattr(model, "asr", None)
    if asr is None:
        raise AdapterError("onnx-asr não expôs o objeto ASR esperado")
    sessions = [getattr(asr, name, None) for name in ("_encoder", "_decoder_joint")]
    if any(session is None for session in sessions):
        raise AdapterError("sessões encoder/decoder_joint TDT não puderam ser verificadas")
    return sessions


def _verify_provider(sessions, provider):
    # Confirma provider primário reportado pelas sessões e desativa fallback de sessão.
    # Isso não prova que cada nó foi executado nesse provider: ORT pode particionar ops.
    for session in sessions:
        get_providers = getattr(session, "get_providers", None)
        disable_fallback = getattr(session, "disable_fallback", None)
        if not callable(get_providers) or not callable(disable_fallback):
            raise AdapterError("sessão ONNX não permite verificar provider e desativar fallback")
        active = get_providers()
        if not active or active[0] != provider:
            raise AdapterError(f"provider efetivo diverge do solicitado: {active!r}")
        disable_fallback()


def _required_model_files(directory, quantization):
    required = ["nemo128.onnx", "vocab.txt", "config.json"]
    if quantization == "int8":
        required.extend(("encoder-model.int8.onnx", "decoder_joint-model.int8.onnx"))
    else:
        required.extend(("encoder-model.onnx", "encoder-model.onnx.data", "decoder_joint-model.onnx"))
    missing = [name for name in required if not (directory / name).is_file()]
    if missing:
        raise AdapterError(f"arquivos de modelo local ausentes para {quantization}: {', '.join(missing)}")


def transcribe(payload, model_dir, provider, quantization="fp32", *, onnx_asr_module=None, ort_module=None):
    clip_id, audio_path = validate_request(payload)
    directory = Path(model_dir).resolve(strict=True)
    if not directory.is_dir():
        raise AdapterError("--model-dir deve ser um diretório local existente")
    if quantization not in ("fp32", "int8"):
        raise AdapterError("quantization deve ser fp32 ou int8")
    _required_model_files(directory, quantization)
    if provider not in ("CPUExecutionProvider", "CUDAExecutionProvider"):
        raise AdapterError("provider deve ser CPUExecutionProvider ou CUDAExecutionProvider")

    if ort_module is None:
        try:
            import onnxruntime as ort_module
        except ImportError as exc:
            raise AdapterError("onnxruntime não está instalado no ambiente ativo") from exc
    available = ort_module.get_available_providers()
    if provider not in available:
        raise AdapterError(f"provider solicitado indisponível: {provider}")

    if onnx_asr_module is None:
        try:
            import onnx_asr as onnx_asr_module
        except ImportError as exc:
            raise AdapterError("onnx-asr não está instalado no ambiente ativo") from exc

    # model_type e path local são intencionais: não passe ID de Hub nem permita download.
    try:
        load_options = {"providers": [provider]}
        if quantization == "int8":
            load_options["quantization"] = "int8"
        model = onnx_asr_module.load_model(MODEL_TYPE, str(directory), **load_options)
        sessions = _model_sessions(model)
        _verify_provider(sessions, provider)
        hypothesis = model.recognize(str(audio_path))
        _verify_provider(sessions, provider)
    except AdapterError:
        raise
    except Exception as exc:
        raise AdapterError(f"falha na carga/inferência local: {type(exc).__name__}") from exc

    if not isinstance(hypothesis, str):
        raise AdapterError("onnx-asr retornou tipo de hipótese inesperado")
    return {
        "clip_id": clip_id,
        "hypothesis": hypothesis,
        "model_id": MODEL_ID,
        "quantization": quantization,
        "provider": provider,
        "provider_scope": "provider primário das sessões encoder/decoder_joint; não comprova placement de cada nó ONNX",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path,
                        help="pasta local já existente com export onnx-asr; nenhum download é feito")
    parser.add_argument("--provider", required=True,
                        choices=("CPUExecutionProvider", "CUDAExecutionProvider"))
    parser.add_argument("--quantization", choices=("fp32", "int8"), default="fp32",
                        help="precisão ONNX; a pasta selecionada deve conter os arquivos dessa variante")
    args = parser.parse_args()
    try:
        sys.stdin.reconfigure(encoding="utf-8", errors="strict")
        sys.stdout.reconfigure(encoding="utf-8", errors="strict")
        payload = json.load(sys.stdin)
        response = transcribe(payload, args.model_dir, args.provider, args.quantization)
        json.dump(response, sys.stdout, ensure_ascii=False, separators=(",", ":"))
        sys.stdout.write("\n")
    except (AdapterError, OSError, UnicodeError, json.JSONDecodeError) as exc:
        print(f"erro: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
