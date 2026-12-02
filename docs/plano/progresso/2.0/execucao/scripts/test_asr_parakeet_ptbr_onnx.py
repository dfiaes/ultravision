import importlib.util
import tempfile
import unittest
import wave
from pathlib import Path

SCRIPT = Path(__file__).with_name('asr-parakeet-ptbr-onnx.py')
spec = importlib.util.spec_from_file_location('asr_parakeet_ptbr_onnx', SCRIPT)
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)


class FakeSession:
    def __init__(self, providers):
        self.providers = providers
        self.fallback_disabled = False

    def get_providers(self):
        return self.providers

    def disable_fallback(self):
        self.fallback_disabled = True


class FakeAsr:
    def __init__(self, provider):
        self._encoder = FakeSession([provider])
        self._decoder_joint = FakeSession([provider])


class FakeModel:
    def __init__(self, provider, result='fala reconhecida'):
        self.asr = FakeAsr(provider)
        self.result = result
        self.input_path = None

    def recognize(self, path):
        self.input_path = path
        return self.result


class FakeOnnxAsr:
    def __init__(self, model):
        self.model = model
        self.calls = []

    def load_model(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.model


class FakeOrt:
    @staticmethod
    def get_available_providers():
        return ['CPUExecutionProvider', 'CUDAExecutionProvider']


class CpuOnlyOrt:
    @staticmethod
    def get_available_providers():
        return ['CPUExecutionProvider']


def make_wav(path, seconds=1):
    with wave.open(str(path), 'wb') as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b'\x00\x00' * 16000 * seconds)


class ParakeetAdapterTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.model_dir = root / 'local-model'
        self.model_dir.mkdir()
        for name in ('nemo128.onnx', 'vocab.txt', 'config.json', 'encoder-model.onnx',
                     'encoder-model.onnx.data', 'decoder_joint-model.onnx',
                     'encoder-model.int8.onnx', 'decoder_joint-model.int8.onnx'):
            (self.model_dir / name).touch()
        self.audio = root / 'clip.wav'
        make_wav(self.audio)
        self.request = {'clip_id': 'clip-1', 'audio_path': str(self.audio)}

    def tearDown(self):
        self.temp.cleanup()

    def test_local_path_provider_and_output_contract(self):
        model = FakeModel('CPUExecutionProvider')
        onnx = FakeOnnxAsr(model)
        result = adapter.transcribe(self.request, self.model_dir, 'CPUExecutionProvider',
                                    onnx_asr_module=onnx, ort_module=FakeOrt)
        self.assertEqual(result, {
            'clip_id': 'clip-1',
            'hypothesis': 'fala reconhecida',
            'model_id': adapter.MODEL_ID,
            'quantization': 'fp32',
            'provider': 'CPUExecutionProvider',
            'provider_scope': 'provider primário das sessões encoder/decoder_joint; não comprova placement de cada nó ONNX',
        })
        self.assertEqual(onnx.calls, [((adapter.MODEL_TYPE, str(self.model_dir.resolve())),
                                       {'providers': ['CPUExecutionProvider']})])
        self.assertEqual(model.input_path, str(self.audio.resolve()))
        self.assertTrue(model.asr._encoder.fallback_disabled)
        self.assertTrue(model.asr._decoder_joint.fallback_disabled)

    def test_int8_is_forwarded_explicitly(self):
        onnx = FakeOnnxAsr(FakeModel('CPUExecutionProvider'))
        adapter.transcribe(self.request, self.model_dir, 'CPUExecutionProvider', 'int8',
                           onnx_asr_module=onnx, ort_module=FakeOrt)
        self.assertEqual(onnx.calls[0][1], {'providers': ['CPUExecutionProvider'],
                                            'quantization': 'int8'})

    def test_unavailable_provider_is_rejected_before_loading(self):
        onnx = FakeOnnxAsr(FakeModel('CPUExecutionProvider'))
        with self.assertRaisesRegex(adapter.AdapterError, 'indisponível'):
            adapter.transcribe(self.request, self.model_dir, 'CUDAExecutionProvider',
                               onnx_asr_module=onnx, ort_module=CpuOnlyOrt)
        self.assertEqual(onnx.calls, [])

    def test_effective_provider_mismatch_is_rejected(self):
        onnx = FakeOnnxAsr(FakeModel('CPUExecutionProvider'))
        with self.assertRaisesRegex(adapter.AdapterError, 'efetivo diverge'):
            adapter.transcribe(self.request, self.model_dir, 'CUDAExecutionProvider',
                               onnx_asr_module=onnx, ort_module=FakeOrt)

    def test_audio_over_30_seconds_is_rejected(self):
        make_wav(self.audio, seconds=31)
        with self.assertRaisesRegex(adapter.AdapterError, '30 segundos'):
            adapter.validate_request(self.request)


if __name__ == '__main__':
    unittest.main()
