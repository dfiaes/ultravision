import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import wave

SCRIPTS = Path(__file__).resolve().parent
RUNNER = SCRIPTS / 'run-asr-paired.py'
SCORER = SCRIPTS / 'score-asr-ptbr.py'


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.audio = self.root / 'a.wav'
        with wave.open(str(self.audio), 'wb') as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(8000)
            audio.writeframes(b'\0\0' * 80)
        self.manifest = self.root / 'manifest.jsonl'
        self.manifest.write_text(json.dumps({'clip_id': 'c1', 'audio_path': 'a.wav', 'reference': 'olá mundo'}, ensure_ascii=False) + '\n', encoding='utf-8')
        self.backend = self.root / 'backend.py'
        self.backend.write_text("import json,sys\nr=json.load(sys.stdin)\nprint(json.dumps({'hypothesis': 'olá mundo'}, ensure_ascii=False))\n", encoding='utf-8')
        self.config = self.root / 'config.json'
        self.set_config(['one', 'two'])
        self.dest = self.root / 'out'

    def set_config(self, names):
        self.config.write_text(json.dumps({'backends': [{'id': name, 'argv': [sys.executable, '-X', 'utf8', str(self.backend)]} for name in names]}), encoding='utf-8')

    def run_runner(self, *options):
        return subprocess.run([sys.executable, '-X', 'utf8', str(RUNNER), str(self.manifest), str(self.config), str(self.dest), *options], capture_output=True, text=True, encoding='utf-8')

    def test_paired_and_scorer(self):
        self.assertEqual(self.run_runner().returncode, 0)
        report = json.loads((self.dest / 'report.json').read_text(encoding='utf-8'))
        self.assertTrue(report['paired_complete'])
        self.assertEqual([b['coverage'] for b in report['backends']], [1, 1])
        self.assertNotIn('olá', json.dumps(report, ensure_ascii=False))
        pair = self.dest / 'one.pairs.jsonl'
        score = self.root / 'score.json'
        self.assertEqual(subprocess.run([sys.executable, str(SCORER), str(pair), str(score)]).returncode, 0)
        self.assertEqual(json.loads(score.read_text(encoding='utf-8'))['aggregate']['wer'], 0)
        self.assertNotEqual(self.run_runner().returncode, 0)

    def test_empty_hypothesis_is_valid(self):
        self.backend.write_text("print('{\"hypothesis\": \"\"}')", encoding='utf-8')
        self.assertEqual(self.run_runner().returncode, 0)
        self.assertEqual(json.loads((self.dest / 'one.pairs.jsonl').read_text(encoding='utf-8'))['hypothesis'], '')

    def test_errors_do_not_leak_text_or_produce_pairs(self):
        self.backend.write_text("import sys\nprint('segredo', file=sys.stderr)\nprint('segredo')\nsys.exit(1)", encoding='utf-8')
        self.assertEqual(self.run_runner().returncode, 1)
        report = (self.dest / 'report.json').read_text(encoding='utf-8')
        self.assertNotIn('segredo', report)
        self.assertFalse(json.loads(report)['paired_complete'])
        self.assertEqual(json.loads(report)['backends'][0]['clips'][0]['exit_code'], 1)
        self.assertEqual((self.dest / 'one.pairs.jsonl').read_text(encoding='utf-8'), '')

    def test_timeout_and_invalid_response(self):
        self.backend.write_text('import time\ntime.sleep(2)', encoding='utf-8')
        self.assertEqual(self.run_runner('--timeout', '0.1').returncode, 1)
        report = json.loads((self.dest / 'report.json').read_text(encoding='utf-8'))
        self.assertEqual(report['backends'][0]['clips'][0]['motivo'], 'timeout')

    def test_missing_hypothesis_is_failure(self):
        self.backend.write_text("print('{}')", encoding='utf-8')
        self.assertEqual(self.run_runner().returncode, 1)
        report = json.loads((self.dest / 'report.json').read_text(encoding='utf-8'))
        self.assertEqual(report['backends'][0]['clips'][0]['motivo'], 'hipotese_invalida')
        self.assertEqual(report['backends'][0]['coverage'], 0)

    def test_invalid_wav_is_rejected_before_destination(self):
        self.audio.write_bytes(b'not a wav')
        self.assertEqual(self.run_runner().returncode, 2)
        self.assertFalse(self.dest.exists())

    def test_provenance_and_matching_clip(self):
        self.backend.write_text("import json; print(json.dumps({'clip_id':'c1','hypothesis':'ok','model_id':'model@1','provider':'CUDAExecutionProvider','extra':'secret'}))", encoding='utf-8')
        self.assertEqual(self.run_runner().returncode, 0)
        raw = (self.dest / 'report.json').read_text(encoding='utf-8')
        event = json.loads(raw)['backends'][0]['clips'][0]
        self.assertEqual(event['model_id'], 'model@1')
        self.assertEqual(event['provider'], 'CUDAExecutionProvider')
        self.assertNotIn('secret', raw)

    def test_mismatched_clip_is_failure(self):
        self.backend.write_text("print('{\"clip_id\":\"other\",\"hypothesis\":\"ok\"}')", encoding='utf-8')
        self.assertEqual(self.run_runner().returncode, 1)
        report = json.loads((self.dest / 'report.json').read_text(encoding='utf-8'))
        self.assertEqual(report['backends'][0]['clips'][0]['motivo'], 'clip_id_divergente')

    def test_validation_before_destination(self):
        self.manifest.write_text(self.manifest.read_text(encoding='utf-8') * 2, encoding='utf-8')
        self.assertEqual(self.run_runner().returncode, 2)
        self.assertFalse(self.dest.exists())

    def test_windows_reserved_name_rejected(self):
        self.set_config(['CON'])
        self.assertEqual(self.run_runner().returncode, 2)
        self.assertFalse(self.dest.exists())

    def test_audio_mutation_detected_between_backends(self):
        self.backend.write_text("import json,sys\nr=json.load(sys.stdin)\np=r['audio_path']\nwith open(p,'ab') as f: f.write(b'x')\nprint(json.dumps({'hypothesis':'ok'}))", encoding='utf-8')
        self.assertEqual(self.run_runner().returncode, 1)
        report = json.loads((self.dest / 'report.json').read_text(encoding='utf-8'))
        self.assertEqual(report['backends'][1]['clips'][0]['motivo'], 'audio_alterado')


if __name__ == '__main__':
    unittest.main()
