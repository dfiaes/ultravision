import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).with_name('score-asr-ptbr.py')
spec = importlib.util.spec_from_file_location('score_asr', SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ScoreTest(unittest.TestCase):
    def test_normalization_and_slang(self):
        self.assertEqual(module.tokens('  OI, cafe\u0301! Tá-ligado?  '),
                         ['oi', 'café', 'tá', 'ligado'])
        self.assertEqual(module.counts(module.tokens('CÊ tá ligado'),
                                       module.tokens('cê tá ligado!')), (0, 0, 0))
        self.assertEqual(module.counts(module.tokens('avó'), module.tokens('avo')), (1, 0, 0))

    def test_edits_and_tie_break(self):
        self.assertEqual(module.counts(['a', 'b', 'c'], ['a', 'x', 'c', 'd']), (1, 0, 1))
        self.assertEqual(module.counts(['a', 'b'], ['b', 'a']), (2, 0, 0))
        self.assertEqual(module.counts(['oi', 'mundo'], ['oi']), (0, 1, 0))
        self.assertEqual(module.counts([], ['fala']), (0, 0, 1))
        self.assertEqual(module.counts([], []), (0, 0, 0))

    def test_aggregate_silence_and_privacy(self):
        rows = [{'clip_id': 'a', 'reference': 'Olá mundo', 'hypothesis': 'Olá'},
                {'clip_id': 'b', 'reference': '', 'hypothesis': 'ruído extra'},
                {'clip_id': 'c', 'reference': '', 'hypothesis': ''}]
        with tempfile.TemporaryDirectory() as folder:
            src, dst = Path(folder) / 'in', Path(folder) / 'out'
            src.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
            module.run(src, dst)
            text = dst.read_text(encoding='utf-8')
            result = json.loads(text)
            self.assertNotIn('mundo', text)
            self.assertNotIn('ruído', text)
            self.assertEqual(result['clips'][0]['deletions'], 1)
            self.assertIsNone(result['clips'][1]['wer'])
            self.assertEqual(result['clips'][1]['insertions'], 2)
            self.assertIsNone(result['clips'][2]['wer'])
            self.assertEqual(result['aggregate']['wer'], 1.5)
            self.assertEqual(result['aggregate']['reference_words'], 2)
            with self.assertRaises(FileExistsError):
                module.run(src, dst)
            self.assertEqual(dst.read_text(encoding='utf-8'), text)

    def test_invalid_input_never_creates_output(self):
        valid = {'clip_id': 'a', 'reference': '', 'hypothesis': ''}
        invalid = [valid, {'clip_id': 'b', 'reference': 1, 'hypothesis': ''},
                   {'clip_id': '', 'reference': '', 'hypothesis': ''},
                   {'clip_id': 'b', 'reference': '', 'hypothesis': '', 'model': 'x'},
                   {'clip_id': 'b', 'reference': ''}]
        with tempfile.TemporaryDirectory() as folder:
            src, dst = Path(folder) / 'in', Path(folder) / 'out'
            for bad in invalid:
                src.write_text(json.dumps(valid) + '\n' + json.dumps(bad) + '\n', encoding='utf-8')
                with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'linha 2'):
                    module.run(src, dst)
                self.assertFalse(dst.exists())
            src.write_text(json.dumps(valid) + '\n{\n', encoding='utf-8')
            result = subprocess.run([sys.executable, str(SCRIPT), str(src), str(dst)],
                                    capture_output=True, text=True, encoding='utf-8')
            self.assertEqual(result.returncode, 2)
            self.assertIn('linha 2', result.stderr)
            self.assertFalse(dst.exists())

    def test_empty_input(self):
        with tempfile.TemporaryDirectory() as folder:
            src, dst = Path(folder) / 'in', Path(folder) / 'out'
            src.write_text('', encoding='utf-8')
            module.run(src, dst)
            result = json.loads(dst.read_text(encoding='utf-8'))
            self.assertEqual(result['aggregate']['clips'], 0)
            self.assertIsNone(result['aggregate']['wer'])


if __name__ == '__main__':
    unittest.main()
