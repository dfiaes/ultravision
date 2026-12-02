import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).with_name('compare-asr-conditions.py')
spec = importlib.util.spec_from_file_location('compare_asr', SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def clip(cid, n, h, s, d, i):
    return {'clip_id': cid, 'reference_words': n, 'hypothesis_words': h,
            'substitutions': s, 'deletions': d, 'insertions': i,
            'wer': (s + d + i) / n if n else None}


def fixture():
    clips = [clip('clean', 4, 4, 0, 0, 0), clip('cut', 4, 2, 0, 2, 0),
             clip('music', 4, 4, 1, 0, 0), clip('silence', 0, 2, 0, 0, 2)]
    aggregate = clip('', 12, 12, 1, 2, 2)
    del aggregate['clip_id']
    aggregate['clips'] = len(clips)
    manifest = {'pairs': [{'clip_id': 'cut', 'control_id': 'clean', 'condition': 'corte'},
                          {'clip_id': 'music', 'control_id': 'clean', 'condition': 'música'}],
                'silence_ids': ['silence']}
    return {'clips': clips, 'aggregate': aggregate}, manifest


class CompareTest(unittest.TestCase):
    def test_pairs_and_silence(self):
        report, manifest = fixture()
        result = module.compare(report, manifest)
        self.assertEqual(result['pairs'][0]['deletions_delta'], 2)
        self.assertEqual(result['pairs'][0]['wer_delta'], .5)
        self.assertEqual(result['conditions']['música']['condition_wer'], .25)
        self.assertEqual(result['silence_totals'], {'clips': 1, 'insertions': 2})

    def test_invalid_inputs(self):
        for mutation in ('duplicate', 'missing', 'denominator', 'aggregate', 'silence', 'wer', 'extra'):
            report, manifest = fixture()
            if mutation == 'duplicate':
                manifest['pairs'].append(manifest['pairs'][0])
            elif mutation == 'missing':
                manifest['pairs'][0]['control_id'] = 'missing'
            elif mutation == 'denominator':
                manifest['pairs'][0]['control_id'] = 'silence'
            elif mutation == 'aggregate':
                report['aggregate']['clips'] = 9
            elif mutation == 'silence':
                manifest['silence_ids'] = ['clean']
            elif mutation == 'wer':
                report['clips'][0]['wer'] = 1
            else:
                manifest['pairs'].pop()
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                module.compare(report, manifest)

    def test_cli_and_no_overwrite(self):
        report, manifest = fixture()
        with tempfile.TemporaryDirectory() as folder:
            score, pairs, out = (Path(folder) / name for name in ('score', 'pairs', 'out'))
            score.write_text(json.dumps(report), encoding='utf-8')
            pairs.write_text(json.dumps(manifest), encoding='utf-8')
            result = subprocess.run([sys.executable, str(SCRIPT), str(score), str(pairs), str(out)],
                                    capture_output=True, text=True, encoding='utf-8')
            self.assertEqual(result.returncode, 0, result.stderr)
            original = out.read_text(encoding='utf-8')
            result = subprocess.run([sys.executable, str(SCRIPT), str(score), str(pairs), str(out)],
                                    capture_output=True, text=True, encoding='utf-8')
            self.assertEqual(result.returncode, 2)
            self.assertEqual(out.read_text(encoding='utf-8'), original)


if __name__ == '__main__':
    unittest.main()
