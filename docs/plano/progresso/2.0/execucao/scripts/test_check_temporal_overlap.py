import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('temporal', Path(__file__).with_name('check-temporal-overlap.py'))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def interval(a, b):
    return {'start_ms': a, 'end_ms': b}


def row(**changes):
    value = {'candidate_id': 'c1', 'start_ms': 0, 'end_ms': 10,
             'left': [interval(1, 5)], 'right': [interval(3, 7)],
             'left_complete': True, 'right_complete': True}
    value.update(changes)
    return value


class TemporalTest(unittest.TestCase):
    def test_positive_partial(self):
        result = module.classify(row(left_complete=False))
        self.assertEqual(result['status'], 'overlap')
        self.assertEqual(result['intersections'], [interval(3, 5)])

    def test_touch_and_outside(self):
        self.assertEqual(module.classify(row(right=[interval(5, 8)]))['status'], 'no_overlap')
        self.assertEqual(module.classify(row(left=[interval(11, 15)], right=[interval(12, 16)]))['status'], 'no_overlap')

    def test_unknown_and_empty(self):
        value = row(right=[], right_complete=False)
        self.assertEqual(module.classify(value)['status'], 'abstain')
        del value['right']
        self.assertEqual(module.classify(value)['status'], 'abstain')
        self.assertEqual(module.classify(row(right=[]))['status'], 'no_overlap')

    def test_invalid(self):
        for value in (row(start_ms=True), row(left=[interval(3, 3)]),
                      row(left=[interval(1, 2), interval(1, 2)]),
                      row(left_complete=1), row(secret='data')):
            with self.subTest(value=value), self.assertRaises(ValueError):
                module.classify(value)
        value = row()
        del value['left']
        with self.assertRaises(ValueError):
            module.classify(value)

    def test_duplicate_and_exclusive_output(self):
        with tempfile.TemporaryDirectory() as folder:
            source, output = Path(folder) / 'in.jsonl', Path(folder) / 'out.jsonl'
            source.write_text(json.dumps(row()) + '\n' + json.dumps(row()) + '\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                module.run(source, output)
            self.assertFalse(output.exists())
            source.write_text(json.dumps(row()) + '\n', encoding='utf-8')
            module.run(source, output)
            before = output.read_text(encoding='utf-8')
            with self.assertRaises(FileExistsError):
                module.run(source, output)
            self.assertEqual(output.read_text(encoding='utf-8'), before)


if __name__ == '__main__':
    unittest.main()
