import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('windows', Path(__file__).with_name('asr-check-production-windows.py'))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class WindowsTest(unittest.TestCase):
    def test_merge_gap_and_limit(self):
        w = m.windows([{'start_ms': 250, 'end_ms': 1000}, {'start_ms': 2700, 'end_ms': 3000}, {'start_ms': 25000, 'end_ms': 26000}], 480000, 16000)
        self.assertEqual([(x['start_ms'], x['end_ms']) for x in w], [(0, 3250), (24750, 26250)])
        self.assertEqual(len(m.windows([{'start_ms': 250, 'end_ms': 1000}, {'start_ms': 2701, 'end_ms': 3000}], 80000, 16000)), 2)
        self.assertEqual(len(m.windows([{'start_ms': 250, 'end_ms': 1000}, {'start_ms': 2400, 'end_ms': 24750}], 480000, 16000)), 1)
        self.assertEqual(len(m.windows([{'start_ms': 250, 'end_ms': 1000}, {'start_ms': 2400, 'end_ms': 24751}], 480000, 16000)), 2)

    def test_clamp_skip_and_long_segment(self):
        self.assertFalse(m.windows([{'start_ms': 0, 'end_ms': 20}], 1600, 16000)[0]['processed'])
        self.assertTrue(m.windows([{'start_ms': 0, 'end_ms': 26000}], 480000, 16000)[0]['over_25_seconds'])
        self.assertTrue(m.windows([{'start_ms': 900, 'end_ms': 1000}], 16000, 16000)[0]['end_clamped_to_audio'])

    def test_coverage_union(self):
        self.assertEqual(m.complement(0, 20, [(2, 8), (5, 10), (12, 25)]), [[0, 2], [10, 12]])


if __name__ == '__main__':
    unittest.main()
