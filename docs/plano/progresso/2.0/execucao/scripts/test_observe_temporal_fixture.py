import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).parent


class ObserveTest(unittest.TestCase):
    def test_fixture_against_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus"
            subprocess.run([sys.executable, "-B", str(ROOT / "new-temporal-fixtures.py"), str(corpus)], check=True, capture_output=True)
            manifest = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
            for record in manifest["files"]:
                out = root / (record["audio"] + ".jsonl")
                command = [sys.executable, "-B", str(ROOT / "observe-temporal-fixture.py"), "--wav", str(corpus / record["audio"]),
                           "--query", "Que tons ocorrem?", "--candidate-id", record["audio"], "--output", str(out)]
                result = subprocess.run(command, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                row = json.loads(out.read_text(encoding="utf-8"))
                self.assertEqual(row["split"], "dev")
                obs = json.loads(row["evidence_packet"].split(": ", 1)[1])
                expected = {"440": [], "880": []}
                for event in record["events"]:
                    expected[str(event["frequency_hz"])].append([int(event["start_seconds"] * 1000), int(event["end_seconds"] * 1000)])
                self.assertEqual(obs["tons_ms"], expected, record["audio"])
                if record["audio"] == "silencio.wav":
                    self.assertEqual(obs["silencio_exato_ms"], [[0, 3000]])
                if record["audio"] == "simultaneos.wav":
                    self.assertEqual(obs["simultaneidade_ms"], [[500, 1500]])
                if record["audio"] == "sequenciais.wav":
                    self.assertEqual(obs["simultaneidade_ms"], [])
                    self.assertEqual([x["tons_hz"] for x in obs["sequencia"]], [[], [440], [880], []])
                before = out.read_bytes()
                self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
                self.assertEqual(out.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
