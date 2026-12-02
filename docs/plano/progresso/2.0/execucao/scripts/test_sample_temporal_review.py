import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("sample-temporal-review.py")


class SampleTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.triage = self.root / "triage"
        self.triage.mkdir()
        def candidate(i):
            return dict(candidate_id=str(i), query_id="consulta", media="midia-id", start_ms=i * 10,
                        end_ms=i * 10 + 10, transcript="SEGREDO")
        self.accepted = [dict(candidate=candidate(i), decisions=[dict(grade=i // 4, evidence="SEGREDO")]*2)
                         for i in range(8)]
        self.review = [dict(candidate=candidate(i), reason=reason, decisions=[dict(evidence="SEGREDO")])
                       for i, reason in enumerate(["abstain"] * 4 + ["disagreement"] * 4 + ["missing_decision"], 8)]
        self.write()

    def write(self):
        for name, rows in (("accepted", self.accepted), ("review", self.review)):
            (self.triage / (name + ".jsonl")).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def call(self, output="out.jsonl", per="2"):
        return subprocess.run([sys.executable, "-B", str(SCRIPT), "--triage", str(self.triage),
                               "--output", str(self.root / output), "--seed", "42", "--per-stratum", per],
                              capture_output=True, text=True)

    def test_stratified_deterministic_and_minimal(self):
        first = self.call()
        self.assertEqual(first.returncode, 0, first.stderr)
        output = (self.root / "out.jsonl").read_text(encoding="utf-8")
        self.assertNotIn("SEGREDO", output + first.stdout)
        self.assertNotIn("midia-id", first.stdout)
        rows = [json.loads(line) for line in output.splitlines()]
        self.assertEqual(len(rows), 9)
        self.assertEqual({r.get("reason") for r in rows if r["status"] == "review"},
                         {"abstain", "disagreement", "missing_decision"})
        self.assertEqual({r["grade"] for r in rows if r["status"] == "accepted"}, {0, 1})
        for row in rows:
            self.assertEqual(set(row), {"candidate_id", "query_id", "media", "start_ms", "end_ms", "status",
                                        "stratum_size", "sample_size", "grade" if row["status"] == "accepted" else "reason"})
            self.assertEqual(row["sample_size"], min(2, row["stratum_size"]))
        self.accepted.reverse()
        self.review.reverse()
        self.write()
        self.assertEqual(self.call("reverse.jsonl").returncode, 0)
        self.assertEqual(output, (self.root / "reverse.jsonl").read_text(encoding="utf-8"))
        self.assertNotEqual(self.call().returncode, 0)
        self.assertEqual(output, (self.root / "out.jsonl").read_text(encoding="utf-8"))

    def test_reject_invalid_before_write(self):
        self.review.append(dict(self.review[0], candidate=self.accepted[0]["candidate"]))
        self.write()
        self.assertNotEqual(self.call().returncode, 0)
        self.assertFalse((self.root / "out.jsonl").exists())
        self.review.pop()
        self.accepted[-1]["decisions"] = [dict(grade=0), dict(grade=1)]
        self.write()
        self.assertNotEqual(self.call().returncode, 0)
        self.assertFalse((self.root / "out.jsonl").exists())
        self.assertNotEqual(self.call(per="101").returncode, 0)
        self.assertFalse((self.root / "out.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
