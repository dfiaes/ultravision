import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("import-temporal-judgments.py")


class ImportTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.candidates = [dict(candidate_id=str(i), query_id="q", media="m", start_ms=i * 10, end_ms=i * 10 + 10, split="dev") for i in range(4)]
        self.decisions = [self.decision("0", "a", 3), self.decision("0", "b", 3), self.decision("1", "a", 0), self.decision("1", "b", 1), self.decision("2", "a", "abstain"), self.decision("2", "b", 1), self.decision("3", "a", 2)]

    def decision(self, cid, judge, grade):
        return dict(candidate_id=cid, judge_id=judge, model_revision="model@1", grade=grade, evidence="motivo")

    def call(self, judges=("a", "b")):
        for name, rows in (("c.jsonl", self.candidates), ("d.jsonl", self.decisions)):
            (self.root / name).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return subprocess.run([sys.executable, str(SCRIPT), "--candidates", str(self.root / "c.jsonl"), "--decisions", str(self.root / "d.jsonl"), "--judge-id", judges[0], "--judge-id", judges[1], "--output", str(self.root / "out")], capture_output=True, text=True)

    def test_consensus_and_review(self):
        result = self.call()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("candidatos=4 moments=1 review=3", result.stdout)
        moments = [json.loads(x) for x in (self.root / "out/moments.jsonl").read_text(encoding="utf-8").splitlines()]
        review = [json.loads(x) for x in (self.root / "out/review.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(moments, [dict(query_id="q", media="m", start_ms=0, end_ms=10, grade=3, source="ai_prelabel", annotator="ai_prelabel")])
        accepted = [json.loads(x) for x in (self.root / "out/accepted.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(accepted, [{"candidate": self.candidates[0], "decisions": self.decisions[:2]}])
        self.assertEqual([x["reason"] for x in review], ["disagreement", "abstain", "missing_decision"])
        self.assertNotEqual(self.call().returncode, 0)

    def test_reject_before_write(self):
        variants = [lambda: self.candidates.append(dict(self.candidates[0])), lambda: self.candidates.append(dict(self.candidates[0], candidate_id="new")), lambda: self.candidates[0].update(split="test"), lambda: self.candidates[0].update(split="lockbox"), lambda: self.candidates[0].update(end_ms=True), lambda: self.candidates[0].update(start_ms=10), lambda: self.decisions.append(dict(self.decisions[0])), lambda: self.decisions[0].update(candidate_id="unknown"), lambda: self.decisions[0].update(judge_id="unknown"), lambda: self.decisions[0].update(grade=True), lambda: self.decisions[0].update(evidence=" "), lambda: self.decisions[0].update(model_revision="")]
        for mutate in variants:
            with self.subTest(mutate=mutate):
                self.setUp()
                mutate()
                self.assertNotEqual(self.call().returncode, 0)
                self.assertFalse((self.root / "out").exists())
        self.assertNotEqual(self.call(("a", "a")).returncode, 0)
        self.assertFalse((self.root / "out").exists())


if __name__ == "__main__":
    unittest.main()
