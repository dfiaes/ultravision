import json
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SCRIPT = Path(__file__).with_name("run-local-temporal-judge.py")
DIGEST = "a" * 64


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.server.calls.append(("GET", self.path))
        self.send_response(self.server.status)
        self.end_headers()
        self.wfile.write(json.dumps({"models": self.server.models}).encode())

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append(("POST", self.path, payload))
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({"done": True, "response": self.server.response}).encode())


class LocalJudgeTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.calls = []
        self.server.models = [{"name": "modelo", "digest": DIGEST, "size": 42}]
        self.server.status = 200
        self.server.response = json.dumps({"grade": 2, "evidence": "Observação independente."})
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.rows = [{"candidate_id": "c1", "split": "dev", "query": "consulta", "evidence_packet": "Pessoa A: trecho observado."}]

    def tearDown(self):
        self.server.shutdown()
        self.thread.join()
        self.server.server_close()
        self.temp.cleanup()

    def call(self):
        (self.root / "in.jsonl").write_text("".join(json.dumps(r) + "\n" for r in self.rows), encoding="utf-8")
        return subprocess.run([sys.executable, "-B", str(SCRIPT), "--judge-id", "juiz", "--model", "modelo", "--input", str(self.root / "in.jsonl"), "--output", str(self.root / "out.jsonl"), "--port", str(self.server.server_port)], capture_output=True, text=True)

    def output(self):
        return [json.loads(line) for line in (self.root / "out.jsonl").read_text(encoding="utf-8").splitlines()]

    def test_output_and_request(self):
        self.assertEqual(self.call().returncode, 0)
        self.assertEqual(self.output(), [{"candidate_id": "c1", "judge_id": "juiz", "model_revision": "modelo@" + DIGEST, "grade": 2, "evidence": "Observação independente."}])
        self.assertEqual([x[:2] for x in self.server.calls], [("GET", "/api/tags"), ("POST", "/api/generate"), ("GET", "/api/tags")])
        payload = self.server.calls[1][2]
        self.assertFalse(payload["stream"])
        self.assertEqual(payload["options"], {"temperature": 0})
        self.assertNotIn("tools", payload)
        self.assertEqual(payload["format"]["type"], "object")

    def test_invalid_output_abstains(self):
        for response in ("invalid", '{"grade":true,"evidence":"x"}', '{"grade":3,"evidence":""}'):
            with self.subTest(response=response):
                self.server.response = response
                (self.root / "out.jsonl").unlink(missing_ok=True)
                self.assertEqual(self.call().returncode, 0)
                self.assertEqual(self.output()[0]["grade"], "abstain")

    def test_empty_evidence_abstains_without_generation(self):
        self.rows[0]["evidence_packet"] = " "
        self.assertEqual(self.call().returncode, 0)
        self.assertEqual(self.output()[0]["grade"], "abstain")
        self.assertEqual(len(self.server.calls), 2)

    def test_remote_and_missing_local_bytes_rejected_before_generation(self):
        for changes in ({"size": 0}, {"size": True}, {"remote_host": "example"}, {"remote_model": "model"}, {"model": "model-cloud"}, {"model": "model:cloud"}):
            with self.subTest(changes=changes):
                self.server.calls.clear()
                self.server.models = [dict(name="modelo", digest=DIGEST, size=42, **changes)] if "size" not in changes else [dict(name="modelo", digest=DIGEST, **changes)]
                self.assertNotEqual(self.call().returncode, 0)
                self.assertFalse((self.root / "out.jsonl").exists())
                self.assertEqual([x[0] for x in self.server.calls], ["GET"])

    def test_digest_change_prevents_output(self):
        self.server.response = json.dumps({"grade": 2, "evidence": "observação"})
        original = Handler.do_POST
        def change_digest(handler):
            original(handler)
            handler.server.models[0]["digest"] = "b" * 64
        Handler.do_POST = change_digest
        try:
            self.assertNotEqual(self.call().returncode, 0)
            self.assertFalse((self.root / "out.jsonl").exists())
        finally:
            Handler.do_POST = original

    def test_validation_before_network(self):
        variants = [[self.rows[0], self.rows[0]], [dict(self.rows[0], split="test")], [dict(self.rows[0], query="")]]
        for rows in variants:
            with self.subTest(rows=rows):
                self.rows = rows
                self.assertNotEqual(self.call().returncode, 0)
                self.assertFalse((self.root / "out.jsonl").exists())
                self.assertEqual(self.server.calls, [])

    def test_missing_model_and_redirect_fail_without_output(self):
        self.server.models = []
        self.assertNotEqual(self.call().returncode, 0)
        self.assertFalse((self.root / "out.jsonl").exists())
        self.server.status = 302
        self.assertNotEqual(self.call().returncode, 0)
        self.assertFalse((self.root / "out.jsonl").exists())

    def test_existing_output_is_never_overwritten(self):
        output = self.root / "out.jsonl"
        output.write_text("preservado", encoding="utf-8")
        self.assertNotEqual(self.call().returncode, 0)
        self.assertEqual(output.read_text(encoding="utf-8"), "preservado")
        self.assertEqual(self.server.calls, [])


if __name__ == "__main__":
    unittest.main()
