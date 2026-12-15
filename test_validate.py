import json
import tempfile
import unittest
from pathlib import Path

from evaluation import evaluate, report
from validate import validate


class ReplayTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "predictions").mkdir()
        self.gold = dict(category="other", priority="low", sentiment="neutral")
        self.log = dict(stage="classify", ticket_id="A", timestamp="2026-01-01T00:00:00Z",
                        model="rules", provider="mock", prompt_version="v1", repaired=False,
                        output_artifact="predictions/A.json")
        self.save(dict(self.gold, ticket_id="A", reasoning="Routine question."))

    def save(self, answer):
        summary, metrics = evaluate({"A": answer}, {"A": self.gold}, {"A": self.log})
        files = {"tickets.json": [{"ticket_id": "A", "subject": "Question",
                                   "message": "What are your hours?", "channel": "web"}],
                 "labels.json": {"A": self.gold}, "predictions/A.json": answer,
                 "llm_calls.jsonl": self.log, "metrics.json": metrics, "validation.json": summary}
        for name, data in files.items():
            (self.root / name).write_text(json.dumps(data))
        (self.root / "report.md").write_text(report(summary, metrics, self.log))

    def test_artifact_replay(self):
        self.assertEqual(validate(self.root), 1)
        for path in self.root.rglob("*"):
            if path.is_file():
                with self.subTest(path=path.name):
                    original = path.read_text()
                    path.write_text("{}")
                    with self.assertRaises(ValueError):
                        validate(self.root)
                    path.unlink()
                    with self.assertRaises(FileNotFoundError):
                        validate(self.root)
                    path.write_text(original)

    def test_bad_logs(self):
        path = self.root / "llm_calls.jsonl"
        for field in self.log:
            with self.subTest(field=field):
                path.write_text(json.dumps({k: v for k, v in self.log.items() if k != field}))
                with self.assertRaises(ValueError):
                    validate(self.root)
        for contents in ("", (json.dumps(self.log) + "\n") * 2,
                         json.dumps(dict(self.log, timestamp="not-a-date"))):
            path.write_text(contents)
            with self.assertRaises(ValueError):
                validate(self.root)

    def test_invalid_prediction_with_consistent_report(self):
        self.log["error"] = "invalid JSON"
        self.save(None)
        with self.assertRaisesRegex(ValueError, "Invalid predictions"):
            validate(self.root)

    def test_wrong_label_is_valid_but_forged_score_fails(self):
        self.save(dict(self.gold, priority="high", ticket_id="A", reasoning="Time sensitive."))
        self.assertEqual(validate(self.root), 1)
        path = self.root / "metrics.json"
        metrics = json.loads(path.read_text())
        metrics["rates"]["exact_match_rate"] = 1
        path.write_text(json.dumps(metrics))
        with self.assertRaisesRegex(ValueError, "metrics.json"):
            validate(self.root)

    def test_malformed_prediction(self):
        (self.root / "predictions/A.json").write_text("{")
        with self.assertRaisesRegex(ValueError, "A.json"):
            validate(self.root)
