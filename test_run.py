import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import run


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(temp.name)
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(os.environ, {}, clear=True))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
        self.ticket = dict(ticket_id="New-9", subject="Login", message="Can't sign in", channel="web")
        self.gold = dict(category="login_access", priority="medium", sentiment="neutral")
        run.save("tickets.json", [self.ticket])
        run.save("labels.json", {"New-9": self.gold})

    def test_offline_replay_and_log(self):
        for _ in range(2):
            self.assertEqual(run.run("mock", "unused"), 0)
        log = json.loads(Path("llm_calls.jsonl").read_text())
        self.assertEqual(log["provider"], "mock")
        self.assertEqual(json.loads(Path(log["output_artifact"]).read_text())["ticket_id"], "New-9")
        self.assertIn("100.0%", Path("report.md").read_text())

    def test_environment(self):
        with self.assertRaises(ValueError):
            run.configure_key()
        Path(".env").write_text('OPENAI_API_KEY="fake"')
        run.configure_key()
        self.assertEqual(os.environ["OPENAI_API_KEY"], "fake")
        os.environ["OPENAI_API_KEY"] = "override"
        run.configure_key()
        self.assertEqual(os.environ["OPENAI_API_KEY"], "override")

    @patch("run.classify")
    def test_live_contract_and_partial_match(self, call):
        os.environ["OPENAI_API_KEY"] = "fake"
        prediction = dict(self.gold, priority="low", ticket_id="New-9", reasoning="Routine")
        call.return_value = "```json\n" + json.dumps(prediction) + "\n```"
        self.assertEqual(run.run("openai", "example"), 0)
        call.assert_called_once_with(self.ticket, "openai", "example")
        self.assertTrue(json.loads(Path("llm_calls.jsonl").read_text())["repaired"])
        rates = json.loads(Path("metrics.json").read_text())["rates"]
        self.assertEqual(rates["category_accuracy"], 1)
        self.assertEqual(rates["exact_match_rate"], 0)

    @patch("run.classify")
    def test_bad_response_and_network(self, call):
        for outcome in ("broken", RuntimeError("API failed"), OSError("private")):
            call.side_effect = [outcome]
            self.assertEqual(run.run("mock", "unused"), 1)
            self.assertEqual(json.loads(Path("validation.json").read_text())["invalid"], 1)
            self.assertNotIn("private", Path("report.md").read_text())

    def test_invalid_inputs(self):
        for batch in ([], [{}], [self.ticket]*2, [dict(self.ticket, ticket_id="../bad")],
                      [dict(self.ticket, ticket_id="missing")]):
            run.save("tickets.json", batch)
            with self.assertRaises(ValueError):
                run.load_inputs()
