import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import run
from classifier import PROMPT, prompt_for
from compare import compare
from validate import validate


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
        call.assert_called_once_with(self.ticket, "openai", "example", "v1", False)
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

    def answer(self, **changes):
        row = dict(self.gold, ticket_id="New-9", reasoning="A login issue.")
        row.update(changes)
        return json.dumps(row)

    def test_sentiment_guidance_is_v2_only(self):
        for retry in (False, True):
            baseline = prompt_for("v1", retry)
            candidate = prompt_for("v2", retry)
            self.assertTrue(candidate.startswith(PROMPT))
            for rule in ("explicit time pressure or a deadline", "repeated unsuccessful attempts",
                         "default to neutral", "does not establish frustration"):
                self.assertIn(rule, candidate)
                self.assertNotIn(rule, baseline)

    def test_prompt_versions(self):
        self.assertEqual(prompt_for("v1"), PROMPT)
        self.assertTrue(prompt_for("v2").startswith(PROMPT))
        self.assertIn("default", prompt_for("v2"))
        self.assertIn("failed validation", prompt_for("v2", True))
        with self.assertRaises(ValueError):
            prompt_for("unknown")

    @patch("run.classify")
    def test_retry_and_replay(self, call):
        for bad in ("broken", self.answer(priority="bad"), self.answer(ticket_id="wrong")):
            call.reset_mock()
            call.side_effect = [bad, self.answer()]
            self.assertEqual(run.run("mock", "unused", "v2"), 0)
            self.assertEqual(call.call_count, 2)
            self.assertEqual(call.call_args.args[-2:], ("v2", True))
            self.assertEqual(validate(), 1)
            path = Path("llm_calls.jsonl")
            first, second = path.read_text().splitlines()
            for malformed in (first, second, first + "\n" + first, second + "\n" + first):
                path.write_text(malformed)
                with self.assertRaises(ValueError):
                    validate()

    @patch("run.classify")
    def test_retry_limit(self, call):
        call.side_effect = ["broken", "{}"]
        self.assertEqual(run.run("mock", "unused", "v2"), 1)
        self.assertEqual(call.call_count, 2)
        with self.assertRaisesRegex(ValueError, "Invalid predictions"):
            validate()

    @patch("run.classify")
    def test_no_unnecessary_retry(self, call):
        for response, status in [(self.answer(priority="low"), 0), (RuntimeError("offline"), 1),
                                 ("```json\n" + self.answer() + "\n```", 0)]:
            call.reset_mock()
            call.side_effect = [response]
            self.assertEqual(run.run("mock", "unused", "v2"), status)
            call.assert_called_once()
        call.side_effect = ["broken"]
        self.assertEqual(run.run("mock", "unused", "v2", retry=False), 1)

    @patch("run.classify")
    def test_compare(self, call):
        os.environ["OPENAI_API_KEY"] = "fake"
        call.side_effect = [self.answer(priority="low"), self.answer()]
        compare("openai", "fake")
        self.assertIn("V2 matched", Path("comparison/report.md").read_text())
        self.assertFalse(Path("report.md").exists())
        call.side_effect = [self.answer(), self.answer()]
        compare("mock", "unused")
        self.assertIn("Neither", Path("comparison/report.md").read_text())
        call.side_effect = ["broken", "broken"]
        with self.assertRaises(ValueError):
            compare("mock", "unused")
        self.assertFalse(Path("comparison/report.md").exists())
