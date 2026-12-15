"""Focused fixtures only. Neither case is added to the scored dataset."""
import os
import unittest

from classifier import classify, prompt_for
from evaluation import decode, errors
from run import configure_key

CASES = (
    ("Withdrawal blocked", "My withdrawal is on hold until identity verification is complete.",
     "account_verification"),
    ("Duplicate debit", "Identity verification is complete. My card was debited twice for one deposit.",
     "payment_issue"),
)


class OverlapTests(unittest.TestCase):
    def check_categories(self, provider, version):
        for index, (subject, message, expected) in enumerate(CASES):
            with self.subTest(subject=subject, version=version):
                key = f"overlap-{index}"
                ticket = dict(ticket_id=key, subject=subject, message=message, channel="web")
                result, _ = decode(classify(ticket, provider, "gpt-4.1-mini", version))
                self.assertEqual(errors(key, result), [])
                self.assertEqual(result["category"], expected)

    def test_offline_overlap(self):
        self.check_categories("mock", "v1")

    def test_shared_category_rules(self):
        for version in ("v1", "v2"):
            for retry in (False, True):
                prompt = prompt_for(version, retry)
                self.assertIn("account_verification if an identity check blocks", prompt)
                self.assertIn("payment_issue if verification has cleared", prompt)
                self.assertIn("Choose exactly one category", prompt)

    @unittest.skipUnless(os.getenv("RUN_LIVE_OVERLAP") == "1", "opt-in paid integration test")
    def test_live_overlap(self):
        configure_key()
        for version in ("v1", "v2"):
            self.check_categories("openai", version)
