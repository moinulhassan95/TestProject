"""Focused fixtures only. Neither case is added to the scored dataset."""
import os
import unittest

from classifier import classify
from evaluation import decode, errors
from run import configure_key

CASES = (
    ("Withdrawal blocked", "My withdrawal is on hold until identity verification is complete.",
     "account_verification"),
    ("Duplicate debit", "Identity verification is complete. My card was debited twice for one deposit.",
     "payment_issue"),
)


class OverlapTests(unittest.TestCase):
    def check_categories(self, provider):
        for index, (subject, message, expected) in enumerate(CASES):
            with self.subTest(subject=subject):
                key = f"overlap-{index}"
                ticket = dict(ticket_id=key, subject=subject, message=message, channel="web")
                result, _ = decode(classify(ticket, provider, "gpt-4.1-mini", "v1"))
                self.assertEqual(errors(key, result), [])
                self.assertEqual(result["category"], expected)

    def test_offline_overlap(self):
        self.check_categories("mock")

    @unittest.skipUnless(os.getenv("RUN_LIVE_OVERLAP") == "1", "opt-in paid integration test")
    def test_live_overlap(self):
        configure_key()
        self.check_categories("openai")
