import json
import unittest

from evaluation import decode, errors, evaluate, report


class EvaluationTests(unittest.TestCase):
    def test_decode_repairs_only_complete_fences(self):
        self.assertEqual(decode('{}'), ({}, False))
        for prefix in ('```json', '```', '```JSON'):
            self.assertEqual(decode(prefix + '\n{}\n```'), ({}, True))
        for raw in ('NaN', 'Infinity', '{"x":0,"x":1}', 'text {}', '```json\n{}', '{}{}'):
            with self.subTest(raw=raw), self.assertRaises(json.JSONDecodeError):
                decode(raw)

    def test_empty_batch(self):
        with self.assertRaises(ValueError):
            evaluate({}, {}, {})

    def test_schema(self):
        valid = dict(ticket_id='a', category='other', sentiment='urgent',
                     priority='high', reasoning='Time pressure.')
        self.assertFalse(errors('a', valid))
        for field in valid:
            self.assertTrue(errors('a', {k:v for k,v in valid.items() if k != field}))
        for change in (dict(extra=1), dict(priority='bad'), dict(reasoning=' '), dict(ticket_id='b')):
            self.assertTrue(errors('a', dict(valid, **change)))

    def test_mixed_batch(self):
        gold = dict(category='other', sentiment='neutral', priority='low')
        labels = dict.fromkeys('abc', gold)
        preds = {'a': dict(gold, ticket_id='a', reasoning='General inquiry.'),
                 'b': dict(gold, ticket_id='b', priority='high', reasoning='Blocked.'),
                 'c': None}
        log = dict(provider='mock', model='rules', prompt_version='v1', repaired=False)
        logs = {'a': dict(log, repaired=True), 'b': log, 'c': dict(log, error='invalid JSON')}
        validation, metrics = evaluate(preds, labels, logs)
        self.assertEqual(validation['valid'], 2)
        self.assertEqual(validation['invalid'], 1)
        self.assertEqual(metrics['rates'], dict(category_accuracy=2/3, priority_accuracy=1/3,
                                                sentiment_accuracy=2/3, exact_match_rate=1/3))
        result = report(validation, metrics, log)
        for item in ('Offline simulation', 'fences from 1', 'priority mismatch (1)',
                     'invalid JSON (1)', 'Define priority thresholds', 'Inspect failed calls'):
            self.assertIn(item, result)
