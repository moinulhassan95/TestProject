import io
import json
import os
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import classifier


class ClassifierTests(unittest.TestCase):
    ticket = dict(ticket_id="A", subject="Help", message="Trade failed", channel="chat")

    def setUp(self):
        env = patch.dict(os.environ, {"OPENAI_API_KEY": "dummy"})
        env.start()
        self.addCleanup(env.stop)
        network = patch("classifier.urllib.request.urlopen")
        self.call = network.start()
        self.addCleanup(network.stop)

    def live_stub(self):
        return classifier.classify(self.ticket, "openai", "test")

    def test_request(self):
        payload = {"choices": [{"message": {"content": "{}"}}]}
        self.call.return_value = io.BytesIO(json.dumps(payload).encode())
        self.assertEqual(self.live_stub(), "{}")
        self.call.assert_called_once()
        request = self.call.call_args.args[0]
        body = json.loads(request.data)
        self.assertEqual(body["model"], "test")
        self.assertEqual(body["response_format"]["type"], "json_object")
        self.assertEqual(json.loads(body["messages"][1]["content"]), self.ticket)
        self.assertTrue(self.call.call_args.kwargs["context"].check_hostname)

    def test_provider_errors(self):
        for raw, expected in [(b'{"error":{"code":"credit_balance_exhausted"}}',
                               "OpenAI HTTP 429 (credit_balance_exhausted)"),
                              (b'{"error":{"code":"private"}}', "OpenAI HTTP 429"),
                              (b"unstructured", "OpenAI HTTP 429")]:
            self.call.side_effect = HTTPError("", 429, "", {}, io.BytesIO(raw))
            with self.assertRaises(RuntimeError) as error:
                self.live_stub()
            self.assertEqual(str(error.exception), expected)
        self.call.side_effect = URLError("private")
        with self.assertRaisesRegex(RuntimeError, "connection failed"):
            self.live_stub()

    def test_invalid_responses(self):
        for raw in [b"invalid", b'{"choices":[]}', b'{"choices":[{"message":{"content":null}}]}']:
            self.call.return_value = io.BytesIO(raw)
            with self.assertRaises(RuntimeError):
                self.live_stub()

    def test_offline_and_configuration(self):
        del os.environ["OPENAI_API_KEY"]
        with self.assertRaisesRegex(RuntimeError, "OPENAI_API_KEY"):
            self.live_stub()
        with self.assertRaises(ValueError):
            classifier.classify(self.ticket, "unsupported", "test")
        result = json.loads(classifier.classify(self.ticket, "mock", "test"))
        self.assertEqual(result["category"], "trading_problem")
        self.call.assert_not_called()

    @patch("classifier.sys.platform", "darwin")
    @patch("classifier.os.path.isfile", return_value=True)
    @patch("classifier.ssl.create_default_context")
    def test_mac_ca_fallback(self, create, isfile):
        os.environ.pop("SSL_CERT_FILE", None)
        context = create.return_value
        context.get_ca_certs.return_value = []
        classifier._tls_context()
        context.load_verify_locations.assert_called_once_with(cafile="/etc/ssl/cert.pem")
        context.reset_mock()
        context.get_ca_certs.return_value = [{}]
        classifier._tls_context()
        context.load_verify_locations.assert_not_called()
