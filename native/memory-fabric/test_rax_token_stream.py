"""CPU-only regression tests for resident RAX token transport."""
import queue
import unittest

from rax_http_backend import RaxDecoder


class TokenStreamTests(unittest.TestCase):
    def decoder(self):
        decoder = RaxDecoder.__new__(RaxDecoder)
        decoder.capacity = 4096
        decoder.vocab = 262144
        decoder.status_data = {"token_streaming": "yes", "automatic_prediction_budget": "yes"}
        decoder.lines = queue.Queue()
        return decoder

    def test_protocol_delivers_deltas_before_result(self):
        decoder = self.decoder()
        decoder.lines.put("rax_api_delta content_hex=61")
        decoder.lines.put("rax_api_delta content_hex=62")
        decoder.lines.put("rax_api_result generated=2")
        received = []
        result = decoder._receive("rax_api_result", 1, received.append)
        self.assertEqual(received, [b"a", b"b"])
        self.assertEqual(result["generated"], "2")

    def test_auto_budget_and_split_utf8(self):
        decoder = self.decoder()
        received = []
        text = "猫" + "x" * 1499

        def exchange(command, prefix, timeout=300, on_delta=None):
            self.assertTrue(command.startswith("stream_chat 0 "))
            self.assertEqual(prefix, "rax_api_result")
            # Native tokens can split a UTF-8 codepoint.
            on_delta(b"\xe7")
            self.assertEqual(received, [])
            on_delta(b"\x8c\xab")
            self.assertEqual(received, ["猫"])
            on_delta(b"x" * 1499)
            return {
                "tokens": ",".join(["42"] * 1500),
                "content_hex": text.encode().hex(),
                "prompt_tokens": "20",
                "generated": "1500",
                "decoded_tokens": "1499",
                "prefill_ms": "10",
                "decode_ms": "15000",
                "tokens_per_second": "99.9",
                "stopped": "yes",
            }

        decoder._exchange = exchange
        result = decoder.complete({"prompt": "Hello", "prompt_mode": "chat"}, on_token=received.append)
        self.assertEqual("".join(received), text)
        self.assertEqual(result["content"], text)
        self.assertEqual(result["tokens_predicted"], 1500)
        self.assertTrue(result["stop"])

    def test_history_uses_structured_native_chat(self):
        import json
        decoder = self.decoder()
        decoder.status_data["chat_history"] = "yes"
        messages = [
            {"role": "user", "content": "Tell me about lions."},
            {"role": "assistant", "content": "Lions live in prides."},
            {"role": "user", "content": "Do they marry?"},
        ]
        def exchange(command, prefix, timeout=300, on_delta=None):
            op, count, payload = command.split()
            self.assertEqual(op, "stream_history")
            self.assertEqual(count, "0")
            self.assertEqual(json.loads(bytes.fromhex(payload)), messages)
            on_delta(b"No.")
            return dict(tokens="42",content_hex="4e6f2e",prompt_tokens="28",
                        generated="1",decoded_tokens="0",prefill_ms="1",decode_ms="1",
                        tokens_per_second="0",stopped="yes")
        decoder._exchange = exchange
        chunks = []
        result = decoder.complete({"messages": messages, "prompt_mode": "chat"}, on_token=chunks.append)
        self.assertEqual(chunks, ["No."])
        self.assertEqual(result["telemetry"]["prompt_mode"], "chat")

    def test_explicit_budget_cannot_exceed_context(self):
        decoder = self.decoder()
        with self.assertRaisesRegex(ValueError, "prediction count"):
            decoder.complete({"prompt": "Hi", "n_predict": 4097})
        with self.assertRaisesRegex(ValueError, "context extent"):
            decoder.complete({"prompt": [1] * 4096})


if __name__ == "__main__":
    unittest.main()
