import base64
import io
import json
import unittest
from timbre_worker import MIN_BYTES, acoustic_prompt, serve


class FakeAnalyzer:
    def __init__(self):
        self.calls = 0

    def analyze(self, pcm):
        self.calls += 1
        return "baritone, warm chest resonance"


class TimbreWorkerTests(unittest.TestCase):
    def test_only_acoustic_tags(self):
        value = acoustic_prompt("male_baritone, slightly_harsh, moderately_bright_clear, "
                                "mild_wear, slight_nasal_touch, chest_mixed, "
                                "noticeable_wear, perfectly_natural, slight_wobble, "
                                "A middle-aged speaker with apparent fatigue.")
        self.assertEqual(value, "baritone, slightly harsh, moderately bright clear, "
                                "slight nasal touch, chest mixed, slight wobble")
        with self.assertRaises(ValueError):
            acoustic_prompt("An inferred identity and a medical diagnosis.")

    def test_protocol_reuses_analyzer_and_rejects_short_input(self):
        valid = json.dumps({"pcm": base64.b64encode(bytes(MIN_BYTES)).decode()})
        bad = json.dumps({"pcm": "AAAA"})
        source = io.StringIO("\n".join([valid, bad, valid]) + "\n")
        sink = io.StringIO()
        analyzer = FakeAnalyzer()
        serve(source, sink, analyzer)
        replies = [json.loads(line) for line in sink.getvalue().splitlines()]
        self.assertEqual([x["ok"] for x in replies], [True, False, True])
        self.assertEqual(analyzer.calls, 2)
        self.assertNotIn("pcm", replies[0])


if __name__ == "__main__":
    unittest.main()
