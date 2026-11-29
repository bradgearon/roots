#!/usr/bin/env python3
"""Offline regression tests for stable IDs and round-trip imports."""
import argparse
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("batch", Path(__file__).with_name("translate-android-ui.py"))
batch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(batch)


class RoundTrip(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.res = self.root / "android/res"
        self.master = self.res / "values/roots_ui_catalog.xml"
        self.master.parent.mkdir(parents=True)
        self.master.write_text('<resources><string name="roots_ui_message">"Hello %1$s"</string><string name="roots_ui_other">"Other"</string></resources>', encoding="utf-8")
        self.fr = self.res / "values-fr/existing.xml"
        self.fr.parent.mkdir(parents=True)
        self.fr.write_text('<resources><string name="roots_ui_other">"Autre"</string></resources>', encoding="utf-8")
        for obj, key, value in [(batch, "ROOT", self.root), (batch, "CATALOG", self.root / "catalog.json"),
                                (batch.audit, "RES", self.res), (batch.audit, "MASTER", self.master),
                                (batch.audit, "locales", lambda: ["en", "fr"]),
                                (batch.audit, "java_references", lambda: {})]:
            context = patch.object(obj, key, value)
            context.start()
            self.addCleanup(context.stop)
        self.job = self.root / "job.jsonl"
        self.args = argparse.Namespace(locale=["fr"], section=None, replace_existing=False,
                                       overwrite=False, limit=0, accept_review=False, apply=True)

    def export(self):
        catalog, resources, refs = batch.load_current()
        batch.sync(catalog)
        batch.export_job(self.job, catalog, resources, refs, self.args)
        return catalog, resources

    def result(self, text):
        _, _, tasks, _ = batch.read_job(self.job)
        task = tasks[("roots_ui_message", "fr")]
        batch.append_result(self.job, dict(type="result", id=task["id"], locale=task["locale"],
                                           source_sha256=task["source_sha256"], status="draft", text=text))

    def test_import_preserves_existing_and_matches_id(self):
        catalog, resources = self.export()
        self.result("Bonjour %1$s")
        batch.import_job(self.job, catalog, resources, self.args)
        actual = batch.read_resources(self.fr.parent)
        self.assertEqual(actual["roots_ui_message"]["text"], "Bonjour %1$s")
        self.assertEqual(actual["roots_ui_other"]["text"], "Autre")

    def test_reject_changed_source(self):
        self.export()
        self.result("Bonjour %1$s")
        self.master.write_text(self.master.read_text().replace("Hello", "Welcome"), encoding="utf-8")
        catalog, resources, _ = batch.load_current()
        batch.import_job(self.job, catalog, resources, self.args)
        self.assertNotIn("roots_ui_message", batch.read_resources(self.fr.parent))

    def test_reject_invalid_format(self):
        catalog, resources = self.export()
        self.result("Bonjour %2$s")
        batch.import_job(self.job, catalog, resources, self.args)
        self.assertNotIn("roots_ui_message", batch.read_resources(self.fr.parent))

    def test_repair_partial_checkpoint(self):
        self.export()
        self.result("Bonjour %1$s")
        with self.job.open("ab") as out:
            out.write(b'{"type":')
        _, _, _, results = batch.read_job(self.job, repair=True)
        self.assertEqual(results[("roots_ui_message", "fr")]["text"], "Bonjour %1$s")
        batch.read_job(self.job)
        self.job.write_bytes(self.job.read_bytes().rstrip(b"\n"))
        batch.read_job(self.job, repair=True)
        batch.read_job(self.job)

    def test_source_change_keeps_existing_stale(self):
        catalog, resources = self.export()
        self.result("Bonjour %1$s")
        batch.import_job(self.job, catalog, resources, self.args)
        self.master.write_text(self.master.read_text().replace("Hello", "Welcome"), encoding="utf-8")
        catalog, _, _ = batch.load_current()
        item = next(x for x in catalog["items"] if x["id"] == "roots_ui_message")
        self.assertEqual(item["stale_locales"], ["fr"])
        batch.sync(catalog)
        catalog, _, _ = batch.load_current()
        self.assertEqual(next(x for x in catalog["items"] if x["id"] == "roots_ui_message")["stale_locales"], ["fr"])

    def test_parallel_completion_preserves_ids(self):
        import threading
        self.fr.write_text("<resources/>", encoding="utf-8")
        catalog, resources = self.export()
        _, _, tasks, _ = batch.read_job(self.job)
        item = next(x for x in catalog["items"] if x["id"] == "roots_ui_message")
        other = next(x for x in catalog["items"] if x["id"] == "roots_ui_other")
        task = tasks[(item["id"], "fr")]
        second = tasks[(other["id"], "fr")]
        barrier = threading.Barrier(2, timeout=2)
        def fake_translate(source, locale):
            barrier.wait()
            return {"Hello %1$s": "Bonjour %1$s", "Other": "Autre"}[source]
        with patch.object(batch, "translate", fake_translate):
            accepted, failed, code = batch.process_pending(self.job, [(item, task), (other, second)], 2)
        self.assertEqual((accepted, failed, code), (2, 0, 0))
        _, _, _, results = batch.read_job(self.job)
        self.assertEqual({k: r["text"] for k, r in results.items()},
                         {("roots_ui_message", "fr"): "Bonjour %1$s",
                          ("roots_ui_other", "fr"): "Autre"})

    def test_no_generation_limit(self):
        from unittest.mock import MagicMock
        response = MagicMock()
        response.__enter__.return_value = response
        response.read.return_value = '{"content":"Bonjour %1$s","stop_type":"eos","truncated":false}'
        with patch.object(batch.OPENER, "open", return_value=response) as request:
            self.assertEqual(batch.translate("Hello %1$s", "fr"), "Bonjour %1$s")
        payload = json.loads(request.call_args.args[0].data)
        self.assertEqual(payload["n_predict"], -1)
        self.assertNotIn("max_tokens", payload)
        self.assertTrue(payload["cache_prompt"])

    def test_context_exhaustion_retries_complete_sentences(self):
        source = "First sentence. Second sentence."
        item = {"id": "roots_ui_long", "english": source, "formatted": True}
        task = {"id": item["id"], "locale": "fr", "source_sha256": batch.source_hash(item), "sensitive": False}
        def fake_translate(text, locale):
            if text == source:
                raise batch.ContextExhausted("Context size has been exceeded.")
            return {"First sentence.": "Première phrase.", "Second sentence.": "Deuxième phrase."}[text]
        with patch.object(batch, "translate", fake_translate):
            result = batch.translate_cell(item, task)
        self.assertEqual(result["status"], "review")
        self.assertTrue(result["segmented"])
        self.assertEqual(result["text"], "Première phrase. Deuxième phrase.")
        self.assertEqual(result["source_sha256"], task["source_sha256"])

    def test_http_500_context_error_is_recoverable(self):
        from io import BytesIO
        from urllib.error import HTTPError
        error = HTTPError(batch.ENDPOINT, 500, "Internal Server Error", {},
                          BytesIO(b'{"error":{"message":"Context size has been exceeded."}}'))
        with patch.object(batch.OPENER, "open", side_effect=error):
            with self.assertRaises(batch.ContextExhausted):
                batch.translate("Hello", "fr")

    def test_sentence_split_preserves_newline_and_format(self):
        source = "First %1$s.\nSecond %2$s."
        self.assertEqual(batch.split_at_sentence(source), ("First %1$s.", "\n", "Second %2$s."))
        self.assertIsNone(batch.split_at_sentence("A single sentence without a safe split"))

    def test_context_exhaustion_without_split_fails_only_cell(self):
        item = {"id": "roots_ui_short", "english": "Hello", "formatted": True}
        task = {"id": item["id"], "locale": "fr", "source_sha256": batch.source_hash(item), "sensitive": False}
        with patch.object(batch, "translate", side_effect=batch.ContextExhausted("Context size has been exceeded.")):
            result = batch.translate_cell(item, task)
        self.assertEqual(result["status"], "failed")
        self.assertIn("no safe sentence split", result["error"])


if __name__ == "__main__":
    unittest.main()
