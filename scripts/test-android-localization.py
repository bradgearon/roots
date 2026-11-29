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


if __name__ == "__main__":
    unittest.main()
