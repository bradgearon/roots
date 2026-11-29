#!/usr/bin/env python3
"""Draft missing static UI translations using the already-running local PLaMo server.

Never downloads, replaces, starts, or changes a model. Never sends anything
outside the loopback interface. By default produces review files, not APK inputs.
"""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import re
import sys
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError
from xml.sax.saxutils import escape
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("locale_audit", HERE / "check-android-locales.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
ROOT = HERE.parent
DRAFTS = ROOT / "localization/android-drafts"
ENDPOINT = "http://127.0.0.1:8081/v1/completions"
MODEL_CODES = {"zh-Hans": "zh-hans", "zh-Hant": "zh-hant", "fil": "tl"}
PROTECTED = re.compile(r"https?://[^\s,;]+(?<![.?!])|\b[\w-]+\.(?:cmd|ps1|gguf|db)\b", re.I)
SENSITIVE = re.compile(r"\b(consent|permission|private messages|publicly|privacy|redistribut|publish|sharing|terms|encrypt|sensitive|delete|erasure)\w*", re.I)


def android_text(value):
    value = value.replace("\\", "\\\\").replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
    value = value.replace("'", "\\'").replace('"', '\\"')
    return '"' + escape(value) + '"'


def write_xml(path, values, source):
    lines = ['<?xml version="1.0" encoding="utf-8"?>', "<resources>",
             "    <!-- Generated draft translations. Review for meaning before release. -->"]
    for key, value in sorted(values.items()):
        # Preserve the English string's formatting contract.
        formatted = ' formatted="false"' if "%" in source[key] and not audit.placeholders(source[key]) else ""
        lines.append(f'    <string name="{key}"{formatted}>{android_text(value)}</string>')
    lines.append("</resources>")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_draft(path):
    if not path.exists():
        return {}
    return {node.attrib["name"]: audit.decode("".join(node.itertext()))
            for node in ET.parse(path).getroot() if node.tag == "string"}


def validate(source, result):
    if not result or len(result) > max(500, len(source)*8):
        return False
    if "<|plamo:" in result or audit.placeholders(source) != audit.placeholders(result):
        return False
    if Counter(PROTECTED.findall(source)) != Counter(PROTECTED.findall(result)):
        return False
    if len(source) > 20 and source.casefold().strip() == result.casefold().strip():
        return False  # do not count an English echo as a translated sentence
    return True


def translate(source, locale):
    target = MODEL_CODES.get(locale, locale)
    prompt = ("<|plamo:tag|>dataset<|plamo:msg|>translation<|plamo:tag|>input"
              "<|plamo:key|>lang<|plamo:val|>en<|plamo:msg|>" + source +
              "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>" + target + "<|plamo:msg|>")
    payload = json.dumps({"model": "plamo-3-translate", "prompt": prompt,
                          "temperature": 0, "max_tokens": 2048, "stream": False,
                          "stop": ["<|plamo:tag|>", "<|plamo:bos|>"]}).encode()
    request = Request(ENDPOINT, data=payload, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=90) as response:
        result = json.load(response)["choices"][0]["text"].strip()
    return result if validate(source, result) else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--locale", action="append", required=True,
                        help="Locale to draft (repeatable, or 'all')")
    parser.add_argument("--key", help="Draft only keys containing this substring")
    parser.add_argument("--limit", type=int, default=0, help="Maximum requests; 0 means no limit")
    parser.add_argument("--include-sensitive", action="store_true",
                        help="Include consent/sharing/security text in review drafts only")
    parser.add_argument("--apply-reviewed", action="store_true",
                        help="Copy existing reviewed drafts into Android resources, without invoking the model")
    parser.add_argument("--dry-run", action="store_true", help="Show the number of eligible missing entries")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be nonnegative")
    available = [x for x in audit.locales() if x != "en"]
    selected = available if "all" in args.locale else list(dict.fromkeys(args.locale))
    if any(x not in available for x in selected):
        parser.error("Unknown non-English locale")
    source = audit.read_catalog("values", master_only=True)
    attempted = accepted = 0
    for locale in selected:
        folder = audit.qualifier(locale)
        existing = audit.read_catalog(folder)
        draft_path = DRAFTS / (locale + ".xml")
        drafts = read_draft(draft_path)
        # Never replace existing resources, and discard drafts with a changed
        # format contract or invalid protected literal.
        drafts = {k: v for k, v in drafts.items()
                  if k in source and k not in existing and validate(source[k], v)}
        eligible = [k for k, v in source.items()
                    if k not in existing and (not args.key or args.key in k)
                    and (args.include_sensitive or not SENSITIVE.search(v))]
        if args.dry_run:
            print(f"{locale}: {len(eligible)} eligible missing; {len(drafts)} draft entries")
            continue
        if args.apply_reviewed:
            path = audit.RES / folder / "roots_ui_reviewed.xml"
            reviewed = read_draft(path)
            added = {k: v for k, v in drafts.items() if k in eligible}
            reviewed.update(added)
            if added:
                write_xml(path, reviewed, source)
            print(f"{locale}: applied {len(added)} reviewed translations; original resources unchanged")
            continue
        for key in eligible:
            if key in drafts:
                continue
            if args.limit and attempted >= args.limit:
                print(f"Request limit reached: {attempted} attempted, {accepted} accepted")
                return 0
            attempted += 1
            try:
                value = translate(source[key], locale)
            except (OSError, URLError, HTTPError, KeyError, ValueError, TimeoutError) as error:
                print(f"Local PLaMo request failed: {error}", file=sys.stderr)
                return 2
            if value is None:
                print(f"{locale} {key}: rejected (empty/echo/placeholder/protected text)")
                continue
            drafts[key] = value
            accepted += 1
            # Checkpoint after each successful string for safe resume.
            write_xml(draft_path, drafts, source)
            print(f"{locale} {key}: draft saved", flush=True)
    print(f"Done: {attempted} attempted, {accepted} accepted. Review {DRAFTS} before applying.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
