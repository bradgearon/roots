#!/usr/bin/env python3
"""Audit Roots UI resources; no Android SDK or third-party packages needed."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1] / "android/contextual-overlay/src/main"
RES = ROOT / "res"
MASTER = RES / "values/roots_ui_catalog.xml"
ANDROID = "{http://schemas.android.com/apk/res/android}"
TOKEN = re.compile(r"%(?:\d+\$)?[-#+ 0,(<]*\d*(?:\.\d+)?[tT]?[a-zA-Z%]")
KEY = re.compile(r"(?:roots_ui_|context_overlay_)[a-z0-9_]+")
JAVA_STRING = re.compile(r'"(?:\\.|[^"\\])*"')
DISPLAY = re.compile(r"(?:\.(?:setText|setHint|setTitle|setMessage|setError|setContentDescription|setContentTitle|setContentText|setPositiveButton|setNegativeButton|setNeutralButton)\(|RootsUi\.(?:text|header|action|section)\(|\bbutton\(|\btoast\(|Toast\.makeText\()")


def qualifier(locale):
    return {"en": "values", "zh-Hans": "values-b+zh+Hans",
            "zh-Hant": "values-b+zh+Hant", "he": "values-iw",
            "id": "values-in", "fil": "values-b+fil",
            "ceb": "values-b+ceb"}.get(locale, "values-" + locale)


def decode(value):
    # Android quoting preserves whitespace; XML parsing alone does not decode
    # the Android resource escape syntax.
    value = value or ""
    if value.startswith('"') and value.endswith('"'):
        value = value[1:-1]
    escapes = {"n": "\n", "r": "\r", "t": "\t", "'": "'", '"': '"',
               "\\": "\\", "@": "@", "?": "?"}
    return re.sub(r"\\(u[0-9a-fA-F]{4}|.)",
                  lambda m: chr(int(m[1][1:], 16)) if m[1].startswith("u") and len(m[1]) == 5
                  else escapes.get(m[1], m[0]), value)


def placeholders(value):
    return Counter(token for token in TOKEN.findall(value) if token != "%%")


def locales():
    result = [x.attrib[ANDROID + "name"] for x in
              ET.parse(RES / "xml/roots_ui_locales.xml").getroot()]
    if len(result) != 43 or len(set(result)) != 43 or "en" not in result:
        raise ValueError("Expected 43 unique locale variants including en")
    return result


def read_catalog(folder, master_only=False):
    result = {}
    paths = [MASTER] if master_only else sorted((RES / folder).glob("*.xml"))
    for path in paths:
        for item in ET.parse(path).getroot():
            key = item.get("name", "")
            if item.tag != "string" or not KEY.fullmatch(key):
                continue
            if key in result:
                raise ValueError(f"Duplicate string {key} in {path}")
            result[key] = decode("".join(item.itertext()))
    return result


def status_for(key, english, translated):
    if key not in translated or not translated[key].strip():
        return "missing"
    if placeholders(english[key]) != placeholders(translated[key]):
        return "placeholder mismatch"
    # Same-language spelling may legitimately be identical (brand, protocol,
    # technical term); expose it for review, don't count it as a missing key.
    if english[key] == translated[key]:
        return "same as English"
    return "present"


def java_references():
    used = {}
    for path in sorted((ROOT / "java").rglob("*.java")):
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for key in re.findall(r"\bR\.string\.((?:roots_ui_|context_overlay_)[a-z0-9_]+)", line):
                used.setdefault(key, set()).add(f"{path.name}:{line_no}")
    for path in [ROOT / "AndroidManifest.xml", *sorted((RES / "xml").glob("*.xml"))]:
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for key in re.findall(r"@string/((?:roots_ui_|context_overlay_)[a-z0-9_]+)", line):
                used.setdefault(key, set()).add(f"{path.name}:{line_no}")
    return used


def hardcoded_candidates():
    """Heuristic review queue, not proof that every displayed string is found.
    Dynamic report builders and user/model content require human inspection."""
    candidates = []
    for path in sorted((ROOT / "java").rglob("*.java")):
        for num, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not DISPLAY.search(line) or line.lstrip().startswith("//"):
                continue
            for value in JAVA_STRING.findall(line):
                raw = value[1:-1].strip()
                if not re.search(r"[A-Za-z]{2}", raw):
                    continue
                if raw in {"Roots", "Roots Mesh", "Roots Encounters", "FunctionGemma", "CPU", "PLaMo"}:
                    continue
                if raw.startswith(("http://", "https://", "roots+iroh://", "/ip4/")):
                    continue
                candidates.append((f"{path.name}:{num}", raw))
    return candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--locale", help="Inspect a single locale, e.g. ja or zh-Hant")
    parser.add_argument("--missing", action="store_true", help="List missing/malformed keys and source references")
    parser.add_argument("--csv", type=Path, help="Write one review matrix with English and every selected translation; missing cells stay empty")
    parser.add_argument("--source-audit", action="store_true", help="List remaining potential hardcoded display strings")
    parser.add_argument("--report-only", action="store_true", help="Return success for incomplete coverage (malformed catalogs still fail)")
    args = parser.parse_args()
    all_locales = locales()
    selected = [args.locale] if args.locale else all_locales
    if any(locale not in all_locales for locale in selected):
        parser.error("Unknown locale; use one from roots_ui_locales.xml")
    english = read_catalog("values", master_only=True)
    if read_catalog("values") != english:
        raise ValueError("Every English UI resource must live in roots_ui_catalog.xml")
    if not english or any(not v.strip() for v in english.values()):
        raise ValueError("English master is empty or contains blank strings")
    used = java_references()
    unknown = set(used) - set(english)
    if unknown:
        raise ValueError(f"Undefined resource references: {sorted(unknown)}")
    total_bad = 0
    translations = {}
    print(f"English master: {len(english)} keys; {len(used)} referenced in Java or Android XML")
    for locale in selected:
        translated = read_catalog(qualifier(locale))
        translations[locale] = translated
        extra = set(translated) - set(english)
        if extra:
            raise ValueError(f"{locale} has obsolete keys: {sorted(extra)}")
        statuses = {key: status_for(key, english, translated) for key in english}
        counts = Counter(statuses.values())
        bad = counts["missing"] + counts["placeholder mismatch"]
        total_bad += bad
        print(f"{locale:8} {len(english)-bad:4}/{len(english)} present "
              f"({(len(english)-bad)/len(english):.1%}); "
              f"{counts['missing']} missing, {counts['placeholder mismatch']} bad formats, "
              f"{counts['same as English']} identical")
        if args.missing:
            for key, state in statuses.items():
                if state in ("missing", "placeholder mismatch"):
                    print(f"  {state}: {key}  {', '.join(sorted(used.get(key, ())))}")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["key", "English", "source references"] +
                            [field for locale in selected if locale != "en"
                             for field in (locale, locale + " status")])
            for key, value in english.items():
                row = [key, value, "; ".join(sorted(used.get(key, ())))]
                for locale in selected:
                    if locale == "en":
                        continue
                    row += [translations[locale].get(key, ""),
                            status_for(key, english, translations[locale])]
                # Guard against spreadsheet formula interpretation of translated
                # text or status labels. Do not modify the Android resources.
                writer.writerow([("'" + cell) if cell.startswith(("=", "+", "-", "@", "\t", "\r")) else cell
                                 for cell in row])
        print(f"Review matrix: {args.csv}")
    if args.source_audit:
        candidates = hardcoded_candidates()
        print(f"\nPotential remaining raw display literals: {len(candidates)} (heuristic)")
        for location, value in candidates:
            print(f"  {location}: {value}")
    print(f"\nMissing or malformed translation cells: {total_bad}")
    return 0 if not total_bad or args.report_only else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, ET.ParseError, OSError) as error:
        print(f"Catalog error: {error}", file=sys.stderr)
        sys.exit(2)
