#!/usr/bin/env python3
"""Round-trip Roots Android UI translations via the existing local PLaMo server.

Stable identity is the Android resource name, never a file line number.
Only static catalog text is sent to 127.0.0.1. No model or runtime changes.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
import os
import queue
import threading
import time
from pathlib import Path
import re
import sys
from urllib.request import Request, build_opener, ProxyHandler
from urllib.error import HTTPError
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CATALOG = ROOT / "localization/android/catalog.json"
DEFAULT_JOB = ROOT / "localization/android/translations.jsonl"
SERVER = "http://127.0.0.1:8081"
ENDPOINT = SERVER + "/completion"
OPENER = build_opener(ProxyHandler({}))
REQUEST_TIMEOUT = 900

spec = importlib.util.spec_from_file_location("locale_audit", HERE / "check-android-locales.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
MODEL_CODES = {"zh-Hans": "zh-hans", "zh-Hant": "zh-hant", "fil": "tl"}
SCHEMA = 1
PROTECTED = re.compile(r"https?://[^\s,;<>]+(?<![.?!])|roots\+iroh://\S+|(?:[\w-]+\.)+(?:cmd|ps1|gguf|db|xml|java|json)\b|\.axon\b|⇄", re.I)
SENSITIVE = re.compile(r"\b(consent|permission|private messages|publicly|privacy|redistribut|publish|sharing|terms|encrypt|sensitive|delete|erasure)\w*", re.I)
FIXED_IDS = {
    "roots_ui_build_android_cmd_app_installdebug_prootsenabletree",
    "roots_ui_music_science_7_12",
    "roots_ui_tls_label",
}
SOURCE_GROUPS = {
    "OverlayTranslationSettingsActivity.java": "settings",
    "RootsStreamActivity.java": "stream",
    "MeshActivity.java": "mesh",
    "EncounterActivity.java": "encounters",
    "TreeActivity.java": "tree",
    "NetworkExplorerActivity.java": "network",
    "ExternalKnowledgeActivity.java": "external",
    "PoeticMovementActivity.java": "poetic",
    "InferenceHistoryActivity.java": "history",
    "KnowledgeRecordAdapter.java": "records",
    "KnowledgeRecordActions.java": "records",
    "PublicTreePublishing.java": "records",
    "AccessibilityOverlayRenderer.java": "accessibility",
    "OverlayDiagnostics.java": "accessibility",
    "RootsStatusText.java": "live",
}


def rel(path):
    return path.relative_to(ROOT).as_posix()


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def source_hash(item):
    return digest([item["id"], item["english"], item["formatted"]])


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_resources(folder):
    result = {}
    for path in sorted(folder.glob("*.xml")):
        for node in ET.parse(path).getroot():
            key = node.get("name", "")
            if node.tag != "string" or not audit.KEY.fullmatch(key):
                continue
            if key in result:
                raise ValueError(f"Duplicate resource {key} in {path}")
            result[key] = {"text": audit.decode("".join(node.itertext())),
                           "file": rel(path),
                           "formatted": node.get("formatted") != "false"}
    return result


def load_current():
    locales = audit.locales()
    folders = {locale: rel(audit.RES / audit.qualifier(locale)) for locale in locales}
    resources = {locale: read_resources(ROOT / folder) for locale, folder in folders.items()}
    master = audit.read_catalog("values", master_only=True)
    if set(master) != set(resources["en"]) or any(master[k] != resources["en"][k]["text"] for k in master):
        raise ValueError("Move all English UI resources into the canonical master first")
    previous = json.loads(CATALOG.read_text(encoding="utf-8")) if CATALOG.exists() else {"items": []}
    if previous.get("schema", SCHEMA) != SCHEMA:
        raise ValueError("Unsupported catalog schema")
    old = {item["id"]: item for item in previous["items"]}
    if len(old) != len(previous["items"]):
        raise ValueError("Duplicate IDs in catalog")
    references = audit.java_references()
    items = []
    for key, value in master.items():
        prior = old.get(key, {})
        if key in references:
            groups = sorted({SOURCE_GROUPS[ref.split(":", 1)[0]] for ref in references[key]
                             if ref.split(":", 1)[0] in SOURCE_GROUPS})
        else:
            groups = []
        section = prior.get("section", groups[0] if len(groups) == 1 else "common")
        if not re.fullmatch(r"[a-z][a-z0-9_]*", section):
            raise ValueError(f"Invalid section on {key}")
        stale = set(prior.get("stale_locales", []))
        formatted = resources["en"][key]["formatted"]
        if prior and (prior["english"] != value or prior.get("formatted", True) != formatted):
            stale.update(locale for locale in locales if locale != "en" and key in resources[locale])
        stale = sorted(locale for locale in stale if locale != "en" and locale in resources
                       and key in resources[locale])
        items.append({"id": key, "section": section, "english": value,
                      "formatted": formatted, "stale_locales": stale})
    removed = set(old) - set(master)
    if removed:
        print(f"Source IDs removed: {', '.join(sorted(removed))}; obsolete locale resources need review.")
    catalog = {"schema": SCHEMA, "source_file": rel(audit.MASTER),
               "locale_folders": folders, "items": items}
    return catalog, resources, references


def sync(catalog):
    # Preserve stale flags until their individual reviewed translations are imported.
    if not CATALOG.exists() or json.loads(CATALOG.read_text(encoding="utf-8")) != catalog:
        write_json(CATALOG, catalog)


def format_tokens(item, value):
    return Counter(audit.TOKEN.findall(value)) if item["formatted"] else Counter()


def protected_tokens(value):
    return Counter(PROTECTED.findall(value))


def validate(item, text):
    source = item["english"]
    if not isinstance(text, str) or not text.strip():
        return "empty translation"
    if len(text) > max(500, len(source) * 8) or "<|plamo:" in text:
        return "invalid model output"
    if format_tokens(item, source) != format_tokens(item, text):
        return "format placeholders changed"
    if protected_tokens(source) != protected_tokens(text):
        return "URL, command, extension or UI symbol changed"
    if source.count("\n") != text.count("\n"):
        return "line breaks changed"
    return None


def select(catalog, args):
    available = [locale for locale in catalog["locale_folders"] if locale != "en"]
    locales = available if not args.locale or "all" in args.locale else list(dict.fromkeys(args.locale))
    if any(locale not in available for locale in locales):
        raise ValueError("Unknown locale (use Android locale codes in catalog.json)")
    sections = set(args.section or [])
    if sections - {item["section"] for item in catalog["items"]}:
        raise ValueError("Unknown section (run sync to list sections)")
    if args.replace_existing and not sections and not args.locale:
        raise ValueError("Replacing existing translations requires an explicit --section or --locale")
    return locales, sections


def export_job(path, catalog, resources, references, args):
    if path.exists() and not args.overwrite:
        raise ValueError(f"{path} exists. Resume it or choose a different --output.")
    locales, sections = select(catalog, args)
    selected = [item for item in catalog["items"] if not sections or item["section"] in sections]
    tasks = []
    for item in selected:
        key = item["id"]
        for locale in locales:
            prior = resources[locale].get(key)
            if prior and locale not in item["stale_locales"] and not args.replace_existing and not validate(item, prior["text"]):
                continue
            dest = prior["file"] if prior else catalog["locale_folders"][locale] + "/roots_ui_batch_" + item["section"] + ".xml"
            tasks.append({"type": "task", "id": key, "locale": locale,
                          "source_sha256": source_hash(item), "android_file": dest,
                          "previous": prior["text"] if prior else None,
                          "sensitive": bool(SENSITIVE.search(item["english"]))})
    header = {"type": "header", "schema": SCHEMA, "catalog_sha256": digest(catalog),
              "source_file": catalog["source_file"], "locales": locales,
              "sections": sorted(sections), "tasks": len(tasks)}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as out:
        for row in [header, *[dict(item, type="item", source_sha256=source_hash(item),
                                    source_references=sorted(references.get(item["id"], [])),
                                    placeholders=list(format_tokens(item, item["english"]).elements()))
                               for item in selected], *tasks]:
            out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    tmp.replace(path)
    print(f"Exported {len(tasks):,} cells across {len(locales)} target locales to {path}")
    return len(tasks)


def read_job(path, repair=False):
    header = None
    items, tasks, results = {}, {}, {}
    with path.open("rb") as stream:
        while True:
            start = stream.tell()
            raw = stream.readline()
            if not raw:
                break
            try:
                row = json.loads(raw)
            except (UnicodeError, ValueError):
                if repair and not raw.endswith(b"\n") and not stream.read(1):
                    with path.open("r+b") as out:
                        out.truncate(start)
                    print("Removed interrupted final checkpoint.")
                    break
                raise ValueError(f"Invalid JSONL at byte {start}")
            last_record = not raw.endswith(b"\n")
            if last_record:
                if repair:
                    with path.open("ab") as out:
                        out.write(b"\n")
                else:
                    raise ValueError("Incomplete final checkpoint; resume run first")
            kind = row.get("type")
            if kind == "header" and header is None and start == 0:
                header = row
            elif kind == "item":
                if row["id"] in items:
                    raise ValueError("Duplicate item ID")
                items[row["id"]] = row
            elif kind == "task":
                key = (row["id"], row["locale"])
                if key in tasks:
                    raise ValueError("Duplicate task")
                tasks[key] = row
            elif kind == "result":
                key = (row["id"], row["locale"])
                if key not in tasks:
                    raise ValueError("Result without task")
                results[key] = row
            else:
                raise ValueError(f"Unknown or duplicate job record: {kind}")
            if last_record:
                break
    if not header or header.get("schema") != SCHEMA or header.get("tasks") != len(tasks):
        raise ValueError("Invalid job header or task count")
    for (key, locale), task in tasks.items():
        if key not in items or locale not in header["locales"] or task["source_sha256"] != source_hash(items[key]):
            raise ValueError(f"Broken task identity: {key}/{locale}")
    return header, items, tasks, results


def append_result(path, row):
    with path.open("a", encoding="utf-8", newline="\n") as out:
        out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        out.flush()
        os.fsync(out.fileno())


def server_capacity():
    """Use llama-server's real slot count instead of oversubscribing the GPU."""
    for endpoint in ("/props", "/slots"):
        try:
            with OPENER.open(SERVER + endpoint, timeout=5) as response:
                data = json.load(response)
            if endpoint == "/props":
                slots = data.get("total_slots")
                context = data.get("default_generation_settings", {}).get("n_ctx")
            else:
                slots = len(data) if isinstance(data, list) else None
                contexts = [s.get("n_ctx") for s in data if isinstance(s, dict)] if isinstance(data, list) else []
                context = min((n for n in contexts if isinstance(n, int) and n > 0), default=None)
            if isinstance(slots, int) and slots > 0:
                return slots, context if isinstance(context, int) and context > 0 else None
        except (OSError, ValueError, TypeError, AttributeError):
            continue
    return None, None


class ContextExhausted(ValueError):
    """The server could not fit this prompt and its complete translation."""


def is_context_error(message):
    return bool(re.search(r"context size (?:has been |was )?exceeded|"
                          r"exceed(?:s|ed)? (?:the )?(?:maximum )?context|"
                          r"context (?:length|window) (?:exceeded|too small)|"
                          r"prompt (?:is )?too (?:large|long).*context|"
                          r"not enough (?:space|room).*context|"
                          r"failed to find free space in the KV cache|"
                          r"failed to find a memory slot|"
                          r"context/generation boundary", message, re.I))


def translate(source, locale):
    target = MODEL_CODES.get(locale, locale)
    if "<|plamo:" in source:
        raise ValueError("Source contains a reserved model delimiter")
    prompt = ("<|plamo:tag|>dataset<|plamo:msg|>translation<|plamo:tag|>input"
              "<|plamo:key|>lang<|plamo:val|>en<|plamo:msg|>" + source +
              "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>" + target + "<|plamo:msg|>")
    # Native llama.cpp endpoint: -1 means generate until EOS/stop,
    # not a hard-coded 2048-token OpenAI completion budget.
    data = {"prompt": prompt, "n_predict": -1, "temperature": 0,
            "cache_prompt": True, "stream": False, "ignore_eos": False,
            "stop": ["<|plamo:tag|>", "<|plamo:bos|>"]}
    request = Request(ENDPOINT, data=json.dumps(data).encode("utf-8"),
                      headers={"Content-Type": "application/json"})
    try:
        with OPENER.open(request, timeout=REQUEST_TIMEOUT) as response:
            result = json.load(response)
    except HTTPError as error:
        # A shared KV-cache overflow can be HTTP 500, not just HTTP 400.
        # Do not treat unrelated server failures as translation failures.
        detail = error.read(8192).decode("utf-8", errors="replace")
        if is_context_error(detail):
            raise ContextExhausted(detail) from error
        if error.code in (400, 413, 422):
            raise ValueError(f"HTTP {error.code}: {detail}") from error
        raise
    if "error" in result:
        detail = str(result["error"])
        if is_context_error(detail):
            raise ContextExhausted(detail)
        raise ValueError(detail)
    if result.get("truncated") or result.get("stop_type") == "limit" or result.get("stopped_limit"):
        raise ContextExhausted("Model reached its context/generation boundary")
    return result["content"].strip(" \t\r\n")


def masked_translate(item, locale):
    source = item["english"]
    # Reserve exact literals on retries; never infer or reconstruct altered IDs.
    token_pattern = re.compile(audit.TOKEN.pattern + "|" + PROTECTED.pattern + r"|\n", re.I)
    originals = []
    def mask(match):
        originals.append(match.group(0))
        return f"__ROOTS_{len(originals)-1:03d}__"
    masked = token_pattern.sub(mask, source)
    output = translate(masked, locale)
    for index, literal in enumerate(originals):
        marker = f"__ROOTS_{index:03d}__"
        if output.count(marker) != 1:
            raise ValueError(f"Model changed protected token {index}")
        output = output.replace(marker, literal)
    if "__ROOTS_" in output:
        raise ValueError("Unrecognized protection marker")
    return output


def split_at_sentence(source):
    """Find the nearest complete-sentence or line boundary to the midpoint.

    Never cut arbitrary characters, an Android format argument, URL, or
    command. Return the original separator so multiline contracts survive.
    """
    spans = [m.span() for m in PROTECTED.finditer(source)]
    spans.extend(m.span() for m in audit.TOKEN.finditer(source))
    boundaries = []
    for match in re.finditer(r"[ \t]*\r?\n[ \t\r\n]*|(?<=[.!?])[ \t]+", source):
        left = source[:match.start()]
        right = source[match.end():]
        if not left.strip() or not right.strip():
            continue
        if any(a < match.start() < b or a < match.end() < b for a, b in spans):
            continue
        if "\n" not in match.group() and re.search(r"\b(?:e\.g\.|i\.e\.|Mr\.|Mrs\.|Dr\.|vs\.|rev\.|etc\.)$", left, re.I):
            continue
        boundaries.append(match)
    if not boundaries:
        return None
    match = min(boundaries, key=lambda m: abs((m.start() + m.end()) / 2 - len(source) / 2))
    return source[:match.start()], match.group(), source[match.end():]


def complete_translation(item, locale, depth=0):
    """First try the complete string; only split on real context exhaustion.

    Keep n_predict=-1 on every request. A split is a draft translation of
    every source sentence, not a truncation or summary. Mark it for review.
    """
    source = item["english"]
    try:
        translated = translate(source, locale)
        issue = validate(item, translated)
        if issue:
            try:
                translated = masked_translate(item, locale)
                issue = validate(item, translated)
            except ContextExhausted:
                raise
            except ValueError as error:
                issue = str(error)
        if issue == "line breaks changed":
            translated = ("\n" if source.startswith("\n") else "") + translated.strip("\n") + ("\n" if source.endswith("\n") else "")
            issue = validate(item, translated)
        if issue:
            raise ValueError(issue)
        return translated, False
    except ContextExhausted:
        parts = split_at_sentence(source) if depth < 4 else None
        if not parts:
            raise ContextExhausted("Context exhausted and no safe sentence split remains; increase per-slot context")
        left, separator, right = parts
        # Each fragment has its own complete prompt and unlimited output.
        # Validate each before assembling the original stable-ID result.
        a, _ = complete_translation(dict(item, english=left), locale, depth + 1)
        b, _ = complete_translation(dict(item, english=right), locale, depth + 1)
        translated = a + separator + b
        issue = validate(item, translated)
        if issue:
            raise ValueError("Segmented translation: " + issue)
        return translated, True


def translate_cell(item, task):
    ident, locale = task["id"], task["locale"]
    source = item["english"]
    row = {"type": "result", "id": ident, "locale": locale,
           "source_sha256": task["source_sha256"], "status": "failed"}
    if ident in FIXED_IDS:
        row.update(status="fixed", text=source)
        return row
    try:
        translated, segmented = complete_translation(item, locale)
        review = segmented or task["sensitive"] or source.casefold().strip() == translated.casefold().strip()
        row.update(status="review" if review else "draft", text=translated)
        if segmented:
            row["segmented"] = True
    except (ValueError, KeyError, IndexError, TypeError) as error:
        row["error"] = str(error)
    return row


def process_pending(path, pending, workers):
    """Bounded concurrent requests; a single writer preserves JSONL checkpoints.

    Workers pull in catalog-row order. Once a slot finishes, immediately
    enqueue the next cell, rather than waiting for the slowest language.
    """
    work = queue.Queue()
    done = queue.Queue()
    stop = threading.Event()
    for item, task in pending:
        work.put((item, task))

    def worker():
        while not stop.is_set():
            try:
                item, task = work.get_nowait()
            except queue.Empty:
                return
            try:
                row = translate_cell(item, task)
                done.put((row, None))
            except Exception as error:
                stop.set()
                done.put((None, error))
                return

    # Daemon threads allow Ctrl+C to return promptly even if a long response
    # is still running on the server. Only the main thread writes checkpoints.
    for _ in range(workers):
        threading.Thread(target=worker, daemon=True, name="RootsLocaleWorker").start()
    accepted = failed = completed = 0
    started = time.monotonic()
    try:
        while completed < len(pending):
            try:
                # On Windows an indefinite Queue.get can suppress Ctrl+C.
                row, error = done.get(timeout=0.25)
            except queue.Empty:
                continue
            if error is not None:
                print(f"Local service request failed: {error}. Check PLaMo and rerun to resume.", file=sys.stderr)
                return accepted, failed, 2
            append_result(path, row)
            completed += 1
            if row["status"] == "failed":
                failed += 1
            else:
                accepted += 1
            rate = completed / max(time.monotonic() - started, .001)
            print(f"[{completed}/{len(pending)}] {row['locale']} {row['id']}: {row['status']}"
                  f" ({rate:.2f} cells/s)" + (f" — {row['error']}" if "error" in row else ""), flush=True)
    finally:
        stop.set()
    return accepted, failed, 0


def run_job(path, catalog, args):
    header, _, tasks, results = read_job(path, repair=True)
    current = {item["id"]: item for item in catalog["items"]}
    locales, sections = select(catalog, args)
    selected_locales = set(locales)
    if args.locale and not selected_locales.intersection(header["locales"]):
        raise ValueError("Selected locale is not in the existing job; export another job")
    pending = []
    stale = 0
    for key, task in tasks.items():
        ident, locale = key
        if locale not in selected_locales:
            continue
        item = current.get(ident)
        if not item or source_hash(item) != task["source_sha256"]:
            stale += 1
            continue
        if sections and item["section"] not in sections:
            continue
        if results.get(key, {}).get("status") in {"draft", "review", "fixed"}:
            continue
        pending.append((item, task))
    remaining = len(pending)
    if args.limit:
        pending = pending[:args.limit]
    if not pending:
        print(f"No pending cells. Source changed: {stale:,}. Return {path}")
        return 1 if stale else 0
    slots, context = server_capacity()
    requested = args.workers or slots or 1
    workers = min(requested, slots or requested, len(pending))
    print(f"{remaining:,} pending cells; {workers} concurrent requests "
          f"(server slots: {slots if slots is not None else 'unknown'}; "
          f"context per slot: {context if context is not None else 'unknown'}).")
    if slots is not None and requested > slots:
        print(f"Requested {requested} workers, but the running server only has {slots} slots.")
    if workers == 1:
        print("For faster batching, restart the host with launch-translation-batch.cmd.")
    if context is not None and context < 4096:
        print("Small slot context: use launch-translation-batch.cmd for independent 8192-token slots.")
    elif slots is not None and slots > 1:
        print("Use launch-translation-batch.cmd for a reserved context per slot; ordinary auto-slot launches may share the KV cache.")
    print("Context overflow retries use complete sentences; successful split results are flagged for review.")
    print("No output token cap. Ctrl+C is safe; rerun the same command to resume.", flush=True)
    accepted, failed, error_code = process_pending(path, pending, workers)
    print(f"Accepted {accepted:,}; failed {failed:,}; source changed {stale:,}. Return {path}")
    return error_code or (1 if failed or stale else 0)


def android_text(value):
    # ElementTree handles XML entities. Android needs separate escape syntax.
    return '"' + value.replace("\\", "\\\\").replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t").replace("'", "\\'").replace('"', '\\"') + '"'


def prepare_resource_file(path, edits):
    if path.exists():
        parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
        root = ET.parse(path, parser=parser).getroot()
    else:
        root = ET.Element("resources")
    if root.tag != "resources":
        raise ValueError(f"Not an Android resources file: {path}")
    nodes = {node.get("name"): node for node in root if node.tag == "string"}
    for item, text in edits:
        ident = item["id"]
        node = nodes.get(ident)
        if node is None:
            node = ET.SubElement(root, "string", {"name": ident})
            nodes[ident] = node
        elif len(node):
            raise ValueError(f"Refusing to replace styled XML resource {ident}")
        if item["formatted"]:
            node.attrib.pop("formatted", None)
        else:
            node.set("formatted", "false")
        node.text = android_text(text)
    ET.indent(root, space="    ")
    return ET.tostring(root, encoding="utf-8", xml_declaration=True) + b"\n"


def import_job(path, catalog, resources, args):
    _, _, tasks, results = read_job(path)
    current = {item["id"]: item for item in catalog["items"]}
    locales, sections = select(catalog, args)
    edits = defaultdict(list)
    applied = []
    counts = Counter()
    for key, task in tasks.items():
        ident, locale = key
        if locale not in locales:
            continue
        item = current.get(ident)
        if not item or source_hash(item) != task["source_sha256"]:
            counts["source_changed"] += 1
            continue
        if sections and item["section"] not in sections:
            continue
        row = results.get(key, {})
        if row.get("status") not in {"draft", "review", "fixed"}:
            counts["unfinished"] += 1
            continue
        if row.get("source_sha256") != source_hash(item) or validate(item, row.get("text")):
            counts["invalid"] += 1
            continue
        if (row["status"] == "review" or task["sensitive"] or (item["id"] not in FIXED_IDS and item["english"].casefold().strip() == row["text"].casefold().strip())) and not args.accept_review:
            counts["review_required"] += 1
            continue
        prior = resources[locale].get(ident)
        if prior and prior["text"] == row["text"] and prior["formatted"] == item["formatted"]:
            # Already installed is idempotent; clear a stale marker only if the
            # job was actually based on that existing value or its replacement.
            if prior["file"] == task["android_file"]:
                applied.append((item, locale))
            counts["already_present"] += 1
            continue
        expected = prior["file"] if prior else catalog["locale_folders"][locale] + "/roots_ui_batch_" + item["section"] + ".xml"
        if expected != task["android_file"] or (prior["text"] if prior else None) != task["previous"]:
            counts["destination_changed"] += 1
            continue
        if prior and locale not in item["stale_locales"] and not args.replace_existing and not validate(item, prior["text"]):
            counts["replacement_requires_flag"] += 1
            continue
        # Destination is derived from the current trusted resource tree,
        # not an arbitrary path supplied by an imported job.
        dest = ROOT / expected
        if dest.resolve().parent != (ROOT / catalog["locale_folders"][locale]).resolve():
            raise ValueError("Destination escaped the locale folder")
        edits[dest].append((item, row["text"]))
        applied.append((item, locale))
        counts["ready"] += 1
    print("Import review:", dict(sorted(counts.items())), f"across {len(edits)} Android files")
    if not args.apply:
        print("Preview only. Review translations, then use --apply (and --accept-review where appropriate).")
        return 0
    # Validate all destination documents before modifying any file.
    prepared = {dest: prepare_resource_file(dest, values) for dest, values in edits.items()}
    for dest, content in prepared.items():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        tmp.write_bytes(content)
        tmp.replace(dest)
    for item, locale in applied:
        if locale in item["stale_locales"]:
            item["stale_locales"].remove(locale)
    sync(catalog)
    print(f"Installed {counts['ready']} reviewed resource values; no other keys replaced.")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["sync", "export", "run", "import"], nargs="?", default="run")
    parser.add_argument("--output", type=Path, default=DEFAULT_JOB, help="Round-trip JSONL job file")
    parser.add_argument("--locale", action="append", help="Android locale, repeatable; default all 42 non-English variants")
    parser.add_argument("--section", action="append", help="Catalog section, repeatable")
    parser.add_argument("--limit", type=int, default=0, help="Stop after this many translation cells (0 = all)")
    parser.add_argument("--workers", type=int, default=0, help="Concurrent language requests (0 = detect running server slots)")
    parser.add_argument("--timeout", type=int, default=900, help="HTTP read timeout in seconds, not an output token limit")
    parser.add_argument("--replace-existing", action="store_true", help="Explicitly request replacement of selected existing translations")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing job during export")
    parser.add_argument("--apply", action="store_true", help="Write reviewed import to Android XML")
    parser.add_argument("--accept-review", action="store_true", help="Include reviewed sensitive/identical translations on import")
    args = parser.parse_args()
    if args.limit < 0 or args.workers < 0 or args.timeout <= 0:
        parser.error("--limit and --workers must be nonnegative; --timeout must be positive")
    global REQUEST_TIMEOUT
    REQUEST_TIMEOUT = args.timeout
    catalog, resources, refs = load_current()
    sync(catalog)
    if args.action == "sync":
        for section, count in sorted(Counter(item["section"] for item in catalog["items"]).items()):
            print(f"{section}: {count}")
        for locale in catalog["locale_folders"]:
            present = sum(1 for item in catalog["items"] if item["id"] in resources[locale]
                          and locale not in item["stale_locales"] and not validate(item, resources[locale][item["id"]]["text"]))
            print(f"{locale}: {present}/{len(catalog['items'])} structurally valid, current")
        return 0
    if args.action == "export":
        export_job(args.output, catalog, resources, refs, args)
        return 0
    if args.action == "import":
        return import_job(args.output, catalog, resources, args)
    if not args.output.exists():
        export_job(args.output, catalog, resources, refs, args)
    return run_job(args.output, catalog, args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nStopped. Completed results are saved; rerun to resume.")
        sys.exit(130)
    except (ValueError, OSError, ET.ParseError, KeyError, TypeError) as error:
        print(f"Localization error: {error}", file=sys.stderr)
        sys.exit(2)
