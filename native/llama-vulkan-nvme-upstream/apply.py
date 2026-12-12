#!/usr/bin/env python3
"""Prepare a standalone llama.cpp change on a pristine pinned checkout."""
import argparse
import json
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
MANIFEST = json.loads((HERE / "source-edits.json").read_text(encoding="utf-8"))
BRANDED = re.compile(r"\bwds\b|wds[_-]|\broots\b", re.I)


def git(source, *args):
    return subprocess.check_output(["git", "-C", str(source), *args])


def read(path):
    return path.read_text(encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="clean llama.cpp checkout at the pinned commit")
    parser.add_argument("--patch", type=Path, help="write a standard git apply patch outside the checkout")
    parser.add_argument("--check", action="store_true", help="validate all edits without writing anything")
    args = parser.parse_args()
    source = args.source.resolve()
    if git(source, "rev-parse", "HEAD").decode().strip() != MANIFEST["base_commit"]:
        parser.error("checkout must be at the manifest base commit")
    if git(source, "status", "--porcelain", "--untracked-files=all"):
        parser.error("checkout must be clean; use a separate clone")
    if args.patch and args.patch.resolve().is_relative_to(source):
        parser.error("patch output must be outside the checkout")

    changes = {}
    for edit in MANIFEST["edits"]:
        name = edit["path"]
        before, after = edit["before"], edit["after"]
        original = changes[name] if name in changes else read(source / name)
        if original.count(before) != 1:
            raise RuntimeError(f"Expected exactly one anchor in {name}: {before[:120]}")
        if BRANDED.search(after):
            raise RuntimeError(f"Project-specific name in edit to {name}")
        changes[name] = original.replace(before, after, 1)
    for item in MANIFEST["append"]:
        name = item["path"]
        text = item["text"]
        if BRANDED.search(text):
            raise RuntimeError(f"Project-specific name in append to {name}")
        original = changes[name] if name in changes else read(source / name)
        changes[name] = original.rstrip("\n") + "\n" + text
    added = []
    for name, target in MANIFEST["files"].items():
        if (source / target).exists() or target in changes:
            raise RuntimeError(f"Refusing to overwrite {target}")
        content = read(HERE / "src" / name)
        if BRANDED.search(content) or BRANDED.search(target):
            raise RuntimeError(f"Project-specific name in {target}")
        changes[target] = content
        added.append(target)

    print(f"Validated {len(MANIFEST['edits'])} anchors, {len(added)} new files, {len(changes)} total files.")
    if args.check:
        return
    for name, content in changes.items():
        (source / name).write_bytes(content.encode("utf-8"))

    # Intent-to-add includes new source files in a normal git diff without
    # staging the content or committing anything.
    git(source, "add", "-N", "--", *added)
    git(source, "diff", "--check", "HEAD")
    patch = git(source, "diff", "--binary", "--full-index", "--no-ext-diff", "HEAD")
    for line in patch.decode("utf-8").splitlines():
        if line.startswith("+") and not line.startswith("+++") and BRANDED.search(line):
            raise RuntimeError(f"Project-specific name in generated diff: {line}")
    if args.patch:
        args.patch.resolve().write_bytes(patch)
        print(f"Patch written to {args.patch.resolve()}")


if __name__ == "__main__":
    main()
