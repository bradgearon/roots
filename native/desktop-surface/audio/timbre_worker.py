#!/usr/bin/env python3
"""Persistent, local Timbre-Whisper caption worker for authorized single-speaker PCM."""
from __future__ import annotations

import argparse
import base64
import contextlib
import json
import os
import re
import sys
from pathlib import Path

RATE = 16000
MIN_BYTES = 5 * RATE * 2
MAX_BYTES = 15 * RATE * 2
REVISION = re.compile(r"[0-9a-f]{40}")

# Use only perceptual acoustic tags. Ignore inferred age, identity, health,
# personality, language, wear and any free-form instructions in the caption.
QUALITIES = set("""
soprano mezzo alto contralto tenor baritone bass high low mid medium pitch
bright brightness clear dark shiny dull warm cold airy breathy breathiness
harsh harshness rough roughness smooth nasal nasality touch tense tension
pressed relaxed head chest mixed resonance resonant thin thick heavy light
weight wobble stable stability unstable soft hard crisp mellow husky raspy
""".split())
MODIFIERS = set("""
slight slightly mild mildly moderate moderately very strong strongly extreme
extremely subtle subtly noticeable noticeably predominantly mostly more less
some somewhat fairly quite range register voice vocal
""".split())


def acoustic_prompt(caption):
    tags = []
    # Model card format: comma-separated underscore tags followed by prose.
    for raw in caption.split(","):
        tag = raw.strip()
        if not re.fullmatch(r"[a-z][a-z0-9_]{1,63}", tag):
            break
        words = tag.split("_")
        if words[0] in ("male", "female"):
            words = words[1:]
        if (words and set(words) <= QUALITIES | MODIFIERS
                and set(words) & QUALITIES):
            value = " ".join(words)
            if value not in tags:
                tags.append(value)
    prompt = ", ".join(tags)
    if not prompt or len(prompt) > 512:
        raise ValueError("no usable acoustic tags")
    return prompt


class Analyzer:
    def __init__(self, path, revision, device):
        self.path = Path(path).resolve(strict=True)
        if (not self.path.is_dir() or not (self.path / "config.json").is_file()
                or not REVISION.fullmatch(revision) or self.path.name != revision):
            raise ValueError("explicit pinned Timbre-Whisper snapshot directory required")
        self.device = device
        self.processor = self.model = None

    def analyze(self, pcm):
        import numpy as np
        import torch
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        # Reject near-silence, excessive clipping and mostly empty clips. These
        # checks do not claim to detect overlap or perform speaker diarization.
        chunks = samples[:samples.size // 320 * 320].reshape(-1, 320)
        energy = np.sqrt(np.mean(chunks * chunks, axis=1))
        if np.mean(energy >= 0.003) < 0.35 or np.mean(np.abs(samples) >= 0.999) > 0.02:
            raise ValueError("unusable source audio")
        if self.model is None:
            from transformers import WhisperProcessor, WhisperForConditionalGeneration
            self.processor = WhisperProcessor.from_pretrained(str(self.path), local_files_only=True)
            self.model = WhisperForConditionalGeneration.from_pretrained(
                str(self.path), local_files_only=True).to(self.device).eval()
        inputs = self.processor(samples, sampling_rate=RATE, return_tensors="pt")
        with torch.inference_mode():
            ids = self.model.generate(
                input_features=inputs.input_features.to(self.device),
                language="en", task="transcribe", return_timestamps=False,
                do_sample=False, max_new_tokens=256)
        caption = self.processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
        return acoustic_prompt(caption)


def serve(source, sink, analyzer):
    for line in source:
        try:
            request = json.loads(line)
            if not isinstance(request, dict) or set(request) != {"pcm"}:
                raise ValueError("invalid request")
            encoded = request["pcm"]
            if not isinstance(encoded, str) or len(encoded) > MAX_BYTES * 4 // 3 + 8:
                raise ValueError("invalid PCM size")
            pcm = base64.b64decode(encoded, validate=True)
            if len(pcm) % 2 or not MIN_BYTES <= len(pcm) <= MAX_BYTES:
                raise ValueError("invalid PCM size")
            # Preserve stdout as a protocol-only channel; do not log source data.
            with contextlib.redirect_stdout(sys.stderr):
                prompt = analyzer.analyze(pcm)
            reply = {"ok": True, "designPrompt": prompt}
        except Exception:
            reply = {"ok": False, "error": "timbre_unavailable"}
        sink.write(json.dumps(reply) + "\n")
        sink.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda:0"])
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    serve(sys.stdin, sys.stdout, Analyzer(args.model_dir, args.revision, args.device))


if __name__ == "__main__":
    main()
