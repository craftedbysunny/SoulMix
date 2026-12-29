#!/usr/bin/env python3
"""Fetch only exact previously pinned original checkpoints and configuration.
No model cards, external audio or demo material. No binary is stored in Git."""
import argparse
import hashlib
from pathlib import Path
import time
import urllib.request

CUE_REV = "caca89ab48f3187a98beb0fdf782e7f0626dcad2"
PROCESSOR_REV = "1d5f47bd3bdd2c4bbfa585418ffe6da5028b4c0b"
CUE_SHA = "195b80f5c94e4b424b417a7c04e0aac238082c584ddcb65d01be8a97c69cadd3"
DEMUCS_SHA = "8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4"
DEMUCS_NAME = "955717e8-8726e21a.th"
FILES = (
    (f"https://huggingface.co/disco-eth/cue-detr/resolve/{CUE_REV}/config.json",
     "cue-detr/config.json", None),
    (f"https://huggingface.co/disco-eth/cue-detr/resolve/{CUE_REV}/model.safetensors",
     "cue-detr/model.safetensors", CUE_SHA),
    (f"https://huggingface.co/facebook/detr-resnet-50/resolve/{PROCESSOR_REV}/preprocessor_config.json",
     "cue-processor/preprocessor_config.json", None),
    (f"https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/{DEMUCS_NAME}",
     f"torch/hub/checkpoints/{DEMUCS_NAME}", DEMUCS_SHA),
)

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()

def fetch(root):
    for url, name, expected in FILES:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_file() and (expected is None or sha256(path) == expected):
            print(f"Using pinned {name}", flush=True)
            continue
        tmp = path.with_suffix(path.suffix + ".part")
        for attempt in range(4):
            try:
                request = urllib.request.Request(url, headers={"User-Agent": "SoulStream-original-automix-build/1"})
                with urllib.request.urlopen(request, timeout=120) as src, open(tmp, "wb") as dest:
                    while True:
                        block = src.read(1024*1024)
                        if not block:
                            break
                        dest.write(block)
                if expected and sha256(tmp) != expected:
                    raise RuntimeError(f"Pinned checkpoint SHA-256 mismatch: {name}")
                tmp.replace(path)
                print(f"Verified {name}: {sha256(path)}", flush=True)
                break
            except Exception:
                tmp.unlink(missing_ok=True)
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, type=Path)
    args = ap.parse_args()
    fetch(args.models.resolve())
