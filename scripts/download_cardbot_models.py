#!/usr/bin/env python3
"""Download the 4 pretrained cardbot ONNX card-play models (~18.5 MB total, Apache-2.0) into models/onnx/.

Trained from scratch via self-play in https://github.com/frigoow/bridge-bot
using https://github.com/frigoow/cardbot-framework.
"""

from __future__ import annotations

import hashlib
import os
import sys
import urllib.request
from pathlib import Path

RELEASE_URL = "https://github.com/frigoow/bridge-bot/releases/download/v1.0"

MODELS = [
    "cardbot_fast_suit.onnx",
    "cardbot_fast_nt.onnx",
    "cardbot_belief_suit.onnx",
    "cardbot_belief_nt.onnx",
]


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else (repo_root / "models" / "onnx")
    out_dir.mkdir(parents=True, exist_ok=True)

    for name in MODELS:
        dst = out_dir / name
        if dst.exists() and dst.stat().st_size > 100_000:
            print(f"[skip] {dst} already exists ({dst.stat().st_size / 1e6:.2f} MB)")
            continue
        url = f"{RELEASE_URL}/{name}"
        tmp = dst.with_suffix(".onnx.tmp")
        print(f"[get ] {url} -> {dst}")
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, dst)
        sha = hashlib.sha256(dst.read_bytes()).hexdigest()[:12]
        print(f"[ ok ] {name} ({dst.stat().st_size / 1e6:.2f} MB, sha256={sha}...)")

    print("All cardbot ONNX models ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
