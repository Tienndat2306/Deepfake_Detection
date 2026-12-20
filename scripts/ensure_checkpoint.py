"""Download pretrained checkpoint into checkpoints/ if missing and CHECKPOINT_URL is set."""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path
from urllib.parse import urlparse


def ensure_checkpoint() -> Path | None:
    explicit = (os.environ.get("CHECKPOINT_PATH") or "").strip()
    if explicit and Path(explicit).is_file():
        return Path(explicit)

    ckpt_dir = Path("checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(ckpt_dir.glob("*.pth"))
    if existing:
        print(f"Using existing checkpoint: {existing[0]}")
        return existing[0]

    url = (os.environ.get("CHECKPOINT_URL") or "").strip()
    if not url:
        print("No local checkpoint found and CHECKPOINT_URL is empty; skipping download.")
        return None

    filename = Path(urlparse(url).path).name or "model.pth"
    target = ckpt_dir / filename
    tmp_target = ckpt_dir / f"{filename}.tmp"
    print(f"Downloading checkpoint from {url} -> {target} ...")
    urllib.request.urlretrieve(url, tmp_target)
    tmp_target.replace(target)
    print(f"Downloaded checkpoint ({target.stat().st_size / (1024 * 1024):.2f} MB).")
    return target


if __name__ == "__main__":
    ensure_checkpoint()
