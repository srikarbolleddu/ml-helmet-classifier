"""Download the trained model (a GitHub Release asset, ~60 MB) and check it against the sha256 in
app/model_artifacts/manifest.json. Standard library only, so the Lambda image build can run it.

    python scripts/fetch_model.py [ARTIFACT_DIR]   # skips the download if the file is already right
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACTS = ROOT / "app" / "model_artifacts"
REPO = "srikarbolleddu/ml-helmet-classifier"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    artifacts = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ARTIFACTS
    manifest = json.loads((artifacts / "manifest.json").read_text())
    target = artifacts / "model.onnx"
    if target.exists() and sha256(target) == manifest["onnx_sha256"]:
        print(f"model.onnx already matches {manifest['model_version']}")
        return 0
    url = f"https://github.com/{REPO}/releases/download/{manifest['model_version']}/model.onnx"
    print(f"downloading {url}")
    partial = target.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as out:  # noqa: S310 - fixed https URL
        while chunk := response.read(1 << 20):
            out.write(chunk)
    if sha256(partial) != manifest["onnx_sha256"]:
        partial.unlink()
        print("checksum mismatch: refusing the downloaded model", file=sys.stderr)
        return 1
    partial.replace(target)
    print("ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
