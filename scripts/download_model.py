"""Download pretrained LSTM-VAE release bundle from GitHub Releases."""

from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

BUNDLE_FILES = ("best_model.pt", "preprocessor.json", "threshold.json")
TARGET_PATHS = {
    "best_model.pt": "artifacts/lstm_vae_b0005/best_model.pt",
    "preprocessor.json": "artifacts/preprocessor.json",
    "threshold.json": "artifacts/lstm_vae_b0005/threshold.json",
}
USER_AGENT = "hai-ics-anomaly-detection/0.1"


def _detect_github_repo() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "remote", "get-url", "origin"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.SubprocessError, FileNotFoundError):
        return None
    m = re.search(r"github\.com[:/](?P<slug>[^/]+/[^/.]+?)(?:\.git)?$", out)
    return m.group("slug") if m else None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, part.open("wb") as out:
            while chunk := resp.read(1024 * 1024):
                out.write(chunk)
        part.replace(dest)
    except urllib.error.HTTPError as exc:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"HTTP {exc.code} downloading {url}") from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download pretrained LSTM-VAE bundle (model + preprocessor + threshold)."
    )
    parser.add_argument(
        "--repo",
        type=str,
        default=None,
        help="GitHub repo slug 'owner/name' (auto-detected from git remote if omitted).",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default="v1.0.0-model",
        help="GitHub Release tag hosting the model assets.",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing local files.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo = args.repo or _detect_github_repo()
    if not repo:
        raise SystemExit(
            "Could not auto-detect GitHub repo. Pass --repo <owner>/<repo> explicitly."
        )

    base_url = f"https://github.com/{repo}/releases/download/{args.tag}"
    print(f"[INFO] Release source: {base_url}")
    for fname in BUNDLE_FILES:
        dest = Path(TARGET_PATHS[fname])
        if dest.exists() and not args.force:
            print(f"[SKIP] {dest} already exists (sha256={_sha256(dest)[:12]}...)")
            continue
        url = f"{base_url}/{fname}"
        print(f"[GET ] {fname} -> {dest}")
        _download(url, dest)
        print(f"[OK  ] {dest} ({dest.stat().st_size} bytes, sha256={_sha256(dest)[:12]}...)")


if __name__ == "__main__":
    main()