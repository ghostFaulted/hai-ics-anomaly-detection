"""Reproducible downloader for HAI 23.05 with transparent Git LFS resolution."""

from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

USER_AGENT = "hai-ics-anomaly-detection/0.1 (academic ML project)"
CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming buffer
LFS_POINTER_PREFIX = "version https://git-lfs.github.com/spec/v1"


@dataclass(frozen=True)
class LFSPointer:
    """Parsed metadata from a Git LFS text pointer."""

    sha256: str
    size: int


def parse_lfs_pointer(data: bytes) -> LFSPointer | None:
    """Return LFSPointer if bytes represent a Git LFS pointer, else None."""
    if len(data) > 1024:
        return None
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if not text.startswith(LFS_POINTER_PREFIX):
        return None

    sha256: str | None = None
    size: int | None = None
    for line in text.splitlines():
        if line.startswith("oid sha256:"):
            sha256 = line.split(":", maxsplit=1)[1].strip()
        elif line.startswith("size "):
            size = int(line.split(" ", maxsplit=1)[1].strip())
    if sha256 and size is not None:
        return LFSPointer(sha256=sha256, size=size)
    return None


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file without loading it into RAM."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _http_open(
    url: str,
    *,
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: int = 60,
):
    req_headers = {"User-Agent": USER_AGENT}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=data, headers=req_headers)
    return urllib.request.urlopen(req, timeout=timeout)


def _request_lfs_batch_url(repo: str, pointer: LFSPointer) -> str:
    """Resolve a direct signed download URL via the Git LFS Batch API."""
    api_url = f"https://github.com/{repo}.git/info/lfs/objects/batch"
    payload = json.dumps(
        {
            "operation": "download",
            "transfers": ["basic"],
            "objects": [{"oid": pointer.sha256, "size": pointer.size}],
        }
    ).encode("utf-8")
    headers = {
        "Accept": "application/vnd.git-lfs+json",
        "Content-Type": "application/vnd.git-lfs+json",
    }
    with _http_open(api_url, data=payload, headers=headers, timeout=30) as resp:
        body = json.loads(resp.read().decode("utf-8"))

    obj = body["objects"][0]
    if "error" in obj:
        raise RuntimeError(f"Git LFS batch error: {obj['error']}")
    return str(obj["actions"]["download"]["href"])


def _stream_to_file(
    url: str,
    dest: Path,
    *,
    expected_sha256: str | None = None,
    expected_size: int | None = None,
    retries: int = 3,
) -> tuple[str, int]:
    """Stream URL to dest atomically via a .part file and verify integrity."""
    part_path = dest.with_suffix(dest.suffix + ".part")
    last_err: Exception | None = None

    for attempt in range(1, retries + 1):
        try:
            digest = hashlib.sha256()
            written = 0
            with _http_open(url, timeout=120) as resp, part_path.open("wb") as out:
                while chunk := resp.read(CHUNK_BYTES):
                    out.write(chunk)
                    digest.update(chunk)
                    written += len(chunk)

            sha256 = digest.hexdigest()
            if expected_size is not None and written != expected_size:
                raise ValueError(
                    f"Size mismatch for {dest.name}: got {written}, expected {expected_size}"
                )
            if expected_sha256 is not None and sha256 != expected_sha256:
                raise ValueError(
                    f"SHA-256 mismatch for {dest.name}: got {sha256}, expected {expected_sha256}"
                )

            part_path.replace(dest)
            return sha256, written
        except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
            last_err = exc
            if part_path.exists():
                part_path.unlink()
            if attempt < retries:
                time.sleep(2**attempt)

    raise RuntimeError(f"Failed to download {url} after {retries} attempts: {last_err}")


def discover_repo_dir(repo: str, commit: str, remote_dir: str) -> list[dict[str, Any]]:
    """List files in a repository directory via the GitHub Contents API."""
    url = f"https://api.github.com/repos/{repo}/contents/{remote_dir}?ref={commit}"
    with _http_open(url, headers={"Accept": "application/vnd.github+json"}, timeout=30) as resp:
        items = json.loads(resp.read().decode("utf-8"))
    if not isinstance(items, list):
        raise RuntimeError(f"Unexpected GitHub API response for {url}")
    return items


def download_single_file(
    *,
    repo: str,
    commit: str,
    remote_dir: str,
    filename: str,
    raw_dir: Path,
    known_sha256: str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Download one file from GitHub raw or Git LFS and return its manifest record."""
    dest = raw_dir / filename
    if dest.exists() and not force:
        sha256 = compute_sha256(dest)
        size = dest.stat().st_size
        if known_sha256 and sha256 != known_sha256:
            print(f"[WARN] Existing {filename} differs from reference hash; re-downloading.")
        else:
            print(f"[SKIP] {filename} ({size / (1024**2):.2f} MiB) sha256={sha256[:12]}...")
            return {
                "filename": filename,
                "size_bytes": size,
                "sha256": sha256,
                "source": "cached",
                "lfs_pointer": False,
            }

    remote_path = f"{remote_dir}/{filename}" if remote_dir else filename
    raw_url = f"https://raw.githubusercontent.com/{repo}/{commit}/{remote_path}"
    media_url = f"https://media.githubusercontent.com/media/{repo}/{commit}/{remote_path}"

    # Read initial payload to distinguish direct raw file vs Git LFS pointer
    with _http_open(raw_url, timeout=60) as resp:
        head = resp.read(2048)
        pointer = parse_lfs_pointer(head)
        if pointer is None:
            # Direct (non-LFS) file: stream remainder to disk
            part_path = dest.with_suffix(dest.suffix + ".part")
            digest = hashlib.sha256()
            written = 0
            with part_path.open("wb") as out:
                out.write(head)
                digest.update(head)
                written += len(head)
                while chunk := resp.read(CHUNK_BYTES):
                    out.write(chunk)
                    digest.update(chunk)
                    written += len(chunk)
            sha256 = digest.hexdigest()
            if known_sha256 and sha256 != known_sha256:
                part_path.unlink(missing_ok=True)
                raise ValueError(
                    f"SHA-256 mismatch for {filename}: got {sha256}, expected {known_sha256}"
                )
            part_path.replace(dest)
            print(f"[RAW ] {filename} ({written / (1024**2):.2f} MiB) sha256={sha256[:12]}...")
            return {
                "filename": filename,
                "size_bytes": written,
                "sha256": sha256,
                "source": raw_url,
                "lfs_pointer": False,
            }

    # LFS file: verify pointer hash against known reference if provided
    if known_sha256 and pointer.sha256 != known_sha256:
        raise ValueError(
            f"LFS pointer SHA-256 mismatch for {filename}: "
            f"pointer={pointer.sha256}, reference={known_sha256}"
        )

    print(
        f"[LFS ] {filename} ({pointer.size / (1024**2):.2f} MiB) "
        f"expected_sha256={pointer.sha256[:12]}..."
    )
    try:
        sha256, written = _stream_to_file(
            media_url,
            dest,
            expected_sha256=pointer.sha256,
            expected_size=pointer.size,
        )
        source = media_url
    except RuntimeError as media_err:
        print(f"[WARN] media.githubusercontent.com failed ({media_err}); trying LFS Batch API.")
        batch_url = _request_lfs_batch_url(repo, pointer)
        sha256, written = _stream_to_file(
            batch_url,
            dest,
            expected_sha256=pointer.sha256,
            expected_size=pointer.size,
        )
        source = "git-lfs-batch-api"

    return {
        "filename": filename,
        "size_bytes": written,
        "sha256": sha256,
        "source": source,
        "lfs_pointer": True,
    }


def download_dataset(config: dict[str, Any], *, force: bool = False) -> dict[str, Any]:
    """Download all configured HAI files and write manifest.json."""
    ds = config["dataset"]
    raw_dir = Path(ds["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    known = ds.get("known_sha256", {})

    records: list[dict[str, Any]] = []
    for filename in ds["files"]:
        rec = download_single_file(
            repo=ds["repo"],
            commit=ds["commit"],
            remote_dir=ds["remote_dir"],
            filename=filename,
            raw_dir=raw_dir,
            known_sha256=known.get(filename),
            force=force,
        )
        records.append(rec)

    manifest = {
        "dataset": ds["name"],
        "repo": ds["repo"],
        "commit": ds["commit"],
        "remote_dir": ds["remote_dir"],
        "files": records,
    }
    manifest_path = raw_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[OK  ] Saved manifest to {manifest_path}")
    return manifest


def verify_manifest(raw_dir: Path) -> bool:
    """Verify every file listed in manifest.json matches its recorded SHA-256."""
    manifest_path = raw_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    all_ok = True
    for entry in manifest["files"]:
        path = raw_dir / entry["filename"]
        if not path.exists():
            print(f"[MISS] {entry['filename']}")
            all_ok = False
            continue
        actual_sha = compute_sha256(path)
        actual_size = path.stat().st_size
        ok = actual_sha == entry["sha256"] and actual_size == entry["size_bytes"]
        status = "OK  " if ok else "FAIL"
        print(f"[{status}] {entry['filename']} ({actual_size} bytes)")
        all_ok = all_ok and ok
    return all_ok