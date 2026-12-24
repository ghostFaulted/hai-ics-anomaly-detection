"""CLI entrypoint to download, verify, and ingest HAI 23.05 into Parquet."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from hai_ad.data.download import discover_repo_dir, download_dataset, verify_manifest
from hai_ad.data.ingest import ingest_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download HAI 23.05 ICS telemetry data and convert to ZSTD Parquet."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--raw-only",
        action="store_true",
        help="Only download raw CSV files without Parquet ingestion.",
    )
    parser.add_argument(
        "--ingest-only",
        action="store_true",
        help="Skip download and run Parquet ingestion on existing raw files.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if they already exist locally.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify SHA-256 checksums of existing raw files against manifest.json.",
    )
    parser.add_argument(
        "--discover",
        action="store_true",
        help="List remote directory entries via GitHub API and exit.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    ds = config["dataset"]

    if args.discover:
        items = discover_repo_dir(ds["repo"], ds["commit"], ds["remote_dir"])
        for item in items:
            print(f"{item['type']:>4}  {item['size']:>10}  {item['name']}")
        return

    if args.verify_only:
        ok = verify_manifest(Path(ds["raw_dir"]))
        raise SystemExit(0 if ok else 1)

    if not args.ingest_only:
        download_dataset(config, force=args.force)

    if not args.raw_only:
        ingest_dataset(config)


if __name__ == "__main__":
    main()