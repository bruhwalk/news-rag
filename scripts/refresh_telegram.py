"""Refresh Telegram, build an immutable index and atomically activate it."""

import argparse
import os
import subprocess
import sys
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from news_rag.llm import load_settings
from news_rag.retrieval import (
    EMBEDDERS,
    TELEGRAM,
    TRADE,
    build_index,
    build_vectors,
    check_vectors,
    load_chunk_tokenizers,
    open_index,
    snapshot,
)


def refresh(args):
    now = datetime.now(UTC)
    args.updates_dir.mkdir(parents=True, exist_ok=True)
    name = f"{now:%Y%m%dT%H%M%S%fZ}-{uuid4().hex[:8]}"
    update = args.updates_dir / f"{name}.jsonl"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.export_telegram",
            "--channels",
            *map(str, args.channels),
            "--since",
            (now - timedelta(days=args.overlap_days)).strftime("%Y-%m-%d"),
            "--session",
            str(args.session),
            "--output",
            str(update),
        ],
        check=True,
    )
    args.releases_dir.mkdir(parents=True, exist_ok=True)
    release = (args.releases_dir / name).resolve()
    with TemporaryDirectory(dir=args.releases_dir) as temporary:
        staged = Path(temporary)
        index = staged / "news.sqlite3"
        build_index(
            index,
            args.telegram,
            args.trade,
            telegram_updates=tuple(sorted(args.updates_dir.glob("*.jsonl"))),
            source_updates=tuple(sorted(args.updates_dir.glob("*.sources.json"))),
            tokenizers=load_chunk_tokenizers(),
        )
        build_vectors(index, args.embedder, args.batch_size, args.device)
        with closing(open_index(index)) as db:
            check_vectors(index, snapshot(db), args.embedder)
        staged.rename(release)
    args.current.parent.mkdir(parents=True, exist_ok=True)
    pointer = args.current.with_name(f".{args.current.name}-{uuid4().hex}")
    try:
        pointer.symlink_to(release, target_is_directory=True)
        os.replace(pointer, args.current)
    finally:
        pointer.unlink(missing_ok=True)
    print(f"Активирован снимок: {release}")


def main():
    from scripts.export_telegram import channel_ref, positive_int

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channels", nargs="+", required=True, type=channel_ref)
    parser.add_argument("--telegram", type=Path, default=TELEGRAM)
    parser.add_argument("--trade", type=Path, default=TRADE)
    parser.add_argument("--session", type=Path, default=Path(".cache/telegram/session"))
    parser.add_argument("--updates-dir", type=Path, default=Path("data/raw/telegram/updates"))
    parser.add_argument("--releases-dir", type=Path, default=Path("data/index/releases"))
    parser.add_argument("--current", type=Path, default=Path("data/index/current"))
    parser.add_argument("--overlap-days", type=positive_int, default=7)
    parser.add_argument("--embedder", choices=EMBEDDERS, default="bge-m3")
    parser.add_argument("--batch-size", type=positive_int, default=32)
    parser.add_argument("--device")
    args = parser.parse_args()
    load_settings()
    refresh(args)


if __name__ == "__main__":
    main()
