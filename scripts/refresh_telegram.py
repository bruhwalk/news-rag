"""Refresh Telegram, build an immutable index and atomically activate it."""

import argparse
import fcntl
import json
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
    search,
    snapshot,
    utc_timestamp,
)


def channel_history(telegram, previous):
    """Track successful observations per source, including quiet channels."""
    names, marks = {}, {}
    with telegram.open("rb") as records:
        for line in records:
            doc = json.loads(line)
            source, meta = doc["source"], doc["metadata"]
            if username := meta.get("channel_username"):
                names[username.lower()] = source
            # The initial archive may have been imported long after collection.
            last_post = utc_timestamp(doc["published_at"] or meta["observed_at"])
            marks[source] = max(last_post, marks.get(source, last_post))
    if previous:
        with closing(open_index(previous)) as db:
            if snapshot(db)["source_reports"]:
                marks.update(
                    db.execute(
                        "SELECT source, MAX(observed_at) FROM observations "
                        "WHERE corpus='telegram' GROUP BY source"
                    )
                )
    return names, marks


def export(args, update, since):
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.export_telegram",
            "--channels",
            *map(str, args.channels),
            "--since",
            since.date().isoformat(),
            "--session",
            str(args.session),
            "--output",
            str(update),
        ],
        check=True,
    )


def check_update(update, expected, *, allow_subset=False):
    rows = json.loads(update.with_suffix(".sources.json").read_text())["sources"]
    sources = {r["source"] for r in rows if r["corpus"] == "telegram"}
    matches = sources <= expected if allow_subset else sources == expected
    if not sources or len(sources) != len(rows) or not matches:
        raise ValueError(f"Выгрузка не соответствует списку каналов: {update.name}")
    if any(not utc_timestamp(r["observed_at"]) for r in rows):
        raise ValueError(f"Нет отметки успешной проверки: {update.name}")
    with update.open("rb") as stream:
        for line in stream:
            doc = json.loads(line)
            source = doc["source"]
            if source not in sources or not doc["id"].startswith(f"{source}:"):
                raise ValueError(f"Неожиданный канал в {update.name}")


def refresh(args):
    args.updates_dir.mkdir(parents=True, exist_ok=True)
    with (args.updates_dir / ".refresh.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        activate(args)


def activate(args):
    now = datetime.now(UTC)
    name = f"{now:%Y%m%dT%H%M%S%fZ}-{uuid4().hex[:8]}"
    current = args.current / "news.sqlite3"
    previous = current.resolve() if current.exists() else args.reuse_index
    names, marks = channel_history(args.telegram, previous)
    if args.from_export:
        update = args.updates_dir / args.from_export.name
        if update.resolve() != args.from_export.resolve() or update.suffix != ".jsonl":
            raise ValueError("--from-export должен указывать на JSONL в --updates-dir")
        if not update.is_file():
            raise FileNotFoundError(update)
        check_update(update, set(marks))
    else:
        update = args.updates_dir / f"{name}.jsonl"
        expected = {
            names.get(ref.lower())
            if isinstance(ref, str)
            else "tg:" + str(ref).removeprefix("-100")
            for ref in args.channels
        }
        if not expected <= marks.keys():
            raise ValueError("Сначала загрузите историю новых каналов в исходный снимок.")
        oldest = min(datetime.fromisoformat(marks[source]) for source in expected)
        since = min(now - timedelta(days=args.overlap_days), oldest - timedelta(days=1))
        # Keep interrupted or rejected exports out of all future builds.
        with TemporaryDirectory(dir=args.updates_dir) as work:
            pending = Path(work) / update.name
            export(args, pending, since)
            check_update(pending, expected)
            update.with_suffix(".sources.json").hardlink_to(pending.with_suffix(".sources.json"))
            update.hardlink_to(pending)
    updates = sorted(
        p for p in args.updates_dir.glob("*.jsonl") if p.with_suffix(".sources.json").is_file()
    )
    for path in updates:
        if path != update:
            check_update(path, set(marks), allow_subset=True)
    reports = [path.with_suffix(".sources.json") for path in updates]
    args.releases_dir.mkdir(parents=True, exist_ok=True)
    release = (args.releases_dir / name).resolve()
    with TemporaryDirectory(dir=args.releases_dir) as temporary:
        staged = Path(temporary)
        index = staged / "news.sqlite3"
        info = build_index(
            index,
            args.telegram,
            args.trade,
            telegram_updates=updates,
            source_updates=reports,
            tokenizers=load_chunk_tokenizers(),
        )
        if previous:
            with closing(open_index(previous)) as db:
                before = snapshot(db)
            if not set(before["source_reports"]) <= set(info["source_reports"]):
                raise ValueError("Потеря истории обновлений каналов.")
            for corpus, old in before["corpora"].items():
                new = info["corpora"][corpus]
                if new["sha256"] != old["sha256"] or not set(old["updates"]) <= set(new["updates"]):
                    raise ValueError("Потеря истории исходных публикаций.")
        with closing(open_index(index)) as db:
            row = db.execute(
                "SELECT text FROM chunks JOIN documents USING(version_id) "
                "WHERE corpus='telegram' ORDER BY published_at DESC LIMIT 1"
            ).fetchone()
            if not row or not search(db, row[0], top=1, corpus="telegram", as_of=datetime.now(UTC)):
                raise ValueError("Контрольный поиск в Telegram не дал результата.")
        vectors = build_vectors(
            index, args.embedder, args.batch_size, args.device, previous=previous
        )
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
    print(
        f"Активирован снимок: {release}. Векторов: {vectors['chunks']}, "
        f"переиспользовано: {vectors['reused']}."
    )


def main():
    from scripts.export_telegram import channel_ref, positive_int

    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--channels", nargs="+", type=channel_ref)
    source.add_argument("--from-export", type=Path, help="Полная выгрузка из --updates-dir")
    parser.add_argument("--reuse-index", type=Path, help="Начальный индекс до первого обновления")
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
