"""Verify the frozen source corpus and safely rebind unchanged passage vectors offline."""

import argparse
import hashlib
import json
import shutil
from collections import Counter
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from jsonschema import Draft202012Validator, FormatChecker

from news_rag import retrieval


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def verify_inputs(app, db, info):
    schema = json.loads((app / "schemas/news_document.schema.json").read_text())
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    result = {}
    total_chunks = 0
    chunks = {}
    for row in db.execute("SELECT * FROM chunks ORDER BY start"):
        chunks.setdefault(row["version_id"], []).append(row)
    for corpus, filename in (
        ("telegram", "telegram_all12.json"),
        ("trade", "trade_news_full.json"),
    ):
        manifest = json.loads((app / "docs/reference" / filename).read_text())
        raw = manifest["files"][0]
        normalized = manifest["normalized"]
        files = {}
        for label, item in (("raw", raw), ("normalized", normalized)):
            path = app / item["path"]
            digest = sha256(path)
            if digest != item["sha256"]:
                raise ValueError(f"Input checksum mismatch: {path}")
            files[label] = {"path": item["path"], "bytes": path.stat().st_size, "sha256": digest}
        if files["normalized"]["sha256"] != info["corpora"][corpus]["sha256"]:
            raise ValueError(f"Index does not correspond to {corpus} input")
        counts = Counter()
        seen = set()
        with (app / normalized["path"]).open(encoding="utf-8") as stream:
            for line in stream:
                doc = json.loads(line)
                validator.validate(doc)
                counts["documents"] += 1
                if doc["id"] in seen:
                    raise ValueError(f"Repeated document: {doc['id']}")
                seen.add(doc["id"])
                text = doc["text"]
                observed = retrieval.utc_timestamp(doc.get("metadata", {}).get("observed_at"))
                if observed is None:
                    raise ValueError(f"Unknown observation: {doc['id']}")
                state = hashlib.sha256(text.encode()).hexdigest()
                excluded = corpus == "trade" and (
                    doc["language"] != "ru" or state in retrieval.TRADE_TEMPLATES
                )
                if excluded:
                    state = f"excluded:{state}"
                version = hashlib.sha256(
                    json.dumps([doc["id"], observed, state]).encode()
                ).hexdigest()
                indexed = db.execute(
                    "SELECT * FROM documents WHERE version_id=?", (version,)
                ).fetchone()
                if indexed is None or indexed["id"] != doc["id"] or indexed["corpus"] != corpus:
                    raise ValueError(f"Document/version absent: {doc['id']}")
                if bool(indexed["searchable"]) != (not excluded):
                    raise ValueError(f"Unexpected source selection: {doc['id']}")
                published = retrieval.publication_timestamp(doc, corpus)
                edited = retrieval.utc_timestamp(doc.get("metadata", {}).get("edited_at"))
                if indexed["published_at"] != published or indexed["edited_at"] != edited:
                    raise ValueError(f"Publication/edit timestamp mismatch: {doc['id']}")
                if published and indexed["searchable"]:
                    # Historical v2 manifests predate the first-edit lower bound.
                    available = published
                    if edited and info.get("edited_at_guard") == 1:
                        available = max(available, edited)
                else:
                    available = max(filter(None, (observed, published, edited)))
                if indexed["available_at"] != available:
                    raise ValueError(f"Invalid availability: {doc['id']}")
                counts["unknown_published_at"] += published is None
                counts["searchable_documents"] += indexed["searchable"]
                pieces = []
                for chunk in chunks.get(version, ()):
                    left, right = chunk["start"], chunk["end"]
                    if not 0 <= left < right <= len(text) or chunk["text"] != text[left:right]:
                        raise ValueError(f"Invalid source offsets: {chunk['chunk_id']}")
                    if pieces and pieces[-1][1] > left:
                        raise ValueError(f"Overlapping chunks: {version}")
                    pieces.append((left, right))
                    counts["chunks"] += 1
                if bool(pieces) != bool(indexed["searchable"]):
                    raise ValueError(f"Searchability mismatch: {version}")
                if not pieces:
                    continue
                expected = text.strip()
                if corpus == "telegram":
                    tail = expected.splitlines()[-1]
                    channel = (doc.get("metadata", {}).get("channel_username") or "").lower()
                    if (channel, tail.strip()) in retrieval.TELEGRAM_TAILS:
                        expected = expected[: -len(tail)].rstrip()
                        counts["tail_trimmed"] += 1
                actual = "".join(text[left:right] for left, right in pieces)
                if "".join(expected.split()) != "".join(actual.split()):
                    raise ValueError(f"Lost non-whitespace content: {version}")
        if counts["documents"] != normalized["documents"]:
            raise ValueError(f"Unexpected document count for {corpus}")
        total_chunks += counts["chunks"]
        result[corpus] = {"files": files, "checks": dict(counts)}
        print(corpus, dict(counts), flush=True)
    if total_chunks != info["chunks"]:
        raise ValueError("Unaccounted chunks")
    return result


def token_limits(db):
    tokenizers = retrieval.load_chunk_tokenizers()
    stats = [{"model": name, "max_tokens": 0, "over_limit": 0} for name in ("e5-small", "e5-base")]
    rows = db.execute("SELECT text FROM chunks ORDER BY chunk_id")
    while batch := rows.fetchmany(512):
        texts = [retrieval.E5_PASSAGE_PREFIX + r[0] for r in batch]
        for tokenizer, result in zip(tokenizers, stats, strict=True):
            lengths = [len(e.ids) for e in tokenizer.encode_batch(texts)]
            result["max_tokens"] = max(result["max_tokens"], max(lengths))
            result["over_limit"] += sum(n > retrieval.E5_MAX_TOKENS for n in lengths)
    if any(item["over_limit"] for item in stats):
        raise ValueError("Silent encoder truncation")
    print("token limits", stats, flush=True)
    return stats


def reuse_vectors(source, destination, target_db, target_info, embedder):
    old_dir = retrieval.vector_path(source, embedder)
    new_dir = retrieval.vector_path(destination, embedder)
    with closing(retrieval.open_index(source)) as old_db:
        old_info = retrieval.snapshot(old_db)
        retrieval.check_vectors(source, old_info, embedder)
        meta = json.loads((old_dir / "metadata.json").read_text())
        if meta.get("truncated") != 0:
            raise ValueError(f"Source vectors contain truncated/unknown rows: {embedder}")
        digest = hashlib.sha256()
        sql = "SELECT chunk_id,version_id,start,end,text FROM chunks ORDER BY chunk_id"
        for old, new in zip(old_db.execute(sql), target_db.execute(sql), strict=True):
            if tuple(old) != tuple(new):
                raise ValueError(f"Chunk alignment/text mismatch at {new['chunk_id']}")
            digest.update((json.dumps(tuple(new), ensure_ascii=False) + "\n").encode())
    vectors = np.load(old_dir / "vectors.npy", mmap_mode="r", allow_pickle=False)
    dimensions = {"e5-small": 384, "e5-base": 768, "bge-m3": 1024}[embedder]
    if vectors.shape != (target_info["chunks"], dimensions) or vectors.dtype != np.float32:
        raise ValueError(f"Invalid vector shape/type: {embedder}")
    error = 0.0
    for start in range(0, len(vectors), 4096):
        values = vectors[start : start + 4096]
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite vectors: {embedder}")
        error = max(error, float(np.max(np.abs(np.linalg.norm(values, axis=1) - 1))))
    if error > 1e-5:
        raise ValueError(f"Non-normalized vectors: {embedder}")
    original_digest = sha256(old_dir / "vectors.npy")
    updated = dict(
        meta,
        index_id=target_info["id"],
        rebound_from_index=old_info["id"],
        aligned_chunks_sha256=digest.hexdigest(),
        vectors_sha256=original_digest,
        max_l2_norm_error=error,
        reuse_reason="all ordered chunks identical byte-for-byte",
    )
    if new_dir.exists():
        if json.loads((new_dir / "metadata.json").read_text()) != updated:
            raise ValueError(f"Existing destination metadata differs: {new_dir}")
    else:
        with TemporaryDirectory(dir=new_dir.parent) as work:
            staged = Path(work) / "vectors"
            staged.mkdir()
            shutil.copyfile(old_dir / "vectors.npy", staged / "vectors.npy")
            save(staged / "metadata.json", updated)
            staged.rename(new_dir)
    if sha256(new_dir / "vectors.npy") != original_digest:
        raise ValueError(f"Vector copy checksum mismatch: {embedder}")
    print("rebound", embedder, len(vectors), flush=True)
    return updated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app-root", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--reuse-index", type=Path)
    parser.add_argument("--reuse-embedder", action="append", choices=tuple(retrieval.EMBEDDERS))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.reuse_embedder and not args.reuse_index:
        parser.error("--reuse-embedder requires --reuse-index")
    args.out.mkdir(parents=True, exist_ok=True)
    with closing(retrieval.open_index(args.index)) as db:
        info = retrieval.snapshot(db)
        if (
            info.get("format") != 2
            or info.get("availability_policy") != retrieval.AVAILABILITY_POLICY
        ):
            raise ValueError(f"Index policy {retrieval.AVAILABILITY_POLICY} required")
        if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("Corrupt SQLite index")
        report = {
            "schema": "hw3-corpus-v1",
            "snapshot": info,
            "index_sha256": sha256(args.index),
            "preparation_code_sha256": sha256(Path(__file__)),
            "retrieval_code_sha256": sha256(Path(retrieval.__file__)),
            "schema_sha256": sha256(args.app_root / "schemas/news_document.schema.json"),
            "inputs": verify_inputs(args.app_root, db, info),
            "token_limits": token_limits(db),
            "vectors": {},
            "closed_test_inference": False,
            "api_calls": 0,
        }
        if args.reuse_index:
            for embedder in dict.fromkeys(args.reuse_embedder or ("e5-small", "e5-base")):
                report["vectors"][embedder] = reuse_vectors(
                    args.reuse_index, args.index, db, info, embedder
                )
    save(args.out / "corpus_manifest.json", report)
    print("corpus checks passed", flush=True)


if __name__ == "__main__":
    main()
