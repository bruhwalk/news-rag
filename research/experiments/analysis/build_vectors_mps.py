"""Build checked passage vectors atomically, or estimate runtime on corpus-only samples."""

import argparse
import hashlib
import json
import time
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from news_rag.retrieval import (
    load_encoder,
    model_spec,
    open_index,
    snapshot,
    vector_path,
)


def checked_encode(model, spec, batch):
    texts = [spec["passage_prefix"] + row["text"] for row in batch]
    lengths = model.tokenizer(texts, truncation=False, return_length=True, verbose=False)["length"]
    if any(length > model.max_seq_length for length in lengths):
        raise ValueError(f"Passage exceeds {model.max_seq_length} tokens; refusing truncation")
    values = np.asarray(
        model.encode(
            texts,
            prompt="",
            batch_size=len(batch),
            normalize_embeddings=False,
            show_progress_bar=False,
        ),
        dtype=np.float32,
    )
    if (
        values.shape != (len(batch), model.get_embedding_dimension())
        or not np.isfinite(values).all()
    ):
        raise ValueError("Invalid embedding shape or non-finite value")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms <= 0):
        raise ValueError("Invalid embedding norm")
    return values / norms, lengths


def save(path, value):
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def probe(db, model, spec, batch_size, count):
    warmup = db.execute(
        "SELECT chunk_id,text FROM chunks ORDER BY length(text),chunk_id LIMIT ? OFFSET ?",
        (batch_size, count // 2),
    ).fetchall()
    checked_encode(model, spec, warmup)
    measurements = []
    for quantile in (0.125, 0.375, 0.625, 0.875):
        offset = min(int(count * quantile), max(0, count - batch_size))
        batch = db.execute(
            "SELECT chunk_id,text FROM chunks ORDER BY length(text),chunk_id LIMIT ? OFFSET ?",
            (batch_size, offset),
        ).fetchall()
        started = time.monotonic()
        _, lengths = checked_encode(model, spec, batch)
        elapsed = time.monotonic() - started
        row = {
            "length_quantile": quantile,
            "rows": len(batch),
            "max_tokens": max(lengths),
            "mean_tokens": sum(lengths) / len(lengths),
            "seconds": elapsed,
            "chunks_per_second": len(batch) / elapsed,
        }
        measurements.append(row)
        print(json.dumps({"probe": row}), flush=True)
    rows = sum(row["rows"] for row in measurements)
    elapsed = sum(row["seconds"] for row in measurements)
    return {
        "schema": "corpus-vector-probe-v1",
        "model": spec,
        "batch_size": batch_size,
        "device": str(model.device),
        "compute_precision": str(next(model.parameters()).dtype),
        "corpus_chunks": count,
        "samples": measurements,
        "chunks_per_second": rows / elapsed,
        "estimated_full_seconds": count * elapsed / rows,
        "api_calls": 0,
        "question_inference": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("embedder")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    path = vector_path(args.index, args.embedder)
    if not args.probe and path.exists():
        raise FileExistsError(path)
    spec = model_spec(args.embedder)
    started = time.monotonic()
    model = load_encoder(spec, args.device)
    if args.fp16:
        model.half()
    with closing(open_index(args.index)) as db:
        info = snapshot(db)
        if info["chunks"] <= 0:
            raise ValueError("Empty corpus")
        if args.probe:
            report = probe(db, model, spec, args.batch_size, info["chunks"])
            report["index_id"] = info["id"]
            save(args.report, report)
            print(json.dumps(report), flush=True)
            return
        with TemporaryDirectory(prefix=".vectors-", dir=path.parent) as work:
            staged = Path(work) / "vectors"
            staged.mkdir()
            vectors = np.lib.format.open_memmap(
                staged / "vectors.npy",
                mode="w+",
                dtype="float32",
                shape=(info["chunks"], model.get_embedding_dimension()),
            )
            seen = np.zeros(info["chunks"], dtype=bool)
            rows = db.execute("SELECT chunk_id,text FROM chunks ORDER BY length(text),chunk_id")
            written = max_tokens = 0
            next_report = 5000
            encode_started = time.monotonic()
            while batch := rows.fetchmany(args.batch_size):
                ids = np.fromiter((row["chunk_id"] - 1 for row in batch), dtype=np.intp)
                if (
                    ids.min() < 0
                    or ids.max() >= len(vectors)
                    or len(np.unique(ids)) != len(ids)
                    or seen[ids].any()
                ):
                    raise ValueError("Invalid or duplicate chunk IDs")
                values, lengths = checked_encode(model, spec, batch)
                vectors[ids] = values
                seen[ids] = True
                written += len(ids)
                max_tokens = max(max_tokens, max(lengths))
                if written >= next_report:
                    elapsed = time.monotonic() - encode_started
                    print(
                        f"{args.embedder}: {written}/{len(vectors)}; {elapsed:.1f}s, "
                        f"{written / elapsed:.1f} chunks/s; truncated=0; max_tokens={max_tokens}",
                        flush=True,
                    )
                    next_report += 5000
            if written != len(vectors) or not seen.all():
                raise ValueError(f"Expected {len(vectors)}, built {written}")
            vectors.flush()
            max_error = 0.0
            for start in range(0, len(vectors), 4096):
                values = vectors[start : start + 4096]
                if not np.isfinite(values).all():
                    raise ValueError("Non-finite stored vectors")
                max_error = max(
                    max_error, float(np.max(np.abs(np.linalg.norm(values, axis=1) - 1)))
                )
            if max_error > 1e-5:
                raise ValueError(f"Stored vectors are not unit-normalized: {max_error}")
            shape = list(vectors.shape)
            del vectors
            manifest = dict(
                spec,
                index_id=info["id"],
                chunks=written,
                truncated=0,
                compute_precision="float16" if args.fp16 else "float32",
                output_dtype="float32",
                device=str(model.device),
                batch_size=args.batch_size,
                max_passage_tokens=max_tokens,
                model_max_seq_length=int(model.max_seq_length),
                max_l2_norm_error=max_error,
                vectors_sha256=sha256(staged / "vectors.npy"),
                vector_shape=shape,
                api_calls=0,
                question_inference=False,
            )
            save(staged / "metadata.json", manifest)
            if path.exists():
                raise FileExistsError(path)
            staged.rename(path)
            report = dict(manifest, runtime_seconds=time.monotonic() - started, target=str(path))
            save(args.report, report)
            print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
