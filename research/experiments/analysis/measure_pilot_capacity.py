"""Measure one warmed Hybrid process and size OpenRouter JSON bodies from a frozen dev run."""

import argparse
import hashlib
import json
import os
import resource
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter, process_time

import httpx

from news_rag import retrieval
from news_rag.rag import RAG


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def p95(values):
    return sorted(values)[ceil(0.95 * len(values)) - 1]


def network(records, jobs, plan_hash):
    sent, received, tokens = [], [], []
    for job in jobs:
        r = json.loads((records / job["arm"] / (job["qid"] + ".json")).read_text())
        if (r["qid"], r["split"], r["plan_sha256"]) != (job["qid"], "dev", plan_hash):
            raise ValueError("Record does not match the development plan")
        generation = r["generation"]
        reply = generation["http_response"]
        if reply["status_code"] != 200:
            raise ValueError("Expected complete successful baseline HTTP records")
        # Use the same JSON encoder as the benchmark's httpx.Client.post(json=...).
        sent.append(
            len(
                httpx.Request(
                    "POST", "https://example.invalid", json=generation["request_json"]
                ).content
            )
        )
        received.append(
            len(json.dumps(reply["json"], ensure_ascii=False, separators=(",", ":")).encode())
        )
        tokens.append(generation["usage"]["total_tokens"])
    return {
        "requests": len(sent),
        "request_bytes_p95": p95(sent),
        "compact_response_bytes_p95": p95(received),
        "total_tokens_p95": p95(tokens),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--workers", required=True, type=int, choices=(1, 2, 4))
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    index = args.index.resolve()
    plan_path = args.baseline / "plan.json"
    plan_hash = digest(plan_path)
    plan = json.loads(plan_path.read_text())
    jobs = sorted(plan["jobs"], key=lambda j: j["qid"])
    if (
        len(jobs) != 50
        or len({j["qid"] for j in jobs}) != 50
        or any(j["arm"] != "qwen38" or j["split"] != "dev" for j in jobs)
        or digest(index) != plan["sha256"]["index"]
    ):
        raise ValueError("Expected the frozen 50-question dates-v2 dev baseline and matching index")
    bandwidth = network(args.baseline / "records", jobs, plan_hash)
    rag = RAG(index, mode="hybrid", generator=object())
    started = perf_counter()
    rag.warmup()
    warm_seconds = perf_counter() - started

    def one(job):
        before = perf_counter()
        with closing(retrieval.open_index(index)) as db:
            hits = retrieval.search(
                db,
                job["request"]["question"],
                index=index,
                mode=rag.mode,
                embedder=rag.embedder,
                top=rag.candidates,
                as_of=job["as_of"],
            )
        ids = [row["chunk_id"] for row in hits]
        if len(set(ids)) != 20:
            raise ValueError("Incomplete retrieval result")
        return perf_counter() - before, ids

    cpu = process_time()
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(one, jobs))
    seconds = perf_counter() - start
    cpu_cores = (process_time() - cpu) / seconds
    times, ids = zip(*results, strict=True)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(
        json.dumps(
            {
                "workers": args.workers,
                "n": len(results),
                "seconds": seconds,
                "qps": len(results) / seconds,
                "p50_s": median(times),
                "p95_s": p95(times),
                "process_peak_rss_gib": rss / (2**30 if sys.platform == "darwin" else 2**20),
                "mean_cpu_cores": cpu_cores,
                "startup_s": warm_seconds,
                "device": str(
                    retrieval.load_encoder(retrieval.model_spec(rag.embedder), None).device
                ),
                "rankings_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                "plan_sha256": plan_hash,
                "network": bandwidth,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
