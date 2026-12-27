"""Closed-loop HTTP benchmark. Warm-up and measured requests may incur API charges."""

import argparse
import hashlib
import json
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import httpx

from news_rag.rag import AskRequest

OUTCOMES = ("answered", "insufficient_evidence", "needs_clarification")


def measure(client, item):
    i, payload = item
    start = perf_counter()
    try:
        response = client.post("/ask", json=payload)
    except httpx.RequestError as exc:
        status = "client_timeout" if isinstance(exc, httpx.TimeoutException) else "transport_error"
        return {"i": i, "seconds": perf_counter() - start, "status": status}

    sample = {
        "i": i,
        "seconds": perf_counter() - start,
        "http": response.status_code,
        "request_id": response.headers.get("X-Request-ID"),
        "generation_attempted": {"0": False, "1": True}.get(
            response.headers.get("X-Generation-Attempted")
        ),
        "status": f"http_{response.status_code}",
    }
    if response.status_code == 200:
        sample["status"] = "invalid_response"
        try:
            data = response.json()
        except ValueError:
            return sample
        if (
            isinstance(data, dict)
            and data.get("status") in OUTCOMES
            and isinstance(data.get("snapshot_id"), str)
            and data["snapshot_id"].strip()
            and isinstance(data.get("answer"), str)
            and data["answer"].strip()
            and (sample["request_id"] or "").strip()
            and sample["request_id"] == data.get("request_id")
            and sample["generation_attempted"] is not None
        ):
            sample.update(status=data["status"], snapshot_id=data["snapshot_id"])
    return sample


def run(client, questions, clients, snapshot_id):
    started = datetime.now(UTC).isoformat()
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=clients) as workers:
        samples = list(workers.map(lambda item: measure(client, item), enumerate(questions, 1)))
    elapsed = perf_counter() - start
    durations = sorted(s["seconds"] for s in samples)
    counts = Counter(s["status"] for s in samples)
    successes = [s for s in samples if s["status"] in OUTCOMES]
    generated = sum(s["generation_attempted"] for s in successes)
    return {
        "clients": clients,
        "started_at": started,
        "n": len(samples),
        "seconds": elapsed,
        "rps": len(samples) / elapsed,
        "p50_s": durations[math.ceil(0.50 * len(samples)) - 1],
        "p95_s": durations[math.ceil(0.95 * len(samples)) - 1],
        "max_s": durations[-1],
        "over_20s": sum(s > 20 for s in durations),
        "errors": len(samples) - len(successes),
        "timeouts": counts["client_timeout"] + counts["http_504"],
        "status_counts": counts,
        "generation_attempts": sum(s.get("generation_attempted") is True for s in samples),
        "generation_unknown": sum(s.get("generation_attempted") is None for s in samples),
        "generated_responses": generated,
        "valid": generated > 0 and all(s["snapshot_id"] == snapshot_id for s in successes),
        "samples": samples,
    }


def attach_costs(report, server_log):
    """Join local request IDs only. Missing or ambiguous charges stay unknown."""
    samples = [report["warmup"], *(s for run in report["runs"] for s in run["samples"])]
    ids = Counter(s.get("request_id") for s in samples)
    records = {}
    with server_log.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            _, marker, raw = line.partition("rag_result ")
            if not marker:
                continue
            try:
                row = json.loads(raw)
            except ValueError:
                continue
            key = row.get("request_id") if isinstance(row, dict) else None
            if isinstance(key, str) and key and ids[key] == 1:
                records[key] = row if key not in records else None

    for sample in samples:
        for field in ("response_model", "provider", "usage"):
            sample.pop(field, None)
        attempted = sample.get("generation_attempted")
        sample["cost_usd"] = 0 if attempted is False else None
        row = records.get(sample.get("request_id"))
        if not row or attempted is not True:
            continue
        for name in ("response_model", "provider"):
            if isinstance(row.get(name), str):
                sample[name] = row[name]
        usage = row.get("usage")
        if isinstance(usage, dict):
            sample["usage"] = {
                k: v
                for k, v in usage.items()
                if k in {"prompt_tokens", "completion_tokens", "total_tokens", "cost"}
                and type(v) in (float, int)
                and math.isfinite(v)
                and v >= 0
            }
            sample["cost_usd"] = sample["usage"].get("cost")
    for run in report["runs"]:
        costs = [s["cost_usd"] for s in run["samples"]]
        run["cost_usd"] = None if None in costs else math.fsum(costs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("questions", type=Path, help="JSONL of /ask requests with explicit as_of")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--server-log", type=Path, help="Local rag_result log for API charges")
    parser.add_argument("--clients", type=int, nargs="+", default=[1])
    parser.add_argument("--timeout", type=float, default=45)
    args = parser.parse_args()

    raw = args.questions.read_bytes()
    requests = [AskRequest.model_validate_json(line) for line in raw.splitlines() if line.strip()]
    if not requests or any(q.as_of is None for q in requests):
        parser.error("Provide at least one request and specify as_of for every request.")
    if min(args.clients) < 1 or max(args.clients) > len(requests):
        parser.error("Choose between 1 and the number of questions for --clients.")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive and finite.")
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("Choose a new --output path in an existing directory.")
    if args.server_log and not args.server_log.is_file():
        parser.error("--server-log must point to an existing file.")

    questions = [q.model_dump(mode="json", by_alias=True, exclude_none=True) for q in requests]
    with httpx.Client(base_url=args.url, timeout=args.timeout, trust_env=False) as client:
        if not client.get("/health").raise_for_status().json()["ready"]:
            parser.error("Service is not ready.")
        warmup = measure(client, (1, questions[0]))
        if warmup["status"] not in OUTCOMES or not warmup["generation_attempted"]:
            parser.error(f"Warm-up needs a successful generation. Result: {warmup}")
        report = {
            "started_at": datetime.now(UTC).isoformat(),
            "questions_sha256": hashlib.sha256(raw).hexdigest(),
            "snapshot_id": warmup["snapshot_id"],
            "httpx_timeout_s": args.timeout,
            "method": "Closed loop, no retries. Nearest-rank latency on all attempts, "
            "including errors and server queue. Warm-up excluded.",
            "warmup": warmup,
            "runs": [],
        }
        for clients in args.clients:
            result = run(client, questions, clients, report["snapshot_id"])
            report["runs"].append(result)
            if args.server_log:
                attach_costs(report, args.server_log)
            args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print({k: v for k, v in result.items() if k != "samples"}, flush=True)
            if not result["valid"]:
                parser.error("Snapshot changed or no successful generation. Inspect report.")


if __name__ == "__main__":
    main()
