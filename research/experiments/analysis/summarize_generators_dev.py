"""Aggregate completed frozen-dev generator reviews and exact record receipts, without APIs."""

import argparse
import json
import math
import random
import re
from collections import Counter, defaultdict
from decimal import Decimal
from itertools import combinations
from pathlib import Path
from statistics import mean

try:
    from .compare_retrieval_dev import read_dev
    from .evaluate_rag_dev import CRITERIA, summarize, validate_review
    from .prepare_benchmark import file_hash
except ImportError:
    from compare_retrieval_dev import read_dev
    from evaluate_rag_dev import CRITERIA, summarize, validate_review
    from prepare_benchmark import file_hash

SEED = 20261206
DRAWS = 10000
SELECTION_RULE = [
    "Maximize acceptable answers among all50 dev questions, including execution errors.",
    "Then maximize supported-and-admissible claim rate.",
    "Then minimize execution errors.",
    "Then minimize total actual billed cost; an unknown bill cannot resolve a cost tie.",
    "Finally prefer qwen36 when it remains tied; otherwise report an unresolved tie.",
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def decimal(value):
    result = Decimal(str(value))
    require(result.is_finite() and result >= 0, "Invalid nonnegative money value")
    return result


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    return ordered[lower] + (ordered[min(lower + 1, len(ordered) - 1)] - ordered[lower]) * (
        position - lower
    )


def timing(values):
    return {"n": len(values), "p50_ms": percentile(values, 0.5), "p95_ms": percentile(values, 0.95)}


def receipts(records):
    known_cost = Decimal(0)
    upper = Decimal(0)
    unknown = attempts = local = 0
    tokens = {"prompt_tokens": [], "completion_tokens": []}
    http_times, finish = [], Counter()
    for record in records:
        gen = record["generation"]
        reserved = gen.get("reserved_cost_usd")
        if reserved is None:
            require(not gen.get("http_response"), "HTTP response without durable reservation")
            local += 1
            continue
        attempts += 1
        reserve = decimal(reserved)
        cost = gen.get("actual_cost_usd")
        if cost is None:
            unknown += 1
            require(
                decimal(gen["charged_upper_bound_usd"]) == reserve,
                "Unknown billing must retain the full reservation",
            )
            upper += reserve
        else:
            cost = decimal(cost)
            require(decimal(gen["charged_upper_bound_usd"]) == cost, "Billed receipt mismatch")
            known_cost += cost
            upper += cost
        usage = gen.get("usage") or {}
        for key in tokens:
            value = usage.get(key)
            if value is not None:
                require(type(value) is int and value >= 0, "Invalid token count")
                tokens[key].append(value)
        elapsed = gen.get("http_latency_ms")
        if elapsed is not None:
            require(
                isinstance(elapsed, (int, float))
                and not isinstance(elapsed, bool)
                and math.isfinite(elapsed)
                and elapsed >= 0,
                "Invalid HTTP timing",
            )
            http_times.append(elapsed)
        response = gen.get("http_response") or {}
        document = response.get("json") or {}
        choices = document.get("choices") if isinstance(document, dict) else None
        if choices and isinstance(choices[0], dict):
            reason = choices[0].get("finish_reason")
            if reason != "stop":
                finish[str(reason)] += 1
        elif record.get("error"):
            finish[f"http_{response.get('status_code', 'unknown')}"] += 1
    all_times = http_times + [0] * local
    all_timing = (
        timing(all_times)
        if len(all_times) == len(records)
        else {"n": len(records), "measured_rows": len(all_times), "p50_ms": None, "p95_ms": None}
    )
    return {
        "rows": len(records),
        "attempted_calls": attempts,
        "local_policy_rows": local,
        "known_actual_cost_usd": str(known_cost),
        "total_actual_cost_usd": str(known_cost) if unknown == 0 else None,
        "charged_upper_bound_usd": str(upper),
        "unknown_billing_calls": unknown,
        "unknown_billing": unknown > 0,
        "tokens": {
            key: {
                "known_api_rows": len(values),
                "total_known": sum(values),
                "mean_known": mean(values) if values else None,
                "max_known": max(values) if values else None,
                "mean_per_all50": sum(values) / len(records) if len(values) == attempts else None,
            }
            for key, values in tokens.items()
        },
        "http_stage_api": timing(http_times),
        "http_stage_all50_local_zero": all_timing,
        "missing_api_timing_rows": attempts - len(http_times),
        "sdk_finish_or_http_errors": dict(finish),
        "execution_errors": sum(bool(r.get("error")) or r.get("response") is None for r in records),
        "billing_violation_rows": sum(
            bool(r["generation"].get("budget_violation")) for r in records
        ),
    }


def bootstrap(left, right, bank, ids):
    groups = defaultdict(list)
    for qid in ids:
        groups[bank[qid]["split_group"]].append(int(right[qid]) - int(left[qid]))
    clusters = [groups[key] for key in sorted(groups)]
    if not clusters:
        return {"groups": 0, "questions": 0, "delta": None, "ci95": None}
    rng = random.Random(SEED)
    samples = []
    for _ in range(DRAWS):
        drawn = rng.choices(clusters, k=len(clusters))
        samples.append(sum(map(sum, drawn)) / sum(map(len, drawn)))
    return {
        "groups": len(clusters),
        "questions": len(ids),
        "delta": sum(sum(c) for c in clusters) / len(ids),
        "ci95": [percentile(samples, 0.025), percentile(samples, 0.975)],
        "draws": DRAWS,
        "seed": SEED,
        "unit": "split_group",
    }


def choose(arms, candidates):
    remaining = list(candidates)
    for score, maximize in [
        (lambda a: arms[a]["quality"]["acceptable"]["pass"], True),
        (
            lambda a: (
                arms[a]["quality"]["claims"]["supported_rate"]
                if arms[a]["quality"]["claims"]["supported_rate"] is not None
                else -1
            ),
            True,
        ),
        (lambda a: arms[a]["receipts"]["execution_errors"], False),
    ]:
        best = (max if maximize else min)(score(a) for a in remaining)
        remaining = [a for a in remaining if score(a) == best]
        if len(remaining) == 1:
            return {"winner": remaining[0], "tied_candidates": remaining}
    if any(arms[a]["receipts"]["total_actual_cost_usd"] is None for a in remaining):
        return {"winner": None, "tied_candidates": remaining, "reason": "unknown_cost_tie"}
    best = min(decimal(arms[a]["receipts"]["total_actual_cost_usd"]) for a in remaining)
    remaining = [
        a for a in remaining if decimal(arms[a]["receipts"]["total_actual_cost_usd"]) == best
    ]
    return {
        "winner": remaining[0]
        if len(remaining) == 1
        else "qwen36"
        if "qwen36" in remaining
        else None,
        "tied_candidates": remaining,
    }


def aggregate(data, scorecards, record_dirs, candidates):
    rows, manifest = read_dev(data)
    bank = {r["qid"]: r for r in rows}
    require(len(bank) == 50 and all(r["split"] == "dev" for r in rows), "Exactly50 dev required")
    require(set(scorecards) == set(record_dirs), "Scorecard and receipt aliases differ")
    require(
        candidates
        and len(set(candidates)) == len(candidates)
        and set(candidates) <= scorecards.keys(),
        "Invalid selection candidates",
    )
    arms, accepted, provenance = {}, {}, {}
    for alias in scorecards:
        card = read_json(scorecards[alias])
        require(card["schema_version"] == "hw3-rag-dev-scorecard-v1", "Unexpected scorecard schema")
        require(
            card["inputs"]["bank_manifest_sha256"] == file_hash(data / "manifest.json")
            and card["inputs"]["index_sha256"] == manifest["index"]["sha256"],
            "Scorecards must use the same frozen bank/index",
        )
        by_id = {c["qid"]: c for c in card["rows"]}
        hashes = card["inputs"]["records_sha256"]
        paths = {p.stem: p for p in record_dirs[alias].glob("*.json")}
        require(
            len(card["rows"]) == 50 and set(by_id) == set(bank) == set(hashes) == set(paths),
            "Every arm requires the exact same50 dev records",
        )
        records = []
        for qid, row in bank.items():
            c, path = by_id[qid], paths[qid]
            require(
                c["expected_action"] == row["expected_action"]
                and c["gold_facts"] == row["facts"]
                and c["as_of"] == row["as_of"]
                and c["question"] == row["question"],
                "Labels or question identity differ",
            )
            require(
                c["semantic_review_complete"] is True
                and type(c["acceptable"]) is bool
                and validate_review(c["review"], row, (c.get("response") or {}).get("claims", [])),
                "Pending or invalid semantic review",
            )
            require(set(c["review"]["criteria"]) == set(CRITERIA), "All six criteria required")
            require(file_hash(path) == hashes[qid], "Record bytes differ from evaluated answer")
            record = read_json(path)
            require(
                record["qid"] == qid
                and record["split"] == "dev"
                and record["arm"] == card["arm"]
                and record["state"] == "done"
                and record["plan_sha256"] == card["inputs"]["plan_sha256"]
                and record["response"] == c["response"],
                "Record/scorecard provenance differs",
            )
            records.append(record)
        quality = summarize(list(by_id.values()))
        coverage = [
            c["seed_proofs_in_context"]["fraction"]
            for c in by_id.values()
            if c["expected_action"] == "answer"
        ]
        arms[alias] = {
            "quality": quality,
            "receipts": receipts(records),
            "seed_fact_context_coverage_macro": mean(coverage)
            if coverage and all(v is not None for v in coverage)
            else None,
        }
        accepted[alias] = {qid: c["acceptable"] for qid, c in by_id.items()}
        provenance[alias] = {
            "scorecard_sha256": file_hash(scorecards[alias]),
            "plan_sha256": card["inputs"]["plan_sha256"],
        }
    positive = [qid for qid, r in bank.items() if r["expected_action"] == "answer"]
    pairs = {}
    for left, right in combinations(sorted(arms), 2):
        wins = [qid for qid in sorted(bank) if accepted[right][qid] and not accepted[left][qid]]
        losses = [qid for qid in sorted(bank) if accepted[left][qid] and not accepted[right][qid]]
        pairs[f"{right}-minus-{left}"] = {
            "left": left,
            "right": right,
            "wins": wins,
            "losses": losses,
            "tied": 50 - len(wins) - len(losses),
            "all": bootstrap(accepted[left], accepted[right], bank, list(bank)),
            "positive": bootstrap(accepted[left], accepted[right], bank, positive),
        }
    return {
        "schema": "generator-comparison-aggregate-v1",
        "arms": arms,
        "paired": pairs,
        "selection": {"candidates": candidates, "rule": SELECTION_RULE, **choose(arms, candidates)},
        "inputs": {
            "bank_manifest_sha256": file_hash(data / "manifest.json"),
            "index_sha256": manifest["index"]["sha256"],
            "arms": provenance,
        },
        "cohort": {
            "questions": 50,
            "labels": dict(Counter(r["expected_action"] for r in rows)),
            "all_groups": len({r["split_group"] for r in rows}),
            "positive_groups": len({bank[q]["split_group"] for q in positive}),
        },
        "limits": [
            "Dev-only, source-grounded assessment; no independent truth or held-out claim.",
            "Intervals are exploratory and conditional on semantic labels/model selection.",
            "Timings cover HTTP generation only; local policy rows contribute zero HTTP time.",
            "No retrieval/end-to-end latency or SLA claim. Missing API times remain missing.",
        ],
        "test_inference_runs": 0,
    }


def mapping(items):
    result = {}
    for item in items:
        alias, separator, path = item.partition("=")
        require(
            separator
            and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", alias)
            and path
            and alias not in result,
            "Use unique ALIAS=PATH inputs",
        )
        result[alias] = Path(path).expanduser().resolve()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--scorecards", nargs="+", required=True, metavar="ALIAS=PATH")
    parser.add_argument("--records", nargs="+", required=True, metavar="ALIAS=DIR")
    parser.add_argument("--candidates", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = aggregate(
        args.data.resolve(), mapping(args.scorecards), mapping(args.records), args.candidates
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"out": str(args.out), "selection": result["selection"]}))


if __name__ == "__main__":
    main()
