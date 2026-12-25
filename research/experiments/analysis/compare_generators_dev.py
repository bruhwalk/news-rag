"""Freeze and explicitly execute three generators on one immutable 50-dev context set."""

import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
from contextlib import closing, suppress
from datetime import UTC, datetime
from decimal import Decimal
from importlib.resources import files
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

import httpx

from news_rag import llm, rag, retrieval
from news_rag.llm import MAX_OUTPUT_TOKENS, ChatClient, LLMError

try:
    from .compare_retrieval_dev import read_dev
    from .generate_rag_dev import (
        Captured,
        DryClient,
        input_bound,
        question_request,
        resume_done,
        sha,
        write,
    )
except ImportError:
    from compare_retrieval_dev import read_dev
    from generate_rag_dev import (
        Captured,
        DryClient,
        input_bound,
        question_request,
        resume_done,
        sha,
        write,
    )

ROOT = Path(__file__).resolve().parents[2]
MODELS = {
    "qwen36": "qwen/qwen3.6-35b-a3b",
    "qwen38": "qwen/qwen3.8-27b",
    "gemma4": "google/gemma-4-31b-it",
}
PROVIDER = "deepinfra/fp8"
TIMEOUT = 60
MAX_BUDGET = Decimal("4.95")
_REAL_HTTP_CLIENT = httpx.Client


class ProtocolError(RuntimeError):
    """Stop before another request when provenance or billing is uncertain."""


def require(condition, message):
    if not condition:
        raise ProtocolError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def same_input(left, right):
    """Preserve JSON field order as well as text bytes used by ChatClient."""
    return json.dumps(left, ensure_ascii=False) == json.dumps(right, ensure_ascii=False)


def reservation(bound, cap):
    return (
        Decimal(bound) * Decimal(str(cap["prompt"]))
        + Decimal(MAX_OUTPUT_TOKENS) * Decimal(str(cap["completion"]))
    ) / 1_000_000 + Decimal(str(cap["request"]))


def read_pricing(path):
    value = read_json(path)
    checked = datetime.fromisoformat(value["checked_at_utc"].replace("Z", "+00:00"))
    require(checked.tzinfo is not None, "Pricing timestamp must include timezone")
    require(
        set(value["models"]) == set(MODELS.values()), "Exactly the three pinned models required"
    )
    result = {}
    for model, config in value["models"].items():
        require(config["provider"] == PROVIDER, "Unpinned pricing provider")
        cap = {
            "prompt": config["prompt_per_million_usd"],
            "completion": config["completion_per_million_usd"],
            "request": config.get("request_usd", 0),
        }
        for key, raw in cap.items():
            number = Decimal(str(raw))
            require(number.is_finite() and number >= 0, f"Invalid {key} price")
            require(key == "request" or number > 0, "Token price must be positive")
            require(math.isfinite(float(number)), "Price is outside JSON numeric range")
            cap[key] = float(number)
        result[model] = {"provider": PROVIDER, "price_cap": cap, "pricing": config}
    return result


def prepare(args):
    questions, manifest = read_dev(args.data)
    require(sha(args.index) == manifest["index"]["sha256"], "Frozen index changed")
    contexts = read_json(args.contexts)
    require(
        contexts.get("reranker") in {"bge-m3", "none"}
        and contexts.get("mode") == "hybrid"
        and contexts["inputs"]["index_sha256"] == sha(args.index)
        and contexts["inputs"]["bank_manifest_sha256"] == sha(args.data / "manifest.json")
        and contexts["protocol"]["candidate_depth"] == 20
        and contexts["protocol"]["context"] == {"fragments": 8, "characters": 17000},
        "Expected one matching frozen Hybrid context set (BGE or none)",
    )
    by_id = {q["qid"]: q for q in contexts["queries"]}
    require(
        len(contexts["queries"]) == 50 and set(by_id) == {q["qid"] for q in questions},
        "Contexts must contain exactly the 50 dev IDs",
    )
    models = read_pricing(args.pricing)
    selected_models = {arm: MODELS[arm] for arm in args.models}
    require(len(selected_models) == len(args.models), "Duplicate model aliases")
    prompt = files("news_rag").joinpath("prompts/answer.md").read_text(encoding="utf-8")
    jobs = []
    with closing(retrieval.open_index(args.index)) as db:
        info = retrieval.snapshot(db)
        require(info["id"] == manifest["index"]["snapshot_id"], "Wrong index snapshot")
        for position, question in enumerate(questions):
            prior = by_id[question["qid"]]
            require(
                prior["split"] == "dev"
                and prior["expected_action"] == question["expected_action"]
                and prior["as_of"] == question["as_of"]
                and prior["question_sha256"]
                == hashlib.sha256(question["question"].encode()).hexdigest(),
                "Context question identity changed",
            )
            ids = prior["context"]["chunk_ids"]
            require(len(ids) <= 8 and len(set(ids)) == len(ids), "Invalid fixed context IDs")
            hits = retrieval.eligible_hits(db, ids, as_of=question["as_of"])
            require([h["chunk_id"] for h in hits] == ids, "Context is not temporally eligible")
            top = {hit["chunk_id"]: hit for hit in prior["top"]}
            for hit in hits:
                saved = top[hit["chunk_id"]]
                require(
                    all(hit[k] == saved[k] for k in ("version_id", "start", "end"))
                    and hashlib.sha256(hit["text"].encode()).hexdigest() == saved["text_sha256"],
                    "Context coordinates/text changed",
                )
            context = rag.select_context(hits, 8, 17000, fixed=True)
            dry = DryClient()
            pipeline = rag.RAG(
                args.index,
                mode="hybrid",
                embedder="bge-m3",
                generator=dry,
                timeout=TIMEOUT,
                prompt=prompt,
            )
            local_response, local_trace = None, None
            with suppress(Captured):
                local_response, local_trace = pipeline.run(
                    rag.Ask(**question_request(question)), context_ids=ids, snapshot_id=info["id"]
                )
            if dry.input:
                require(dry.input["system"] == prompt, "Prompt bytes differ")
                require(
                    [e["evidence_id"] for e in dry.input["payload"]["evidence"]] == list(context),
                    "Pipeline changed frozen context ordering",
                )
            bound = input_bound(**dry.input) if dry.input else 0
            aliases = list(selected_models)
            offset = position % len(aliases)
            aliases = aliases[offset:] + aliases[:offset]
            for arm in aliases:
                jobs.append(
                    {
                        "qid": question["qid"],
                        "arm": arm,
                        "split": "dev",
                        "request": question_request(question),
                        "as_of": question["as_of"],
                        "expected_action": prior["expected_action"],
                        "context_ids": ids,
                        "context": context,
                        "generator_input": dry.input,
                        "requires_api": dry.input is not None,
                        "input_token_upper_bound": bound,
                        "reservation_usd": str(
                            reservation(bound, models[selected_models[arm]]["price_cap"])
                        )
                        if dry.input
                        else "0",
                        "local_response": local_response,
                        "local_trace": local_trace,
                    }
                )
    limit = Decimal(args.budget_usd)
    upper = sum(Decimal(j["reservation_usd"]) for j in jobs)
    require(
        limit.is_finite() and 0 < limit <= MAX_BUDGET and upper <= limit,
        "Plan exceeds the approved remaining budget",
    )
    paths = {
        "index": args.index,
        "contexts": args.contexts,
        "pricing": args.pricing,
        "bank_manifest": args.data / "manifest.json",
        "questions": args.data / "questions.jsonl",
        "gold": args.data / "gold.jsonl",
        "runner": Path(__file__),
        "helpers": Path(input_bound.__code__.co_filename),
        "bank_reader": Path(read_dev.__code__.co_filename),
        "rag_code": Path(rag.__file__),
        "retrieval_code": Path(retrieval.__file__),
        "llm_code": Path(llm.__file__),
    }
    plan = {
        "schema": "generator-comparison-dev-v1",
        "arms": {arm: {"model": model, **models[model]} for arm, model in selected_models.items()},
        "rows": 50 * len(selected_models),
        "questions_per_arm": 50,
        "jobs": jobs,
        "maximum_calls": sum(j["requires_api"] for j in jobs),
        "budget_usd": str(limit),
        "maximum_planned_cost_usd": str(upper),
        "index_snapshot_id": info["id"],
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "prompt": prompt,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "timeout_seconds": TIMEOUT,
        "paths": {k: str(v.resolve()) for k, v in paths.items()},
        "sha256": {k: sha(v) for k, v in paths.items()},
        "order_policy": "Sorted qid, cyclic arm rotation; sequential requests; zero retries",
        "closed_test_inference_runs": 0,
        "judge_calls": 0,
        "scope": "Fixed-context generator comparison, not full retrieval or end-to-end SLA",
    }
    target = args.output / "plan.json"
    require(not target.exists() or read_json(target) == plan, "Plan differs; choose new output")
    write(target, plan)
    for arm, model in selected_models.items():
        write(
            args.output / "arm-manifests" / f"{arm}.json",
            {
                "arm": arm,
                "model": model,
                "provider": PROVIDER,
                "plan": str(target.resolve()),
                "plan_sha256": sha(target),
                "data": str(args.data.resolve()),
                "index": str(args.index.resolve()),
                "records_dir": str((args.output / "records").resolve()),
                "rows": 50,
                "test_inference_runs": 0,
            },
        )
    return plan


class Budget:
    def __init__(self, directory, plan_sha, limit, maximum_calls):
        self.directory, self.plan_sha = directory, plan_sha
        self.limit, self.maximum_calls = Decimal(limit), maximum_calls

    def reserve(self, record, target, amount):
        rows = [read_json(p) for p in self.directory.glob("records/*/*.json")]
        require(all(r["plan_sha256"] == self.plan_sha for r in rows), "Foreign budget record")
        used = sum(Decimal(r["generation"].get("charged_upper_bound_usd", "0")) for r in rows)
        calls = sum(r["generation"].get("reserved_cost_usd") is not None for r in rows)
        require(calls < self.maximum_calls and used + amount <= self.limit, "Hard budget exhausted")
        record["state"] = "reserved"
        record["generation"].update(
            reserved_cost_usd=str(amount), charged_upper_bound_usd=str(amount)
        )
        write(target, record)


class CapturingClient(ChatClient):
    def __init__(self, configuration, job, record, target, budget, *, transport=None):
        super().__init__(configuration["model"], transport=transport)
        self.configuration, self.job, self.record = configuration, job, record
        self.target, self.budget = target, budget

    def complete(self, system, payload, timeout):
        require(
            same_input({"system": system, "payload": payload}, self.job["generator_input"]),
            "Prompt/payload differs from approved plan",
        )
        require(self.job["requires_api"], "Unexpected API call for a local stop")
        cap = self.configuration["price_cap"]
        amount = reservation(input_bound(system, payload), cap)
        require(amount == Decimal(self.job["reservation_usd"]), "Reservation changed")
        self.budget.reserve(self.record, self.target, amount)
        owner = self

        class RecordingHTTPClient(_REAL_HTTP_CLIENT):
            def post(self, url, **kwargs):
                body = kwargs["json"]
                require(
                    str(url) == "https://openrouter.ai/api/v1/chat/completions"
                    and body["model"] == owner.model
                    and body["max_tokens"] == MAX_OUTPUT_TOKENS
                    and body["temperature"] == 0
                    and body.get("reasoning") == {"enabled": False}
                    and body["provider"] == {"only": [PROVIDER], "allow_fallbacks": False},
                    "Request violates pinned configuration",
                )
                body["provider"]["max_price"] = cap
                owner.record["generation"]["request_json"] = copy.deepcopy(body)
                write(owner.target, owner.record)
                started = perf_counter()
                try:
                    response = super().post(url, **kwargs)
                    response.read()
                finally:
                    owner.record["generation"]["http_latency_ms"] = (
                        perf_counter() - started
                    ) * 1000
                    write(owner.target, owner.record)
                try:
                    document = response.json()
                except ValueError:
                    document = {"unparsed_body": response.text}
                generation = owner.record["generation"]
                generation["http_response"] = {
                    "status_code": response.status_code,
                    "json": document,
                }
                usage = document.get("usage") if isinstance(document, dict) else None
                generation["usage"] = usage
                write(owner.target, owner.record)
                if isinstance(usage, dict):
                    for key, ceiling in (
                        ("prompt_tokens", owner.job["input_token_upper_bound"]),
                        ("completion_tokens", MAX_OUTPUT_TOKENS),
                    ):
                        tokens = usage.get(key)
                        if type(tokens) is not int or not 0 <= tokens <= ceiling:
                            generation["budget_violation"] = "Invalid token usage/bound"
                    if usage.get("cost") is not None:
                        cost = Decimal(str(usage["cost"]))
                        require(cost.is_finite() and cost >= 0, "Invalid billed cost")
                        generation.update(
                            actual_cost_usd=str(cost), charged_upper_bound_usd=str(cost)
                        )
                        if cost > amount:
                            generation["budget_violation"] = "Billed cost exceeded reservation"
                write(owner.target, owner.record)
                return response

        with patch.object(llm.httpx, "Client", RecordingHTTPClient):
            raw, meta = super().complete(system, payload, timeout)
        self.record["generation"].update(raw=raw, meta=meta)
        write(self.target, self.record)
        return raw, meta


def validate_plan(plan):
    arms = plan["arms"]
    require(1 <= len(arms) <= 3 and set(arms) <= MODELS.keys(), "Unknown model arms")
    require(
        plan["schema"] == "generator-comparison-dev-v1" and plan["rows"] == 50 * len(arms),
        "Unexpected comparison plan",
    )
    questions, _ = read_dev(Path(plan["paths"]["bank_manifest"]).parent)
    expected = {(arm, q["qid"]) for arm in arms for q in questions}
    require(
        len(plan["jobs"]) == 50 * len(arms)
        and {(j["arm"], j["qid"]) for j in plan["jobs"]} == expected,
        "Each selected arm must contain exactly all50 dev jobs",
    )
    for arm in arms:
        model = MODELS[arm]
        config = plan["arms"][arm]
        require(
            config["model"] == model and config["provider"] == PROVIDER, "Model/provider changed"
        )
    for question in questions:
        jobs = [j for j in plan["jobs"] if j["qid"] == question["qid"]]
        require(
            all(
                j["split"] == "dev"
                and same_input(j["generator_input"], jobs[0]["generator_input"])
                and j["context"] == jobs[0]["context"]
                and j["context_ids"] == jobs[0]["context_ids"]
                for j in jobs
            ),
            "Models must receive byte-identical frozen inputs",
        )
    limit = Decimal(plan["budget_usd"])
    require(limit.is_finite() and 0 < limit <= MAX_BUDGET, "Invalid approved budget")
    require(
        sum(Decimal(j["reservation_usd"]) for j in plan["jobs"]) <= limit,
        "Plan reservation exceeds budget",
    )
    require(
        plan["maximum_calls"] == sum(j["requires_api"] for j in plan["jobs"]),
        "Attempt bound changed",
    )


def run_job(plan, plan_sha, job, output, budget):
    target = output / "records" / job["arm"] / f"{job['qid']}.json"
    if resume_done(target, plan_sha):
        return
    configuration = plan["arms"][job["arm"]]
    record = {
        "qid": job["qid"],
        "split": "dev",
        "arm": job["arm"],
        "plan_sha256": plan_sha,
        "expected_action": job["expected_action"],
        "state": "running",
        "response": None,
        "error": None,
        "context_ids": job["context_ids"],
        "generation": {"actual_cost_usd": None},
        "started_at": datetime.now(UTC).isoformat(),
        "trace": {
            "request": job["request"],
            "as_of": job["as_of"],
            "mode": "hybrid",
            "model": configuration["model"],
            "embedder": "bge-m3",
            "snapshot": {"id": plan["index_snapshot_id"]},
            "prompt_sha256": plan["prompt_sha256"],
            "generator_input": job["generator_input"],
        },
    }
    write(target, record)
    fatal = None
    started = perf_counter()
    try:
        if job["requires_api"]:
            client = CapturingClient(configuration, job, record, target, budget)
            raw, meta = client.complete(**job["generator_input"], timeout=TIMEOUT)
            record["trace"]["generation"] = meta
            result = rag.validate_answer(raw, job["context"])
            record["response"] = {
                **result,
                "request_id": uuid4().hex,
                "snapshot_id": plan["index_snapshot_id"],
                "as_of": job["as_of"],
            }
        else:
            record["response"] = copy.deepcopy(job["local_response"])
            record["trace"] = copy.deepcopy(job["local_trace"])
            record["trace"]["model"] = configuration["model"]
    except (LLMError, ValueError, TypeError) as error:
        record["error"] = {"type": type(error).__name__, "message": str(error)}
    except Exception as error:
        record["error"] = {"type": type(error).__name__, "message": str(error)}
        fatal = error
    finally:
        record.update(
            state="done",
            generation_path_latency_ms=(perf_counter() - started) * 1000,
            finished_at=datetime.now(UTC).isoformat(),
        )
        write(target, record)
    if fatal:
        raise fatal
    if record["generation"].get("budget_violation"):
        raise ProtocolError("Upstream billing/token contract violation; stopped")


def execute(args):
    target = args.output / "plan.json"
    plan_sha = sha(target)
    require(args.approved_plan_sha256 == plan_sha, "Exact reviewed plan SHA required")
    plan = read_json(target)
    for key, path in plan["paths"].items():
        require(sha(path) == plan["sha256"][key], f"Frozen file/code changed: {key}")
    validate_plan(plan)
    for path in args.output.glob("records/*/*.json"):
        prior = read_json(path)
        require(prior["plan_sha256"] == plan_sha, "Foreign receipt in output")
        require(
            not prior["generation"].get("budget_violation"),
            "Previous billing/token violation; do not resume this plan",
        )
    pending = [
        j
        for j in plan["jobs"]
        if not resume_done(args.output / "records" / j["arm"] / f"{j['qid']}.json", plan_sha)
    ]
    if not pending:
        return
    if args.dotenv:
        os.environ["NEWS_RAG_DOTENV"] = str(args.dotenv.resolve())
    llm.load_settings()
    require(
        llm.completion_url() == "https://openrouter.ai/api/v1/chat/completions",
        "Only pinned OpenRouter endpoint allowed",
    )
    require(os.getenv("NEWS_RAG_PROVIDER", PROVIDER) == PROVIDER, "Provider override forbidden")
    require(ChatClient().ready, "SDK credentials are not configured")
    budget = Budget(args.output, plan_sha, plan["budget_usd"], plan["maximum_calls"])
    for job in pending:
        run_job(plan, plan_sha, job, args.output, budget)
    require(sha(target) == plan_sha, "Plan changed during execution")


def project_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=project_path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--approved-plan-sha256")
    parser.add_argument("--dotenv", type=project_path)
    for option in ("data", "index", "contexts", "pricing"):
        parser.add_argument(f"--{option}", type=project_path)
    parser.add_argument("--budget-usd", default="4.95")
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.execute:
            execute(args)
        else:
            if any(
                getattr(args, name) is None for name in ("data", "index", "contexts", "pricing")
            ):
                parser.error("Preparation requires data/index/contexts/pricing")
            plan = prepare(args)
            print(
                json.dumps(
                    {
                        "plan_sha256": sha(args.output / "plan.json"),
                        "rows": plan["rows"],
                        "maximum_calls": plan["maximum_calls"],
                        "maximum_usd": plan["maximum_planned_cost_usd"],
                    }
                )
            )


if __name__ == "__main__":
    main()
