"""Prepare then explicitly execute one budgeted, resumable, full-RAG frozen-dev comparison."""

import argparse
import fcntl
import hashlib
import json
import os
from contextlib import closing, suppress
from datetime import UTC, datetime
from decimal import Decimal
from importlib.resources import files
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import httpx

from news_rag import llm, rag, retrieval
from news_rag.llm import MAX_OUTPUT_TOKENS, ChatClient
from news_rag.rag import RAG, Ask, select_context

ROOT = Path(__file__).resolve().parents[2]
MODEL = "qwen/qwen3.6-35b-a3b"
PROVIDER = "deepinfra/fp8"
PRICE_CAP = {"prompt": 0.20, "completion": 2.00, "request": 0}
INPUT_LIMIT = 60000
TIMEOUT = 60
GOALS = {
    "e2e_p95_seconds": 20,
    "cost_usd_per_request": 0.02,
    "acceptable_fraction": 0.8,
    "claim_support_fraction": 0.95,
    "future_violations": 0,
}
_REAL_HTTP_CLIENT = httpx.Client
RERANKERS = {"qwen3-0.6b": rag.rerank_qwen, "bge-m3": rag.rerank_bge}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def input_bound(system, payload):
    # Byte-level tokenization cannot require more text tokens than UTF-8 bytes.
    # Two-message framing is additionally reserved, never truncated silently.
    result = len(system.encode()) + len(json.dumps(payload, ensure_ascii=False).encode()) + 2048
    if result > INPUT_LIMIT:
        raise ProtocolError("Input exceeds the conservative token bound")
    return result


def reservation(bound):
    return (
        Decimal(bound) * Decimal(str(PRICE_CAP["prompt"]))
        + Decimal(MAX_OUTPUT_TOKENS) * Decimal(str(PRICE_CAP["completion"]))
    ) / 1_000_000


class ProtocolError(RuntimeError):
    """Fatal guard failure; must escape RAG's expected format/API errors."""


class Captured(Exception):
    pass


class DryClient:
    ready = True

    def __init__(self):
        self.input = None

    def complete(self, system, payload, _timeout):
        self.input = {"system": system, "payload": payload}
        raise Captured


def read_dev(data):
    manifest = json.loads((data / "manifest.json").read_text())
    if manifest.get("frozen") is not True or manifest.get("counts") != {
        "dev": 50,
        "test": 50,
        "reserve": 23,
    }:
        raise ValueError("Expected the frozen HW3 dev bank")
    for name in ("questions.jsonl", "gold.jsonl"):
        if sha(data / name) != manifest["files"][name]["sha256"]:
            raise ValueError("Frozen bank changed")
    questions = [json.loads(line) for line in (data / "questions.jsonl").read_text().splitlines()]
    dev = sorted((q for q in questions if q["split"] == "dev"), key=lambda q: q["qid"])
    if len(dev) != 50 or len({q["qid"] for q in dev}) != 50:
        raise ValueError("Exactly 50 unique dev questions are required")
    return dev, manifest


def interleaved_jobs(jobs):
    positions = {qid: i for i, qid in enumerate(sorted({job["qid"] for job in jobs}))}

    def order(job):
        position = positions[job["qid"]]
        first = "baseline" if position % 2 == 0 else "mvp"
        return position, job["arm"] != first

    return sorted(jobs, key=order)


def prepare(args):
    questions, manifest = read_dev(args.data)
    prompt = files("news_rag").joinpath("prompts/answer.md").read_text(encoding="utf-8")
    if sha(args.index) != manifest["index"]["sha256"]:
        raise ValueError("Frozen index changed")
    arms = {
        "baseline": {"path": args.baseline, "reranker": None},
        "mvp": {"path": args.mvp, "reranker": args.mvp_reranker},
    }
    jobs = []
    with closing(retrieval.open_index(args.index)) as db:
        info = retrieval.snapshot(db)
        if info["id"] != manifest["index"]["snapshot_id"]:
            raise ValueError("Snapshot mismatch")
        for name, arm in arms.items():
            run = json.loads(arm["path"].read_text())
            expected_reranker = arm["reranker"] or "none"
            if (
                run.get("schema_version") != "hw3-rerankers-dev-v1"
                or run.get("mode") != "hybrid"
                or run.get("reranker") != expected_reranker
                or run["inputs"]["bank_manifest_sha256"] != sha(args.data / "manifest.json")
                or run["inputs"]["index_sha256"] != manifest["index"]["sha256"]
                or run["protocol"]["candidate_depth"] != 20
                or run["protocol"]["context"] != {"fragments": 8, "characters": 17000}
                or run["protocol"]["time_decay"] is not False
            ):
                raise ValueError("Wrong reranker arm, frozen inputs or context budget")
            arm["model_details"] = run["model"]
            if name == "baseline":
                candidate_pool_sha = run["inputs"]["candidate_pool_sha256"]
            elif run["inputs"]["candidate_pool_sha256"] != candidate_pool_sha:
                raise ValueError("Reranker arms must use the same frozen candidate pool")
            if run["index"]["snapshot_id"] != info["id"]:
                raise ValueError("Context snapshot mismatch")
            selected = {q["qid"]: q for q in run["queries"]}
            if set(selected) != {q["qid"] for q in questions}:
                raise ValueError("Contexts must contain exactly the same 50 dev IDs")
            for question in questions:
                qid = question["qid"]
                saved = selected[qid]
                if (
                    saved.get("split") != "dev"
                    or saved["as_of"] != question["as_of"]
                    or saved["question_sha256"]
                    != hashlib.sha256(question["question"].encode()).hexdigest()
                ):
                    raise ValueError("Question/context mismatch")
                ids = saved["context"]["chunk_ids"]
                hits = retrieval.eligible_hits(db, ids, as_of=question["as_of"])
                if [h["chunk_id"] for h in hits] != ids:
                    raise ValueError("Ineligible frozen context")
                context = select_context(hits, 8, 17000, fixed=True)
                dry = DryClient()
                pipeline = RAG(
                    args.index,
                    mode="hybrid",
                    embedder="bge-m3",
                    model=MODEL,
                    generator=dry,
                    timeout=TIMEOUT,
                    prompt=prompt,
                )
                try:
                    local_response, local_trace = pipeline.run(
                        Ask(**question_request(question)), context_ids=ids, snapshot_id=info["id"]
                    )
                except Captured:
                    local_response, local_trace = None, None
                bound = input_bound(**dry.input) if dry.input else 0
                jobs.append(
                    {
                        "qid": qid,
                        "arm": name,
                        "question": question["question"],
                        "as_of": question["as_of"],
                        "request": question_request(question),
                        "expected_action": saved["expected_action"],
                        "context_ids": ids,
                        "context": context,
                        "generator_input": dry.input,
                        "requires_api": dry.input is not None,
                        "input_token_upper_bound": bound,
                        "reservation_usd": str(reservation(bound)) if bound else "0",
                        "local_response": local_response,
                        "local_trace": local_trace,
                    }
                )
    jobs = interleaved_jobs(jobs)
    upper = sum(Decimal(j["reservation_usd"]) for j in jobs)
    budget = Decimal(args.budget_usd)
    if not budget.is_finite() or not 0 < budget <= 5 or upper > budget:
        raise ValueError("Plan exceeds the explicitly approved total budget")
    paths = {
        "index": args.index,
        "bank_manifest": args.data / "manifest.json",
        "questions": args.data / "questions.jsonl",
        "gold": args.data / "gold.jsonl",
        "baseline_contexts": args.baseline,
        "mvp_contexts": args.mvp,
        "runner": Path(__file__),
        "rag_code": Path(rag.__file__),
        "retrieval_code": Path(retrieval.__file__),
        "llm_code": Path(llm.__file__),
    }
    plan = {
        "schema": "hw3-generation-dev-v1",
        "model": MODEL,
        "provider": PROVIDER,
        "prompt": prompt,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "price_cap_per_million_usd": PRICE_CAP,
        "pricing_snapshot": {
            "checked_at": "2026-12-06",
            "currency": "USD",
            "prompt_per_million": 0.10,
            "completion_per_million": 0.95,
            "provider_slug": PROVIDER,
            "provider_label": "DeepInfra",
        },
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "timeout_seconds": TIMEOUT,
        "production_timeout_seconds": 30,
        "budget_usd": str(budget),
        "maximum_calls": 100,
        "maximum_planned_cost_usd": str(upper),
        "planned_calls": sum(j["requires_api"] for j in jobs),
        "rows": 100,
        "order_policy": (
            "Sequential sorted-qid pairs; even index baseline first, "
            "odd index MVP first; 25 pairs each; no retries"
        ),
        "goals": GOALS,
        "index_snapshot_id": info["id"],
        "paths": {k: str(v.resolve()) for k, v in paths.items()},
        "sha256": {k: sha(v) for k, v in paths.items()},
        "arms": {
            k: {"reranker": v["reranker"], "model_details": v["model_details"]}
            for k, v in arms.items()
        },
        "jobs": jobs,
        "test_inference_runs": 0,
        "judge_calls": 0,
        "pricing_sources": [
            "https://openrouter.ai/qwen/qwen3.6-35b-a3b",
            "https://openrouter.ai/docs/guides/routing/provider-selection#max-price",
            "https://openrouter.ai/docs/cookbook/administration/usage-accounting",
        ],
        "limitations": [
            "Fixed API model ID/provider; API does not expose an immutable weight revision.",
            "Generator is a starting fixed choice, not a measured winner of three models.",
            "Offline timeout60s evaluates quality completeness; production timeout is30s.",
        ],
    }
    target = args.output / "plan.json"
    if target.exists() and json.loads(target.read_text()) != plan:
        raise ValueError("Existing plan differs; choose a new output directory")
    write(target, plan)
    return plan


def question_request(question):
    return {"question": question["question"], "as_of": question["as_of"], "freshness": "off"}


class Budget:
    def __init__(self, directory, plan_sha, limit):
        self.directory, self.plan_sha, self.limit = directory, plan_sha, Decimal(limit)
        prior = self.records()
        self.used = sum(
            Decimal(r.get("generation", {}).get("charged_upper_bound_usd", "0")) for r in prior
        )
        self.calls = sum(
            r.get("generation", {}).get("reserved_cost_usd") is not None for r in prior
        )

    def records(self):
        result = []
        for path in self.directory.glob("records/*/*.json"):
            row = json.loads(path.read_text())
            if row["plan_sha256"] != self.plan_sha:
                raise ValueError("Prior answer belongs to another plan")
            result.append(row)
        return result

    def reserve(self, record, target, amount):
        if self.calls >= 100 or self.used + amount > self.limit:
            raise ProtocolError("Hard generation budget exhausted")
        record["state"] = "reserved"
        record["generation"].update(
            reserved_cost_usd=str(amount), charged_upper_bound_usd=str(amount)
        )
        write(target, record)  # Durable reservation precedes every potentially billable request.
        self.used += amount
        self.calls += 1


class CapturingClient(ChatClient):
    def __init__(self, job, record, target, budget, *, transport=None):
        super().__init__(MODEL, transport=transport)
        self.job, self.record, self.target, self.budget = job, record, target, budget

    def complete(self, system, payload, timeout):
        actual = {"system": system, "payload": payload}
        self.record["trace"]["generator_input"] = actual
        if actual != self.job["generator_input"] or not self.job["requires_api"]:
            raise ProtocolError("Live context differs from the frozen pre-call guard")
        bound = input_bound(system, payload)
        amount = reservation(bound)
        self.budget.reserve(self.record, self.target, amount)
        owner = self

        class RecordingHTTPClient(_REAL_HTTP_CLIENT):
            def post(self, url, **kwargs):
                body = kwargs["json"]
                if (
                    str(url) != "https://openrouter.ai/api/v1/chat/completions"
                    or body["model"] != MODEL
                    or body["max_tokens"] != MAX_OUTPUT_TOKENS
                    or body["temperature"] != 0
                    or body["provider"] != {"only": [PROVIDER], "allow_fallbacks": False}
                    or body.get("reasoning") != {"enabled": False}
                ):
                    raise ProtocolError(
                        "Request differs from the approved fixed endpoint/configuration"
                    )
                body["provider"]["max_price"] = PRICE_CAP
                owner.record["generation"]["request_json"] = body
                response = super().post(url, **kwargs)
                response.read()
                try:
                    document = response.json()
                except ValueError:
                    document = {"unparsed_body": response.text}
                generation = owner.record["generation"]
                generation["http_response"] = {
                    "status_code": response.status_code,
                    "json": document,
                }
                if isinstance(document, dict):
                    usage = document.get("usage")
                    generation["usage"] = usage
                    if isinstance(usage, dict):
                        prompt_tokens = usage.get("prompt_tokens")
                        completion_tokens = usage.get("completion_tokens")
                        if (
                            not isinstance(prompt_tokens, int)
                            or isinstance(prompt_tokens, bool)
                            or not 0 <= prompt_tokens <= bound
                            or not isinstance(completion_tokens, int)
                            or isinstance(completion_tokens, bool)
                            or not 0 <= completion_tokens <= MAX_OUTPUT_TOKENS
                        ):
                            generation["budget_violation"] = (
                                "Actual token usage violates the approved bound"
                            )
                    if isinstance(usage, dict) and usage.get("cost") is not None:
                        cost = Decimal(str(usage["cost"]))
                        if not cost.is_finite() or cost < 0:
                            raise ProtocolError("Invalid upstream billed cost")
                        generation.update(
                            actual_cost_usd=str(cost), charged_upper_bound_usd=str(cost)
                        )
                        if cost > amount:
                            generation["budget_violation"] = "Billed cost exceeded reservation"
                    choices = document.get("choices")
                    if (
                        isinstance(choices, list)
                        and choices
                        and isinstance(choices[0], dict)
                        and isinstance(choices[0].get("message"), dict)
                    ):
                        generation["raw"] = choices[0]["message"].get("content")
                write(owner.target, owner.record)
                return response

        with patch.object(llm.httpx, "Client", RecordingHTTPClient):
            raw, meta = super().complete(system, payload, timeout)
        self.record["generation"].update(raw=raw, meta=meta, usage=meta.get("usage"))
        self.record["trace"]["generation"] = meta
        write(self.target, self.record)
        actual_cost = self.record["generation"].get("actual_cost_usd")
        if actual_cost is not None and Decimal(actual_cost) > amount:
            raise ProtocolError("Billed cost exceeded the conservative reservation; stop the run")
        return raw, meta


def resume_done(path, plan_sha):
    if not path.exists():
        return False
    prior = json.loads(path.read_text())
    if prior["plan_sha256"] != plan_sha:
        raise ValueError("Answer provenance changed")
    if prior["state"] == "done":
        return True
    if prior.get("generation", {}).get("reserved_cost_usd") is not None:
        prior.update(
            state="done",
            error={
                "type": "UnknownOutcome",
                "message": "Previous request may have been billed; no automatic retry",
            },
        )
        write(path, prior)
        return True
    return False


def execute(args):
    target = args.output / "plan.json"
    plan_sha = sha(target)
    if not args.approved_plan_sha256 or args.approved_plan_sha256 != plan_sha:
        raise ValueError("Explicit root review of this exact plan SHA is required")
    plan = json.loads(target.read_text())
    for key, path in plan["paths"].items():
        if sha(path) != plan["sha256"][key]:
            raise ValueError(f"Frozen input/code changed: {key}")
    if plan["model"] != MODEL or plan["provider"] != PROVIDER or plan["rows"] != 100:
        raise ValueError("Unexpected fixed dev protocol")
    dev, _ = read_dev(Path(plan["paths"]["bank_manifest"]).parent)
    expected_jobs = {(arm, q["qid"]) for arm in ("baseline", "mvp") for q in dev}
    if len(plan["jobs"]) != 100 or {(j["arm"], j["qid"]) for j in plan["jobs"]} != expected_jobs:
        raise ValueError("Closed/non-dev or duplicate jobs in approved plan")
    pending = [
        j
        for j in plan["jobs"]
        if not resume_done(args.output / "records" / j["arm"] / f"{j['qid']}.json", plan_sha)
    ]
    if not pending:
        return
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if args.dotenv:
        os.environ["NEWS_RAG_DOTENV"] = str(args.dotenv.resolve())
    llm.load_settings()  # Credentials are read only inside the explicitly approved SDK process.
    if llm.completion_url() != "https://openrouter.ai/api/v1/chat/completions":
        raise ValueError("Only the approved OpenRouter endpoint is allowed")
    if os.getenv("NEWS_RAG_PROVIDER", PROVIDER) != PROVIDER:
        raise ValueError("Provider override differs from the fixed plan")
    if not ChatClient(MODEL).ready:
        raise ValueError("SDK credentials are not configured")
    budget = Budget(args.output, plan_sha, plan["budget_usd"])
    budget.records()
    index = Path(plan["paths"]["index"])
    pipelines = {}
    cold = {}
    for arm, configuration in plan["arms"].items():
        dry = DryClient()
        reranker = RERANKERS.get(configuration["reranker"])
        pipeline = RAG(
            index,
            mode="hybrid",
            embedder="bge-m3",
            model=MODEL,
            reranker=reranker,
            generator=dry,
            timeout=300,
            prompt=plan["prompt"],
        )
        job = next(j for j in plan["jobs"] if j["arm"] == arm and j["requires_api"])
        before = perf_counter()
        with suppress(Captured):
            pipeline.run(Ask(**job["request"]), snapshot_id=plan["index_snapshot_id"])
        if dry.input != job["generator_input"]:
            raise ValueError("Warmup output differs from saved contexts")
        cold[arm] = {
            "setup_and_first_pipeline_ms": (perf_counter() - before) * 1000,
            "paid_calls": 0,
            "warmup_qid": job["qid"],
        }
        encoder = retrieval.load_encoder(retrieval.model_spec("bge-m3"), None)
        cold[arm]["encoder"] = {
            "device": str(encoder.device),
            "parameter_dtype": str(next(encoder.parameters()).dtype),
        }
        if configuration["reranker"]:
            actual_model = rag.cross_encoder(configuration["reranker"])
            actual_dtype = str(next(actual_model.parameters()).dtype)
            if actual_dtype != configuration["model_details"]["parameter_dtype"]:
                raise ProtocolError("Live reranker dtype differs from the frozen source run")
            cold[arm]["reranker"] = {
                "device": str(actual_model.device),
                "parameter_dtype": actual_dtype,
                "model": configuration["model_details"]["model"],
                "revision": configuration["model_details"]["revision"],
            }
        pipeline.timeout = TIMEOUT
        pipelines[arm] = pipeline
    cold_path = args.output / "cold-setup.json"
    if cold_path.exists():
        cold_path = (
            args.output / f"cold-setup-resume-{datetime.now(UTC).strftime('%Y%m%dT%H%M%S%f')}.json"
        )
    write(cold_path, cold)
    for job in pending:
        path = args.output / "records" / job["arm"] / f"{job['qid']}.json"
        record = {
            "qid": job["qid"],
            "split": "dev",
            "arm": job["arm"],
            "plan_sha256": plan_sha,
            "expected_action": job["expected_action"],
            "state": "running",
            "response": None,
            "trace": {
                "request": job["request"],
                "snapshot": {"id": plan["index_snapshot_id"]},
                "mode": "hybrid",
                "embedder": "bge-m3",
                "model": MODEL,
                "prompt_sha256": plan["prompt_sha256"],
            },
            "error": None,
            "context_ids": job["context_ids"],
            "generation": {"actual_cost_usd": None},
            "started_at": datetime.now(UTC).isoformat(),
        }
        write(path, record)
        client = CapturingClient(job, record, path, budget)
        pipeline = pipelines[job["arm"]]
        pipeline.generator = client
        before = perf_counter()
        fatal = None
        try:
            response, trace = pipeline.run(
                Ask(**job["request"]), snapshot_id=plan["index_snapshot_id"]
            )
            if job["requires_api"] and not record["generation"].get("reserved_cost_usd"):
                raise ProtocolError("Unexpected local stop in a planned generation")
            record.update(response=response, trace=trace)
        except rag.RAGError as error:
            record["error"] = {"type": type(error).__name__, "message": str(error)}
        except Exception as error:
            record["error"] = {"type": type(error).__name__, "message": str(error)}
            fatal = error
        record.update(
            state="done",
            e2e_latency_ms=(perf_counter() - before) * 1000,
            finished_at=datetime.now(UTC).isoformat(),
        )
        write(path, record)
        print(
            job["arm"],
            job["qid"],
            "error" if record["error"] else record["response"]["status"],
            flush=True,
        )
        if fatal is not None:
            raise fatal
        if record["generation"].get("budget_violation"):
            raise ProtocolError(
                "Stopped after upstream token/cost contract violation; no more calls"
            )
    if sha(target) != plan_sha:
        raise ValueError("Plan changed during execution")


def project_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=project_path, required=True)
    parser.add_argument("--execute", action="store_true", help="Requires reviewed exact plan SHA")
    parser.add_argument("--approved-plan-sha256")
    parser.add_argument("--dotenv", type=project_path)
    parser.add_argument("--data", type=project_path)
    parser.add_argument("--index", type=project_path)
    parser.add_argument("--baseline", type=project_path)
    parser.add_argument("--mvp", type=project_path)
    parser.add_argument("--mvp-reranker", choices=RERANKERS)
    parser.add_argument("--budget-usd", default="5.00")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.execute:
            execute(args)
        else:
            if any(
                getattr(args, name) is None
                for name in ("data", "index", "baseline", "mvp", "mvp_reranker")
            ):
                parser.error("Preparation requires explicit data/index/baseline/mvp/mvp-reranker")
            plan = prepare(args)
            print(
                json.dumps(
                    {
                        "plan": str(args.output / "plan.json"),
                        "sha256": sha(args.output / "plan.json"),
                        "planned_calls": plan["planned_calls"],
                        "maximum_usd": plan["maximum_planned_cost_usd"],
                    }
                )
            )


if __name__ == "__main__":
    main()
