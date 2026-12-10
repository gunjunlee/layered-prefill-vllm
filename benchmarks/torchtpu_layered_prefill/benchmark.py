"""Prepare PR #62690 workloads and run individual TorchTPU serving cases."""

import argparse
import contextlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import date
from decimal import ROUND_CEILING, Decimal
from itertools import islice
from pathlib import Path

MODELS = {
    "qwen": ("Qwen/Qwen3-30B-A3B", "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39", 16),
    "gpt-oss": (
        "unsloth/gpt-oss-20b-BF16",
        "5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e",
        12,
    ),
}
PLACEMENTS = {"tp4": (4, 1), "tp2pp2": (2, 2)}
MODES = {
    "chunked": "chunked 512",
    "chunked-8192": "chunked 8192",
    "layered": "layered",
}
REFERENCE = (
    "https://raw.githubusercontent.com/vllm-project/vllm/"
    "124acbbe0e469fa2fbe2677333398ad2e392dfd5/"
    "benchmarks/benchmark_layered_prefill.py"
)
TTFT_SLO_MS = {"sharegpt": 5000, "arxiv": 10000}
ITL_SLO_MS = 150
MAX_MODEL_LEN = 32768
MAX_NUM_SEQS = 512
VLLM = str(Path(sys.executable).with_name("vllm"))


def dataset_path(workdir: Path, model: str, dataset: str) -> Path:
    return workdir / model / f"{dataset}.jsonl"


def prepare(
    workdir: Path,
    models: list[str],
    names: list[str],
    count: int,
    gpt_oss_template_date: date | None = None,
) -> None:
    from transformers import AutoTokenizer

    workdir.mkdir(parents=True, exist_ok=True)
    source = workdir / "reference.py"
    urllib.request.urlretrieve(REFERENCE, source)
    spec = importlib.util.spec_from_file_location("reference", source)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    for model in models:
        model_id, revision, _ = MODELS[model]
        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        if model == "gpt-oss" and gpt_oss_template_date is not None:
            date_expression = 'strftime_now("%Y-%m-%d")'
            template = tokenizer.get_chat_template()
            if template.count(date_expression) != 1:
                raise ValueError("Unexpected GPT-OSS date expression in chat template")
            tokenizer.chat_template = template.replace(
                date_expression, json.dumps(gpt_oss_template_date.isoformat())
            )
        for name in names:
            path = dataset_path(workdir, model, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            candidates = (
                reference.sharegpt_requests(tokenizer, 0)
                if name == "sharegpt"
                else reference.arxiv_requests(tokenizer)
            )
            rows, skipped = reference.sample_dataset(
                candidates, tokenizer, name, count, MAX_MODEL_LEN
            )
            with path.open("w") as output:
                for row in rows:
                    row["output_tokens"] = min(row["output_tokens"], 256)
                    output.write(json.dumps(row) + "\n")
            print(f"{path}: {count} requests, {skipped} over context", flush=True)


def compile_sizes(budget: int) -> list[int]:
    return [2**power for power in range(4, budget.bit_length())]


def request_count(base: int, rate: float) -> int:
    scaled = (base * Decimal(str(rate))).to_integral_value(rounding=ROUND_CEILING)
    return max(base, int(scaled))


def server_command(model: str, budget: int, groups: int, port: int, tp: int, pp: int):
    model_id, revision, _ = MODELS[model]
    return [
        VLLM,
        "serve",
        model_id,
        "--revision",
        revision,
        "--served-model-name",
        model_id,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        "--tensor-parallel-size",
        str(tp),
        "--pipeline-parallel-size",
        str(pp),
        "--no-async-scheduling",
        "--no-enable-prefix-caching",
        "--max-model-len",
        str(MAX_MODEL_LEN),
        "--max-num-seqs",
        str(MAX_NUM_SEQS),
        "--gpu-memory-utilization",
        "0.85",
        "--max-num-batched-tokens",
        str(budget),
        "--num-layer-groups",
        str(groups),
        "--compilation-config",
        json.dumps({"compile_sizes": compile_sizes(budget)}),
    ]


@contextlib.contextmanager
def server(model: str, schedule: str, args: argparse.Namespace, phase: str):
    mode, placement = schedule.rsplit("-", 1)
    tp, pp = PLACEMENTS[placement]
    if mode == "layered":
        budget, groups = 8192 // pp, MODELS[model][2] // pp
    else:
        budget, groups = (512 if mode == "chunked" else 8192), 1
    cmd = server_command(model, budget, groups, args.port, tp, pp)
    env = os.environ | {
        "TPU_PP_LONE_PROMPT_CHUNKS": "0",
        "TPU_PP_EQUAL_COST_CHUNKS": "0",
    }
    log_dir = args.output / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{model}-{schedule}-{phase}.log"
    with log_path.open("w") as log:
        proc = subprocess.Popen(
            cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env
        )
        try:
            deadline = time.monotonic() + args.start_timeout
            while time.monotonic() < deadline and proc.poll() is None:
                try:
                    url = f"http://127.0.0.1:{args.port}/health"
                    with urllib.request.urlopen(url, timeout=3):
                        break
                except (OSError, urllib.error.URLError):
                    time.sleep(2)
            else:
                raise RuntimeError(f"Server did not become ready. See {log_path}")
            print(f"Ready: {model} {schedule}", flush=True)
            prewarm(model, budget, args.port)
            yield
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


def prewarm(model: str, budget: int, port: int) -> None:
    for size in compile_sizes(budget):
        body = {
            "model": MODELS[model][0],
            "prompt": [42] * size,
            "max_tokens": 2,
            "temperature": 0,
            "ignore_eos": True,
        }
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=900) as response:
            if json.load(response)["usage"]["completion_tokens"] != 2:
                raise RuntimeError(f"Prewarm failed for {model} at {size} tokens")
        print(f"Warmup: {model} {size} tokens", flush=True)


def summarize(result: dict, dataset: str) -> dict:
    count = result["num_prompts"]
    timings = zip(
        result["ttfts"],
        result["itls"],
        result["output_lens"],
        result["errors"],
        strict=True,
    )
    if any(
        len(result[key]) != count for key in ("ttfts", "itls", "output_lens", "errors")
    ):
        raise ValueError("Missing per-request timings")
    ttft_passed = itl_passed = attained = 0
    for ttft, intervals, length, error in timings:
        if error or length <= 0:
            continue
        if length > 1 and not intervals:
            raise ValueError("Missing ITL measurements for a multi-token response")
        meets_ttft = 0 <= ttft * 1000 <= TTFT_SLO_MS[dataset]
        meets_itl = all(0 <= delay * 1000 <= ITL_SLO_MS for delay in intervals)
        ttft_passed += meets_ttft
        itl_passed += meets_itl
        attained += meets_ttft and meets_itl
    return {
        "requests": count,
        "completed": result["completed"],
        "request_throughput": result["request_throughput"],
        "mean_ttft_ms": result["mean_ttft_ms"],
        "p95_ttft_ms": result["p95_ttft_ms"],
        "p99_ttft_ms": result["p99_ttft_ms"],
        "mean_itl_ms": result["mean_itl_ms"],
        "p99_itl_ms": result["p99_itl_ms"],
        "slo_attainment_pct": 100 * attained / count,
        "ttft_attainment_pct": 100 * ttft_passed / count,
        "itl_attainment_pct": 100 * itl_passed / count,
    }


def case_path(output: Path, dataset: str, rate: float, seed: int) -> Path:
    return output / f"{dataset}-{rate:.1f}-seed{seed}.json"


def load_case(path: Path, requests: int) -> dict | None:
    if path.is_file():
        result = json.loads(path.read_text())
        if result["num_prompts"] == requests and result["completed"] > 0:
            return result
    return None


def run_case(
    model: str,
    dataset: str,
    rate: float,
    requests: int,
    seed: int,
    port: int,
    warmup_seconds: float,
    workdir: Path,
    output: Path,
) -> dict:
    from huggingface_hub import snapshot_download

    path = case_path(output, dataset, rate, seed)
    cached = load_case(path, requests)
    if cached is not None:
        return cached

    model_id, revision, _ = MODELS[model]
    tokenizer = snapshot_download(model_id, revision=revision, local_files_only=True)
    data = dataset_path(workdir, model, dataset)
    warmup_count = int(warmup_seconds * rate)
    needed = max(requests, warmup_count)
    with data.open() as samples:
        if sum(1 for _ in islice(samples, needed)) < needed:
            raise ValueError(f"{data} needs at least {needed} request records")
    output.mkdir(parents=True, exist_ok=True)
    cmd = [
        VLLM,
        "bench",
        "serve",
        "--tokenizer",
        tokenizer,
        "--model",
        model_id,
        "--base-url",
        f"http://127.0.0.1:{port}",
        "--backend",
        "vllm",
        "--endpoint",
        "/v1/completions",
        "--dataset-name",
        "custom",
        "--dataset-path",
        str(data),
        "--custom-output-len",
        "-1",
        "--temperature",
        "0",
        "--disable-shuffle",
        "--skip-chat-template",
        "--no-oversample",
        "--request-rate",
        str(rate),
        "--burstiness",
        "1",
        "--seed",
        str(seed),
        "--percentile-metrics",
        "ttft,tpot,itl,e2el",
        "--metric-percentiles",
        "50,90,95,99,100",
        "--disable-tqdm",
    ]
    with path.with_suffix(".log").open("w") as log:
        if warmup_count:
            subprocess.run(
                [*cmd, "--num-prompts", str(warmup_count)],
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5):
            pass
        subprocess.run(
            [
                *cmd,
                "--num-prompts",
                str(requests),
                "--save-result",
                "--save-detailed",
                "--result-dir",
                str(output),
                "--result-filename",
                path.with_suffix(".partial.json").name,
            ],
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    partial = path.with_suffix(".partial.json")
    result = json.loads(partial.read_text())
    summarize(result, dataset)
    if result["completed"] < requests:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5):
                pass
        except OSError:
            partial.replace(path.with_suffix(".failed.json"))
            raise
        if not result["completed"]:
            partial.replace(path.with_suffix(".failed.json"))
            raise RuntimeError(f"No requests completed. See {path.with_suffix('.log')}")
    partial.replace(path)
    print(
        json.dumps(
            {
                "model": model,
                "dataset": dataset,
                "rate": rate,
                **summarize(result, dataset),
            }
        ),
        flush=True,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--workdir", type=Path, default=Path("workloads"))
    prep.add_argument(
        "--datasets", nargs="+", choices=tuple(TTFT_SLO_MS), default=tuple(TTFT_SLO_MS)
    )
    prep.add_argument(
        "--models", nargs="+", choices=tuple(MODELS), default=tuple(MODELS)
    )
    prep.add_argument("--requests", type=int, default=1200)
    prep.add_argument("--gpt-oss-template-date", type=date.fromisoformat)
    server = sub.add_parser("serve")
    server.add_argument("--model", choices=tuple(MODELS), default="gpt-oss")
    server.add_argument("--budget", type=int, choices=(512, 4096, 8192), required=True)
    server.add_argument("--groups", type=int, default=1)
    server.add_argument("--tp", type=int, default=4)
    server.add_argument("--pp", type=int, default=1)
    server.add_argument("--port", type=int, default=8000)
    run = sub.add_parser("bench")
    run.add_argument("--model", choices=tuple(MODELS), default="gpt-oss")
    run.add_argument("--dataset", choices=tuple(TTFT_SLO_MS), required=True)
    run.add_argument("--rates", type=float, nargs="+", required=True)
    run.add_argument("--requests", type=int, default=600)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--port", type=int, default=8000)
    run.add_argument("--warmup-seconds", type=float, default=60)
    run.add_argument("--workdir", type=Path, default=Path("workloads"))
    run.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(
            args.workdir,
            args.models,
            args.datasets,
            args.requests,
            args.gpt_oss_template_date,
        )
    elif args.command == "serve":
        subprocess.run(
            server_command(
                args.model, args.budget, args.groups, args.port, args.tp, args.pp
            ),
            check=True,
        )
    else:
        for rate in args.rates:
            run_case(
                args.model,
                args.dataset,
                rate,
                request_count(args.requests, rate),
                args.seed,
                args.port,
                args.warmup_seconds,
                args.workdir,
                args.output,
            )


if __name__ == "__main__":
    main()
