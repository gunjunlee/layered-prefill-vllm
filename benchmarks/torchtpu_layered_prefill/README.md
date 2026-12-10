# GPT-OSS-20B ShareGPT on four TPU v6e chips

The sustained comparison offers 7.0, 7.5 and 8.0 requests per second for 4,200, 4,500 and 4,800 requests per method. Each run drains its final response before the next run begins. TTFT is measured from the client. A request meets the SLO if its TTFT is at most 5 seconds and every interval between consecutive output tokens is at most 150 ms. [Sustained runs and TTFT deciles](results.md) · [Earlier fixed-count runs](short-runs.md)

## Runtime and workload

- Each server uses one v6e-4 VM with TP4, PP1, BF16 weights, max model length 32,768, max sequences 512, memory utilization 0.85, synchronous scheduling and disabled prefix caching.
- Chunked prefill uses one layer group and a budget of 512 or 8,192 tokens. Layered prefill uses 12 layer groups and an 8,192-token budget. All methods use the compiled runner. Each server warms up the powers of two from 16 through its token budget, including 256, before its first measured rate.
- The client uses the ShareGPT loader from the reference PR, the same ordered prefix for all methods at an offered rate, per-request output caps up to 256 tokens, greedy sampling and seed 0 for Poisson arrivals. [Reference benchmark](https://github.com/vllm-project/vllm/blob/124acbbe0e469fa2fbe2677333398ad2e392dfd5/benchmarks/benchmark_layered_prefill.py)
- The measurements use the vLLM v0.34.0 scheduler backport in this branch, TorchTPU plugin commit `4e0cf776892d60e7b002ba65e5c7fd6637c82463` with the included patch, torch 2.13.0+cpu, torch_tpu 0.3.0, libtpu 0.0.50, transformers 5.22.2 and datasets 5.2.0. The BF16 checkpoint revision is `5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e`. [Checkpoint](https://huggingface.co/unsloth/gpt-oss-20b-BF16/tree/5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e)

## Reproduce the measurements

Run the following on each v6e-4 using Python 3.12, uv, Git and libibverbs1.

```bash
git clone --single-branch --branch feat/torchtpu-layered-prefill-v034 \
  https://github.com/gunjunlee/layered-prefill-vllm.git vllm
bench="$PWD/vllm/benchmarks/torchtpu_layered_prefill"
git init vllm-torchtpu
git -C vllm-torchtpu fetch --depth=1 https://github.com/vllm-project/vllm-torchtpu.git \
  4e0cf776892d60e7b002ba65e5c7fd6637c82463
git -C vllm-torchtpu switch --detach FETCH_HEAD
git -C vllm-torchtpu apply "$bench/torchtpu.patch"

uv venv --python 3.12 .venv
source .venv/bin/activate
UV_TORCH_BACKEND=cpu VLLM_TARGET_DEVICE=empty uv pip install -e ./vllm -e ./vllm-torchtpu datasets==5.2.0 transformers==5.22.2 setuptools
python "$bench/benchmark.py" prepare --models gpt-oss --datasets sharegpt \
  --requests 4800 --gpt-oss-template-date 2026-12-10
sha256sum workloads/gpt-oss/sharegpt.jsonl
```

The expected SHA-256 is `048a20d076b5ca5e5f63ed009a579354fb79b29c0fdea774c2cd98e892adb726`. The fixed date reproduces the date in the GPT-OSS system prompt. The runner selects the first 4,200 or 4,500 records for the lower rates.

On the first VM, run these commands in order.

```bash
python "$bench/sharegpt_matrix.py" --output results --method layered --rates 8.0 7.5
python "$bench/sharegpt_matrix.py" --output results --method chunked --rates 8.0
python "$bench/sharegpt_matrix.py" --output results --method chunked-8192 --rates 8.0 7.5
```

On the second VM, run these commands in order.

```bash
python "$bench/sharegpt_matrix.py" --output results --method chunked --rates 7.5
python "$bench/sharegpt_matrix.py" --output results --method chunked --rates 7.0
python "$bench/sharegpt_matrix.py" --output results --method chunked-8192 --rates 7.0
python "$bench/sharegpt_matrix.py" --output results --method layered --rates 7.0
```

Each invocation starts a server and writes its log under the method's output directory. Measured timings are in one detailed `vllm bench serve` JSON per rate. To reproduce the deciles, sort requests by client start time, split them into ten equally sized groups and compute the mean, p95 and p99 of TTFT for the completed requests inside each group. Failed requests count as SLO misses.
