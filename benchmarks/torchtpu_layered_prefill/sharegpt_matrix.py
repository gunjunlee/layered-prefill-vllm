"""Run requested GPT-OSS ShareGPT rates with one TP4 serving configuration."""

import argparse
import math
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmark import MODES, dataset_path, request_count, run_case, server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=MODES, required=True)
    parser.add_argument("--rates", type=float, nargs="+", required=True)
    parser.add_argument("--workdir", type=Path, default=Path("workloads"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--start-timeout", type=int, default=3000)
    args = parser.parse_args()
    for rate in args.rates:
        if not math.isfinite(rate) or rate <= 0 or rate != round(rate, 1):
            parser.error("rates must be positive and use at most one decimal place")
    args.output = args.output / args.method
    source = dataset_path(args.workdir, "gpt-oss", "sharegpt")
    with TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        data = dataset_path(workdir, "gpt-oss", "sharegpt")
        data.parent.mkdir()
        with server("gpt-oss", args.method + "-tp4", args, "600rr"):
            for rate in args.rates:
                count = request_count(600, rate)
                with source.open("rb") as samples:
                    rows = list(islice(samples, count))
                if len(rows) != count:
                    raise ValueError(f"{source} needs at least {count} records")
                data.write_bytes(b"".join(rows))
                run_case(
                    "gpt-oss",
                    "sharegpt",
                    rate,
                    count,
                    0,
                    args.port,
                    0,
                    workdir,
                    args.output / f"{rate:.1f}",
                )


if __name__ == "__main__":
    main()
