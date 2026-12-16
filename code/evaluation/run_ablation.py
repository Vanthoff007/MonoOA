"""Run the whole ablation: benchmarks, DIODE accuracy, COCO accuracy, then the report.

    .venv/bin/python code/evaluation/run_ablation.py            # full run (about an hour or more on CPU)
    .venv/bin/python code/evaluation/run_ablation.py --quick    # 5 images per dataset, a smoke test

Each step runs in its own Python process so memory numbers are not mixed up.
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH_MODELS = ("yolox", "mobile_sam", "sam2", "dav2_vits", "dav2_vitb", "midas")


def run(script: str, *args: str) -> None:
    cmd = [sys.executable, "-W", "ignore", str(HERE / script), *args]
    print("\n$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--quick", action="store_true", help="5 images per dataset, 3 timed runs")
    p.add_argument("--threads", type=int, default=4, help="CPU threads for the benchmarks")
    args = p.parse_args()

    runs = ["--runs", "3", "--warmup", "1"] if args.quick else []
    for model in BENCH_MODELS:
        run("bench.py", "--model", model, "--threads", str(args.threads), *runs)
    limit = ["--limit", "5"] if args.quick else []
    run("eval_diode.py", *limit)
    run("eval_coco.py", *limit)
    run("report.py")


if __name__ == "__main__":
    main()
