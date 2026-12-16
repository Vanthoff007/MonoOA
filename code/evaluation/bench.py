"""Latency and memory of one model, measured in a fresh process.

    .venv/bin/python code/evaluation/bench.py --model yolox --threads 4

Reports median and 90th-percentile latency over --runs runs after --warmup runs, and the
process memory (resident set size) after imports, after loading, and the peak.
These are desktop CPU numbers, not RB5 numbers.
"""
import argparse
import platform
import resource
import time

import numpy as np
import torch

from common import DEPTH_VARIANTS, PROJECT_ROOT, SEG_VARIANTS, base_config, variant_config, write_json
from obstacle.depth import build_depth
from obstacle.detector import YoloxDetector
from obstacle.preprocess import load_image
from obstacle.segmenter import build_segmenter
from obstacle.types import Detection

MODELS = ("yolox",) + SEG_VARIANTS + DEPTH_VARIANTS
BENCH_IMAGE = (PROJECT_ROOT / "data" / "diode" / "val" / "outdoor" / "scene_00022" /
               "scan_00193" / "00022_00193_outdoor_000_000.png")


def cpu_name() -> str:
    with open("/proc/cpuinfo", encoding="ascii", errors="replace") as f:
        for line in f:
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.machine()


def rss_mb() -> float:
    with open("/proc/self/status", encoding="ascii") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    raise RuntimeError("VmRSS not found")


def peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # Linux: kB


def timed(fn, warmup: int, runs: int) -> dict:
    for _ in range(warmup):
        fn()
    t = []
    for _ in range(runs):
        s = time.perf_counter()
        fn()
        t.append((time.perf_counter() - s) * 1e3)
    return {"median_ms": float(np.median(t)), "p90_ms": float(np.percentile(t, 90)),
            "runs": runs}


def bench(name: str, image: np.ndarray, warmup: int, runs: int) -> dict:
    base = base_config()
    if name == "yolox":
        model = YoloxDetector(base)
        return {"total": timed(lambda: model(image), warmup, runs)}
    if name in SEG_VARIANTS:
        seg = build_segmenter(variant_config(base, segmenter=name))
        h, w = image.shape[:2]
        box = Detection((w * 0.3, h * 0.3, w * 0.6, h * 0.8), 1.0, 0, "person")
        rgb = np.ascontiguousarray(image[:, :, ::-1])
        enc = timed(lambda: seg.predictor.set_image(rgb), warmup, runs)
        dec = timed(lambda: seg.predictor.predict(box=np.array(box.box_xyxy, np.float32),
                                                  multimask_output=False), warmup, runs)
        return {"image_encoder": enc, "per_box_decoder": dec}
    model = build_depth(variant_config(base, depth=name))
    return {"total": timed(lambda: model(image), warmup, runs)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--runs", type=int, default=20)
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    image = load_image(BENCH_IMAGE)
    after_import = rss_mb()
    with torch.no_grad():
        timings = bench(args.model, image, args.warmup, args.runs)
    result = {
        "model": args.model, "threads": args.threads, "image_hw": list(image.shape[:2]),
        "cpu": cpu_name(), "torch": torch.__version__,
        "rss_after_import_mb": after_import, "rss_end_mb": rss_mb(), "peak_rss_mb": peak_mb(),
        **timings,
    }
    print(result)
    write_json(f"bench_{args.model}.json", result)


if __name__ == "__main__":
    main()
