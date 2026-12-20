"""Timing summary for benchmarks. Pure Python/numpy."""
import numpy as np


def summarize_ms(samples: dict[str, list[float]], skip: int = 0) -> dict[str, dict[str, float]]:
    """Mean / median / 95th percentile per stage, dropping the first `skip` warm-up samples."""
    out = {}
    for name, values in samples.items():
        v = np.asarray(values[skip:], dtype=np.float64)
        if v.size == 0:
            continue
        out[name] = {"mean": float(v.mean()), "p50": float(np.median(v)),
                     "p95": float(np.percentile(v, 95)), "n": int(v.size)}
    return out


def format_table(summary: dict[str, dict[str, float]]) -> str:
    lines = ["| stage | mean ms | p50 ms | p95 ms | frames |", "|---|---|---|---|---|"]
    for name, s in summary.items():
        lines.append(f"| {name} | {s['mean']:.2f} | {s['p50']:.2f} | {s['p95']:.2f} | {s['n']} |")
    return "\n".join(lines)
