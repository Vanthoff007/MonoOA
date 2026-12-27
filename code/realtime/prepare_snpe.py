"""Prepare the exported ONNX models for Qualcomm's SNPE converter (no SDK needed).

From the project root, after export_onnx.py (and export_vda.py for vda1):
    .venv/bin/python code/realtime/prepare_snpe.py
Writes models/snpe/<name>.onnx for the detector and the depth model: only the outputs the drone
uses, every tensor shape fixed, fully connected layers written as 1x1 convolutions (much faster
on the RB5's GPU), and no operation outside GPU_OPS. Stops with an error if an
unsupported operation is left. --check also runs both versions of each model on the CPU (slow
pure-Python evaluator) and reports the largest difference.
"""
import argparse
import collections
import sys
import time
from pathlib import Path

import numpy as np
import onnx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from obstacle.config import resolve  # noqa: E402
from realtime.fold_graph import fold_static_graph, keep_outputs, non_static_tensors  # noqa: E402
from realtime.matmul_conv import matmul_to_conv  # noqa: E402
from realtime.sizes import onnx_name  # noqa: E402

# ONNX operations used by our models that Qualcomm's "Supported Operations" table maps to a GPU
# implementation (docs.qualcomm.com, 80-63442-10, read 2026-12-25). Erf, Div and Mul only count
# here as parts of the GELU pattern the converter recognises, or as plain element-wise maths.
GPU_OPS = {"Add", "Concat", "Conv", "ConvTranspose", "Div", "Erf", "Gather", "InstanceNormalization",
           "LayerNormalization", "MatMul", "MaxPool", "Mul", "Relu", "Reshape", "Resize", "Sigmoid",
           "Slice", "Softmax", "Squeeze", "Transpose", "Unsqueeze"}
MODELS = {"yolox_tiny": ("", ["raw"]), "yolox": ("", ["raw"]),
          "vda1": ("518", ["depth"]), "dav2": ("518", ["depth"])}


def prepare(model: onnx.ModelProto, outputs: list[str]) -> onnx.ModelProto:
    """Fold the graph, use 1x1 convolutions for fixed weights, check nothing unsupported is left."""
    out = matmul_to_conv(fold_static_graph(keep_outputs(model, outputs)))
    onnx.checker.check_model(out)
    bad = sorted({n.op_type for n in out.graph.node} - GPU_OPS)
    if bad:
        raise RuntimeError(f"operations without a listed GPU implementation: {bad}")
    loose = non_static_tensors(out)
    if loose:
        raise RuntimeError(f"{len(loose)} tensors still have no fixed shape, e.g. {loose[:3]}")
    return out


def largest_difference(a: onnx.ModelProto, b: onnx.ModelProto, output: str) -> tuple[float, float]:
    """(largest absolute, largest relative) difference between two models on one random input."""
    from onnx.reference import ReferenceEvaluator
    dims = [d.dim_value for d in a.graph.input[0].type.tensor_type.shape.dim]
    x = np.random.default_rng(0).standard_normal(dims).astype(np.float32)
    ya, yb = (ReferenceEvaluator(m).run([output], {m.graph.input[0].name: x})[0] for m in (a, b))
    if ya.shape != yb.shape:
        raise RuntimeError(f"output shape changed: {ya.shape} -> {yb.shape}")
    if not (np.isfinite(ya).all() and np.isfinite(yb).all()):
        raise RuntimeError("output contains NaN or infinity")
    diff = np.abs(ya - yb)
    return float(diff.max()), float((diff / np.maximum(np.abs(ya), 1e-6)).max())


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--models", nargs="+", default=["yolox_tiny"], choices=list(MODELS))
    p.add_argument("--onnx-dir", default="models/onnx")
    p.add_argument("--out", default="models/snpe")
    p.add_argument("--check", action="store_true", help="compare with the original on the CPU")
    a = p.parse_args(argv)
    out_dir = resolve(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for key in a.models:
        size, outputs = MODELS[key]
        src = resolve(a.onnx_dir) / onnx_name(key, size)
        if not src.is_file():
            raise FileNotFoundError(f"{src} not found; run the export scripts first")
        original = onnx.load(str(src))
        ready = prepare(original, outputs)
        dst = out_dir / src.name
        onnx.save(ready, str(dst))
        ops = collections.Counter(n.op_type for n in ready.graph.node)
        print(f"{dst.name}: {len(original.graph.node)} -> {len(ready.graph.node)} nodes, "
              f"{src.stat().st_size / 1e6:.1f} -> {dst.stat().st_size / 1e6:.1f} MB")
        print("  ops:", ", ".join(f"{k} {v}" for k, v in sorted(ops.items())))
        if a.check:
            t = time.time()
            absolute, relative = largest_difference(original, ready, outputs[0])
            print(f"  largest difference from the original: {absolute:.3g} absolute, "
                  f"{relative:.3g} relative ({time.time() - t:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
