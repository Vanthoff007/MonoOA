"""Export YOLOX (Tiny and Nano), MiDaS v2.1 Small and Depth Anything V2 Small to static-shape ONNX.

Runs the upstream model code (third_party/), so it is run by hand. From the project root:
    .venv/bin/python code/realtime/export_onnx.py
Writes models/onnx/*.onnx. Uses torch's older (TorchScript) exporter, opset 17, no custom ops.
"""
import argparse
import sys
from pathlib import Path

import onnx
import onnx.version_converter
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from obstacle.config import DEFAULT_CONFIG, load_config, require_file, resolve  # noqa: E402
from obstacle.depth import DepthAnythingV2Metric  # noqa: E402
from obstacle.detector import YoloxDetector  # noqa: E402
from realtime.sizes import DAV2_SIZES, ONNX_OPSET, YOLOX_SIZE, onnx_name  # noqa: E402


def cpu_vits_config(path: Path) -> dict:
    cfg = load_config(path)
    cfg["device"] = "cpu"
    cfg["depth"]["depth_anything_v2"]["encoder"] = "vits"  # Apache-2.0, the size used on the drone
    return cfg


def midas_onnx(src: Path, out: Path) -> None:
    """The upstream MiDaS v2.1 Small ONNX file with our input and output names."""
    m = onnx.load(str(src))
    names = {m.graph.input[0].name: "input", m.graph.output[0].name: "depth"}
    for n in m.graph.node:
        n.input[:] = [names.get(i, i) for i in n.input]
        n.output[:] = [names.get(o, o) for o in n.output]
    for v in (m.graph.input[0], m.graph.output[0]):
        v.name = names[v.name]
    m = onnx.version_converter.convert_version(m, ONNX_OPSET)
    onnx.checker.check_model(m)
    out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, str(out))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {len(m.graph.node)} nodes)")


def export(model: torch.nn.Module, shape: tuple, out: Path, output_name: str) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    x = torch.zeros(shape, dtype=torch.float32)
    torch.onnx.export(model, (x,), str(out), dynamo=False, opset_version=ONNX_OPSET,
                      input_names=["input"], output_names=[output_name],
                      do_constant_folding=True)
    m = onnx.load(str(out))
    onnx.checker.check_model(m)
    domains = {n.domain for n in m.graph.node} - {"", "ai.onnx"}
    if domains:
        raise RuntimeError(f"{out.name} uses custom op domains {domains}")
    ops = sorted({n.op_type for n in m.graph.node})
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {len(m.graph.node)} nodes)")
    print(f"  ops: {', '.join(ops)}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--out", default="models/onnx")
    p.add_argument("--depth-sizes", nargs="+", default=list(DAV2_SIZES), choices=list(DAV2_SIZES))
    args = p.parse_args(argv)
    cfg = cpu_vits_config(Path(args.config))
    out = resolve(args.out)

    midas_onnx(require_file(resolve(cfg["depth"]["midas_small"]["weights"]), "MiDaS Small ONNX"),
               out / onnx_name("midas", "256"))
    for key, change in (("yolox", {}), ("yolox_tiny", cfg["detector_tiny"])):
        det = YoloxDetector({**cfg, "detector": {**cfg["detector"], **change}}).model
        det.head.decode_in_inference = False  # box decoding is done in numpy (realtime/post.py)
        with torch.no_grad():
            export(det, (1, 3, YOLOX_SIZE, YOLOX_SIZE), out / onnx_name(key), "raw")

    depth = DepthAnythingV2Metric(cfg).model
    for key in args.depth_sizes:
        h, w = DAV2_SIZES[key]
        with torch.no_grad():
            export(depth, (1, 3, h, w), out / onnx_name("dav2", key), "depth")
    return 0


if __name__ == "__main__":
    sys.exit(main())
