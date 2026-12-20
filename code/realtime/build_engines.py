"""Build TensorRT engines from the exported ONNX files (no upstream model code needed).

From the project root:
    .venv/bin/python code/realtime/build_engines.py            # FP16 (default)
    .venv/bin/python code/realtime/build_engines.py --fp32     # FP32, for comparison
Writes models/trt/<name>_<precision>.engine. Engines are tied to this GPU and TensorRT version.

TensorRT 11 builds "strongly typed" networks: each layer runs in the type the ONNX graph gives
it, and there is no FP16 builder flag any more. So for FP16 the FP32 ONNX is first converted to
an FP16 ONNX (inputs and outputs stay FP32), keeping a few precision-sensitive ops in FP32.
The FP32 ONNX files stay the shared export for SNPE / QNN.
"""
import argparse
import sys
import time
from pathlib import Path

import onnx
import tensorrt as trt
from onnxconverter_common import float16

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from obstacle.config import resolve  # noqa: E402
from realtime.sizes import DAV2_SIZES, onnx_name  # noqa: E402

LOGGER = trt.Logger(trt.Logger.WARNING)
# Ops kept in FP32 in the FP16 graph: the converter's defaults (Resize, Range, ...) plus
# normalisation and softmax, which lose accuracy in FP16.
FP32_OPS = float16.DEFAULT_OP_BLOCK_LIST + ["LayerNormalization", "Softmax"]


def fix_leftover_fp32_casts(model: onnx.ModelProto, keep_fp32_ops: list[str]) -> int:
    """Turn original Cast(to=FLOAT) nodes that feed only FP16 ops into Cast(to=FLOAT16).

    The converter keeps Cast(to=FLOAT) nodes from the original graph (for example the
    position-embedding cast in DINOv2) and records their outputs as FP16, so TensorRT's
    strongly typed parser then sees an FP16 + FP32 Add and rejects it. Returns the count fixed.
    """
    consumers: dict[str, list] = {}
    for node in model.graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    outputs = {o.name for o in model.graph.output}
    fixed = 0
    for node in model.graph.node:
        if node.op_type != "Cast" or "graph_output_cast" in node.name:
            continue
        to = next((a for a in node.attribute if a.name == "to"), None)
        if to is None or to.i != onnx.TensorProto.FLOAT or node.output[0] in outputs:
            continue
        users = consumers.get(node.output[0], [])
        if users and all(u.op_type not in keep_fp32_ops and u.op_type != "Cast" for u in users):
            to.i = onnx.TensorProto.FLOAT16
            fixed += 1
    return fixed


def to_fp16_onnx(src: Path, dst: Path, keep_fp32_ops: list[str]) -> Path:
    """Write an FP16 copy of an FP32 ONNX file (FP32 inputs/outputs). No model code is run."""
    model = float16.convert_float_to_float16(onnx.load(str(src)), keep_io_types=True,
                                             op_block_list=keep_fp32_ops)
    fixed = fix_leftover_fp32_casts(model, keep_fp32_ops)
    if fixed:
        print(f"  {src.name}: switched {fixed} leftover FP32 casts to FP16")
    onnx.checker.check_model(model)
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst))
    return dst


def engine_path(onnx_file: Path, out_dir: Path, precision: str) -> Path:
    return out_dir / f"{onnx_file.stem}_{precision}.engine"


def build(onnx_file: Path, out_file: Path, workspace_mb: int) -> None:
    if not onnx_file.is_file():
        raise FileNotFoundError(f"ONNX file not found: {onnx_file} (run export_onnx.py first)")
    builder = trt.Builder(LOGGER)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, LOGGER)
    if not parser.parse_from_file(str(onnx_file)):
        errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"could not parse {onnx_file}:\n{errors}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb << 20)
    t0 = time.perf_counter()
    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise RuntimeError(f"engine build failed for {onnx_file}")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_bytes(bytes(blob))
    print(f"wrote {out_file} ({out_file.stat().st_size / 1e6:.1f} MB, built in "
          f"{time.perf_counter() - t0:.0f} s)")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--onnx-dir", default="models/onnx")
    p.add_argument("--out", default="models/trt")
    p.add_argument("--fp32", action="store_true", help="build FP32 engines instead of FP16")
    p.add_argument("--workspace-mb", type=int, default=1024, help="builder scratch memory on the GPU")
    p.add_argument("--fp16-all", action="store_true",
                   help="also run LayerNormalization and Softmax in FP16 (faster, less accurate)")
    p.add_argument("--depth-sizes", nargs="+", default=list(DAV2_SIZES), choices=list(DAV2_SIZES))
    args = p.parse_args(argv)
    onnx_dir, out_dir = resolve(args.onnx_dir), resolve(args.out)
    precision = "fp32" if args.fp32 else ("fp16all" if args.fp16_all else "fp16")
    names = [onnx_name("yolox")] + [onnx_name("dav2", k) for k in args.depth_sizes]
    for name in names:
        src = onnx_dir / name
        if not src.is_file():
            raise FileNotFoundError(f"ONNX file not found: {src} (run export_onnx.py first)")
        graph = src
        if not args.fp32:
            keep = float16.DEFAULT_OP_BLOCK_LIST if args.fp16_all else FP32_OPS
            graph = to_fp16_onnx(src, out_dir / f"{src.stem}_{precision}.onnx", keep)
        build(graph, engine_path(src, out_dir, precision), args.workspace_mb)
    return 0


if __name__ == "__main__":
    sys.exit(main())
