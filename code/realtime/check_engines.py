"""Check TensorRT engines against the PyTorch FP32 reference (no upstream model code needed).

From the project root, after make_reference.py and build_engines.py:
    .venv/bin/python code/realtime/check_engines.py
Prints depth AbsRel (engine vs FP32 at the same size, and vs the upstream 518 x 686 input),
box match rate, and per-object distance differences. Writes outputs/realtime/check.md.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from obstacle.config import DEFAULT_CONFIG, load_config, resolve  # noqa: E402
from realtime.build_engines import engine_path  # noqa: E402
from realtime.compare import abs_rel, match_boxes  # noqa: E402
from realtime.post import box_distance, yolox_decode, yolox_grids  # noqa: E402
from realtime.prep import dav2_input, yolox_input  # noqa: E402
from realtime.sizes import DAV2_SIZES, YOLOX_SIZE, onnx_name  # noqa: E402
from realtime.trt_runtime import TrtEngine, init_cuda  # noqa: E402


def run(engine: TrtEngine, x: np.ndarray, out_name: str) -> np.ndarray:
    engine.input()[...] = x
    engine.launch()
    engine.sync()
    return engine.output(out_name).copy()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--reference", default="outputs/realtime/reference.npz")
    p.add_argument("--precision", default="fp16", choices=["fp16", "fp16all", "fp32"])
    p.add_argument("--onnx-dir", default="models/onnx")
    p.add_argument("--engines", default="models/trt")
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--out", default="outputs/realtime/check.md")
    args = p.parse_args(argv)
    ref = np.load(resolve(args.reference))
    cfg = load_config(Path(args.config))
    d, dist = cfg["detector"], cfg["distance"]
    onnx_dir, eng_dir = resolve(args.onnx_dir), resolve(args.engines)
    init_cuda()
    frames = ref["frames"]
    hw = frames.shape[1:3]
    grids, strides = yolox_grids(YOLOX_SIZE)
    lines = [f"# Engine check ({args.precision}, {len(frames)} frames)", ""]

    def decode(raw, ratio):
        return yolox_decode(raw, grids, strides, ratio, hw, float(d["conf_threshold"]),
                            float(d["nms_threshold"]))

    det = TrtEngine(engine_path(onnx_dir / onnx_name("yolox"), eng_dir, args.precision))
    ref_boxes, eng_boxes = [], []
    n_ref = n_eng = n_match = 0
    for frame, raw_ref in zip(frames, ref["yolox"]):
        blob, ratio = yolox_input(frame, YOLOX_SIZE)
        rb, eb = decode(raw_ref, ratio), decode(run(det, blob, "raw"), ratio)
        ref_boxes.append(rb)
        eng_boxes.append(eb)
        n_ref, n_eng, n_match = n_ref + len(rb), n_eng + len(eb), n_match + len(match_boxes(rb, eb))
    det.close()
    rate = n_match / max(n_ref, n_eng, 1)
    lines += [f"YOLOX boxes: reference {n_ref}, engine {n_eng}, matched {n_match} "
              f"(IoU >= 0.5, same class) -> match rate {rate:.3f}", ""]

    lines += ["| depth size | AbsRel engine vs FP32 same size | AbsRel FP32 vs upstream 518x686 "
              "| AbsRel engine vs upstream | objects | median abs distance diff (m) |",
              "|---|---|---|---|---|---|"]
    for key, (h, w) in DAV2_SIZES.items():
        path = engine_path(onnx_dir / onnx_name("dav2", key), eng_dir, args.precision)
        if not path.is_file():
            lines.append(f"| {h}x{w} | engine missing | | | | |")
            continue
        eng = TrtEngine(path)
        a_same, a_res, a_up, ddiff = [], [], [], []
        for i, frame in enumerate(frames):
            out = run(eng, dav2_input(frame, h, w), "depth")[0]
            fp32 = ref[f"depth_{key}"][i]
            a_same.append(abs_rel(out, fp32))
            a_res.append(abs_rel(fp32, ref["upstream"][i]))
            a_up.append(abs_rel(out, ref["upstream"][i]))
            for b in ref_boxes[i]:
                args_d = (b.xyxy, hw, float(dist["box_shrink"]), float(dist["percentile"]),
                          int(dist["min_pixels"]))
                x, y = box_distance(out, *args_d), box_distance(ref["upstream"][i], *args_d)
                if x is not None and y is not None:
                    ddiff.append(abs(x - y))
        eng.close()
        med = f"{np.median(ddiff):.2f}" if ddiff else "n/a"
        lines.append(f"| {h}x{w} | {np.nanmean(a_same):.4f} | {np.nanmean(a_res):.4f} | "
                     f"{np.nanmean(a_up):.4f} | {len(ddiff)} | {med} |")
    text = "\n".join(lines) + "\n"
    print(text)
    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
