"""Prepare YOLOX for 8-bit use on the RB5's DSP. Writes files for Qualcomm's converter.

Run in the SDK's Python environment (it has onnxruntime; the project environment does not need it):
    python code/realtime/prepare_dsp.py --frames <list.txt of about 60 typical images>
Writes to models/snpe/: <name>_dsp.onnx, <name>_dsp.json (value ranges) and calibration inputs.

Three changes, because plain 8-bit conversion loses many detections:
1. The box, objectness and class outputs of each scale stay separate, so each gets its own range.
2. Channels are scaled to similar sizes before each SiLU and scaled back after it (the float
   result stays the same up to rounding).
3. Values below -8 are clipped before each SiLU, where SiLU is almost zero anyway.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from obstacle.config import resolve  # noqa: E402
from realtime.fold_graph import keep_outputs, tensor_shapes  # noqa: E402
from realtime.sizes import DETECTORS, RFDETR_DETECTORS, YOLOX_SIZE, onnx_name  # noqa: E402

DSP_DETECTORS = tuple(d for d in DETECTORS if d not in RFDETR_DETECTORS)

CLIP = 8.0              # values below -CLIP before a SiLU are clipped
MAX_RATIO = 8.0         # a channel is scaled up by at most this much relative to the largest
HEAD_CONCATS = ("/head/Concat", "/head/Concat_1", "/head/Concat_2")     # one per scale


def split_outputs(model: onnx.ModelProto) -> onnx.ModelProto:
    """Same network, ending in reg0, obj0, cls0, ... cls2 (the names code/rb5 reads)."""
    m = onnx.ModelProto()
    m.CopyFrom(model)
    shapes = tensor_shapes(m)
    concats = {n.name: n for n in m.graph.node if n.op_type == "Concat"}
    missing = [n for n in HEAD_CONCATS if n not in concats]
    if missing:
        raise RuntimeError(f"not a YOLOX export of this project, no node {missing}")
    new = {t: f"{part}{k}" for k, name in enumerate(HEAD_CONCATS)
           for part, t in zip(("reg", "obj", "cls"), concats[name].input)}
    for n in m.graph.node:
        n.input[:] = [new.get(i, i) for i in n.input]
        n.output[:] = [new.get(o, o) for o in n.output]
    del m.graph.output[:], m.graph.value_info[:]
    m.graph.output.extend(helper.make_tensor_value_info(v, onnx.TensorProto.FLOAT, shapes[k])
                          for k, v in new.items())
    return keep_outputs(m, list(new.values()))


def _consumers(graph: onnx.GraphProto) -> dict:
    use = {}
    for n in graph.node:
        for i in n.input:
            use.setdefault(i, []).append(n)
    return use


def silu_blocks(model: onnx.ModelProto) -> list:
    """(conv, sigmoid, mul, nodes reading the result) for every convolution followed by a SiLU."""
    use, found = _consumers(model.graph), []
    for conv in (n for n in model.graph.node if n.op_type == "Conv"):
        after = {n.op_type: n for n in use.get(conv.output[0], [])}
        if len(use.get(conv.output[0], [])) == 2 and set(after) == {"Sigmoid", "Mul"} \
                and after["Sigmoid"].output[0] in after["Mul"].input:
            found.append((conv, after["Sigmoid"], after["Mul"], use.get(after["Mul"].output[0], [])))
    return found


def channel_ranges(run, names: list, inputs) -> tuple[dict, dict]:
    """Largest and smallest value of every channel over all inputs. run(names, x) gives the tensors."""
    hi, lo = {}, {}
    for x in inputs:
        for n, v in zip(names, run(names, x)):
            a, b = v.max((0, 2, 3)), v.min((0, 2, 3))
            hi[n], lo[n] = np.maximum(hi.get(n, a), a), np.minimum(lo.get(n, b), b)
    if not hi:
        raise ValueError("no calibration images")
    return hi, lo


def encoding(lo: float, hi: float) -> list:
    """8-bit range in the form the converter's --quantization_overrides expects."""
    lo, hi = min(float(lo), 0.0), max(float(hi), 1e-3)
    scale = (hi - lo) / 255
    offset = round(lo / scale)
    return [{"bitwidth": 8, "min": offset * scale, "max": (offset + 255) * scale, "scale": scale,
             "offset": offset, "is_symmetric": "False"}]


def equalise(model: onnx.ModelProto, hi: dict, lo: dict) -> tuple[onnx.ModelProto, dict]:
    """(model with evened-out channels, value ranges for the converter)."""
    m = onnx.ModelProto()
    m.CopyFrom(model)
    weights = {t.name: t for t in m.graph.initializer}
    ranges, extra = {}, {}

    def rescale(name: str, factor: np.ndarray) -> None:
        w = numpy_helper.to_array(weights[name])
        weights[name].CopyFrom(numpy_helper.from_array((w * factor).astype(w.dtype), name))

    for conv, sigmoid, mul, readers in silu_blocks(m):
        y = conv.output[0]
        top = np.maximum(hi[y], 0.05)
        if not readers or any(n.op_type != "Conv" or n.input[0] != mul.output[0] for n in readers):
            ranges[y] = encoding(max(lo[y].min(), -CLIP), top.max())
            continue
        floor = max(top.max() / MAX_RATIO, 1.0)
        s = np.maximum(top, floor).astype(np.float32)
        for name in conv.input[1:]:
            rescale(name, 1.0 / s.reshape((-1,) + (1,) * (len(weights[name].dims) - 1)))
        for n in readers:
            groups = next((a.i for a in n.attribute if a.name == "group"), 1)
            rescale(n.input[1], s.reshape(-1, 1, 1, 1) if groups > 1 else s.reshape(1, -1, 1, 1))
        m.graph.initializer.append(numpy_helper.from_array(s.reshape(1, -1, 1, 1), y + "_scale"))
        extra[sigmoid.name] = helper.make_node("Mul", [y, y + "_scale"], [y + "_full"],
                                               name=conv.name + "_scale")
        sigmoid.input[0] = y + "_full"          # SiLU = y * sigmoid(y): only the sigmoid needs the size
        ranges[y] = encoding(-min(CLIP / floor, -(lo[y] / s).min()), 1.0)
        ranges[y + "_full"] = encoding(-CLIP, CLIP)
    nodes = [n for old in m.graph.node for n in ([extra[old.name]] if old.name in extra else []) + [old]]
    nodes = [onnx.NodeProto.FromString(n.SerializeToString()) for n in nodes]
    del m.graph.node[:]
    m.graph.node.extend(nodes)
    onnx.checker.check_model(m)
    return m, ranges


def _session(model: onnx.ModelProto):
    import onnxruntime as ort
    return ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])


def _with_outputs(model: onnx.ModelProto, names: list) -> onnx.ModelProto:
    m = onnx.ModelProto()
    m.CopyFrom(model)
    have = {o.name for o in m.graph.output}
    m.graph.output.extend(helper.make_tensor_value_info(n, onnx.TensorProto.FLOAT, None)
                          for n in names if n not in have)
    return m


def load_inputs(frames: Path) -> list:
    import cv2
    from realtime.prep import yolox_input
    out = []
    for name in frames.read_text().split():
        img = cv2.imread(name)
        if img is None:
            raise FileNotFoundError(f"cannot read image: {name}")
        out.append(np.array(yolox_input(img, YOLOX_SIZE)[0], np.float32))
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frames", type=Path, required=True, help="text file with one image path per line")
    p.add_argument("--model", default=DSP_DETECTORS[0], choices=DSP_DETECTORS)
    p.add_argument("--onnx-dir", default="models/snpe", help="where prepare_snpe.py wrote its models")
    p.add_argument("--out", default="models/snpe")
    a = p.parse_args(argv)
    out = resolve(a.out)
    src = resolve(a.onnx_dir) / onnx_name(a.model)
    inputs = load_inputs(a.frames)
    split = split_outputs(onnx.load(str(src)))
    names = [conv.output[0] for conv, *_ in silu_blocks(split)]
    ses = _session(_with_outputs(split, names))
    key = split.graph.input[0].name
    hi, lo = channel_ranges(lambda ns, x: ses.run(ns, {key: x}), names, inputs)
    ready, ranges = equalise(split, hi, lo)

    before, after = (_session(m).run(None, {key: inputs[0]}) for m in (split, ready))
    change = max(float(np.abs(x - y).max()) for x, y in zip(before, after))
    if not change < 0.01:
        raise RuntimeError(f"the float result changed by {change:.3g}; something is wrong")
    calib = out / f"{src.stem}_calib"
    calib.mkdir(parents=True, exist_ok=True)
    listed = []
    for i, x in enumerate(inputs):
        f = calib / f"{i}.raw"
        x.transpose(0, 2, 3, 1).tofile(f)       # the converter's inputs are channels-last
        listed.append(str(f))
    (calib / "list.txt").write_text("\n".join(listed) + "\n")
    onnx.save(ready, str(out / f"{src.stem}_dsp.onnx"))
    (out / f"{src.stem}_dsp.json").write_text(
        json.dumps({"activation_encodings": ranges, "param_encodings": {}}))
    print(f"{len(names)} SiLU blocks, {len(ranges)} ranges, {len(inputs)} calibration images, "
          f"float result changed by at most {change:.2g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
