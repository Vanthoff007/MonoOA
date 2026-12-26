"""Test set for checking the converted models with SNPE, on the laptop and on the RB5.

From the project root, after prepare_snpe.py:
    .venv/bin/python code/realtime/snpe_test.py make --frames <folder of PNG frames>
    (copy outputs/snpe_test plus the two .dlc files to the board and run run_board.sh there)
    .venv/bin/python code/realtime/snpe_test.py check --results <results folder copied back>
`make` writes each model's input frames as raw float32 files, plus the expected outputs from the
ONNX model on the CPU. `check` compares SNPE's outputs with those. Models converted with SNPE 2.50
take height x width x channels input, hence the default --layout nhwc (snpe-dlc-info shows it).
The board writes outputs to results/ and timings to speed/; read a timing on the laptop with
    snpe-diagview --input_log speed/<run>/SNPEDiag_0.log
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from obstacle.config import resolve  # noqa: E402
from realtime.compare import abs_rel, match_boxes  # noqa: E402
from realtime.post import yolox_decode, yolox_grids  # noqa: E402
from realtime.prep import dav2_input, yolox_input  # noqa: E402
from realtime.sizes import VDA_SIZES, YOLOX_SIZE, onnx_name  # noqa: E402

OUTPUT = {"yolox": "raw", "vda1": "depth"}
CONF, NMS = 0.35, 0.45
SPEED_FRAMES = {"yolox": 3000, "vda1": 60}  # about a minute each on the RB5's GPU
RUN_BOARD = """#!/bin/sh
# Run on the RB5 from this folder: sh run_board.sh. Needs yolox.dlc and vda1.dlc here, and the
# SDK's aarch64-ubuntu-gcc9.4 programs and libraries in bin/ and lib/ (or installed on the board).
# No CPU fallback on purpose: a model the GPU cannot run must fail, not quietly run on the CPU.
set -u
export PATH="$PWD/bin:$PATH" LD_LIBRARY_PATH="$PWD/lib:${LD_LIBRARY_PATH:-}"
failed=0
run() {  # run <results folder> <snpe-net-run options...>
  out=$1; shift
  mkdir -p "$out"
  if snpe-net-run "$@" --use_gpu --perf_profile high_performance --output_dir "$out" \\
      > "$out/log.txt" 2>&1; then echo "$out: ok"
  else echo "$out: FAILED, see $out/log.txt"; failed=1; fi
}
for model in yolox vda1; do
  for mode in default float16; do
    set -- --container "$model.dlc" --gpu_mode "$mode"
    run "results/${model}_gpu_${mode}" "$@" --input_list "$model.txt"
    run "speed/${model}_gpu_${mode}" "$@" --input_list "${model}_speed.txt" \\
      --profiling_level basic --keep_num_outputs 1
  done
done
exit $failed
"""


def model_input(key: str, frame: np.ndarray) -> tuple[np.ndarray, float]:
    """(1x3xHxW float32 input, YOLOX resize ratio) for one BGR frame."""
    if key == "yolox":
        return yolox_input(frame, YOLOX_SIZE)
    return dav2_input(frame, *VDA_SIZES["518"]), 1.0


def to_layout(x: np.ndarray, layout: str) -> np.ndarray:
    if layout not in ("nchw", "nhwc"):
        raise ValueError(f"layout must be nchw or nhwc, got {layout}")
    return np.ascontiguousarray(x.transpose(0, 2, 3, 1)) if layout == "nhwc" else x


def read_raw(path: Path, shape: tuple) -> np.ndarray:
    data = np.fromfile(path, np.float32)
    if data.size != int(np.prod(shape)):
        raise ValueError(f"{path.name} has {data.size} values, expected {shape}")
    return data.reshape(shape)


def make(a) -> int:
    import onnx
    from onnx.reference import ReferenceEvaluator
    files = sorted(Path(a.frames).glob("*.png"))
    if len(files) < a.count:
        raise FileNotFoundError(f"need {a.count} PNG frames in {a.frames}, found {len(files)}")
    picked = [files[i] for i in np.linspace(0, len(files) - 1, a.count).astype(int)]
    frames = [cv2.imread(str(f)) for f in picked]
    if any(f is None for f in frames):
        raise OSError("a frame could not be read")
    out = resolve(a.out)
    (out / "inputs").mkdir(parents=True, exist_ok=True)
    expected = {"frame_hw": np.array(frames[0].shape[:2])}
    for key, name in OUTPUT.items():
        model = onnx.load(str(resolve(a.onnx_dir) / onnx_name(key, "" if key == "yolox" else "518")))
        run = ReferenceEvaluator(model)
        lines, results = [], []
        for i, frame in enumerate(frames):
            x, ratio = model_input(key, frame)
            rel = f"inputs/{key}_{i}.raw"
            to_layout(x, a.layout).tofile(out / rel)
            lines.append(rel)
            results.append(run.run([name], {"input": x})[0])
            expected[f"{key}_ratio"] = np.array(ratio)
        (out / f"{key}.txt").write_text("\n".join(lines) + "\n")
        repeated = [lines[i % len(lines)] for i in range(SPEED_FRAMES[key])]
        (out / f"{key}_speed.txt").write_text("\n".join(repeated) + "\n")
        expected[key] = np.stack(results)
        print(f"{key}: {len(frames)} inputs, expected output {expected[key].shape[1:]}")
    np.savez_compressed(out / "expected.npz", **expected)
    (out / "run_board.sh").write_text(RUN_BOARD)
    return 0


def check(a) -> int:
    ref = np.load(resolve(a.out) / "expected.npz")
    hw = tuple(int(v) for v in ref["frame_hw"])
    grids, strides = yolox_grids(YOLOX_SIZE)
    runs = sorted(d for d in Path(a.results).iterdir() if d.is_dir())
    seen = 0
    for run in runs:
        key = run.name.split("_")[0]
        if key not in OUTPUT:
            continue
        seen += 1
        errors, counts = [], [0, 0, 0]
        for i, want in enumerate(ref[key]):
            raw = run / f"Result_{i}" / f"{OUTPUT[key]}.raw"
            if not raw.is_file():
                raise FileNotFoundError(f"{raw} is missing; see {run / 'log.txt'}")
            got = read_raw(raw, want.shape)
            if not np.isfinite(got).all():
                raise ValueError(f"{run.name}, frame {i}: output contains NaN or infinity")
            if key == "vda1":
                errors.append(abs_rel(got, want))
            else:
                r, t = (yolox_decode(v[0], grids, strides, float(ref["yolox_ratio"]), hw, CONF, NMS)
                        for v in (want, got))
                counts = [counts[0] + len(r), counts[1] + len(t), counts[2] + len(match_boxes(r, t))]
                errors.append(float(np.abs(got - want).max()))
        if key == "vda1":
            print(f"{run.name}: depth AbsRel vs ONNX, mean {np.mean(errors):.5f}, worst {max(errors):.5f}")
        else:
            print(f"{run.name}: boxes expected {counts[0]}, got {counts[1]}, matched {counts[2]}; "
                  f"largest raw difference {max(errors):.4g}")
    if not seen:
        raise FileNotFoundError(f"no yolox_* or vda1_* result folders in {a.results}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default="outputs/snpe_test")
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--frames", required=True)
    m.add_argument("--count", type=int, default=5)
    m.add_argument("--layout", default="nhwc", choices=["nhwc", "nchw"])
    m.add_argument("--onnx-dir", default="models/snpe")
    c = sub.add_parser("check")
    c.add_argument("--results", required=True)
    a = p.parse_args(argv)
    return make(a) if a.cmd == "make" else check(a)


if __name__ == "__main__":
    sys.exit(main())
