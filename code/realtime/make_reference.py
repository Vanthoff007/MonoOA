"""PyTorch FP32 reference outputs on frames from one video, for checking the engines.

Runs the upstream model code (third_party/), so it is run by hand. From the project root:
    .venv/bin/python code/realtime/make_reference.py --video <path to video>
Writes outputs/realtime/reference.npz: sampled frames, raw YOLOX output, and depth maps
at each engine size plus the upstream default size (for the resolution-loss check).
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from obstacle.config import DEFAULT_CONFIG, resolve  # noqa: E402
from obstacle.depth import DepthAnythingV2Metric  # noqa: E402
from obstacle.detector import YoloxDetector  # noqa: E402
from realtime.export_onnx import cpu_vits_config  # noqa: E402
from realtime.prep import dav2_input, yolox_input  # noqa: E402
from realtime.sizes import DAV2_SIZES, DAV2_UPSTREAM_INPUT, YOLOX_SIZE  # noqa: E402


def sample_frames(video: str, count: int) -> tuple[np.ndarray, list[int]]:
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise FileNotFoundError(f"could not open video: {video}")
    frames, idx = [], []
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    wanted = set(np.linspace(0, n - 1, count).astype(int).tolist()) if n > 0 else None
    i = 0
    while len(frames) < count:
        ok, frame = cap.read()
        if not ok:
            break
        if wanted is None and i % 25 == 0 or wanted is not None and i in wanted:  # 1 per second if unknown
            frames.append(frame)
            idx.append(i)
        i += 1
    cap.release()
    if not frames:
        raise RuntimeError(f"no frames read from {video}")
    return np.stack(frames), idx


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--video", required=True, help="path to a video file")
    p.add_argument("--frames", type=int, default=50)
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--out", default="outputs/realtime/reference.npz")
    args = p.parse_args(argv)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    frames, idx = sample_frames(args.video, args.frames)
    print(f"{len(frames)} frames of {frames.shape[2]}x{frames.shape[1]} from the video")
    cfg = cpu_vits_config(Path(args.config))
    det = YoloxDetector(cfg).model
    det.head.decode_in_inference = False
    depth = DepthAnythingV2Metric(cfg).model

    out = {"frames": frames, "frame_index": np.array(idx), "yolox": [], "upstream": []}
    out.update({f"depth_{k}": [] for k in DAV2_SIZES})
    t0 = time.perf_counter()
    with torch.no_grad():
        for n, frame in enumerate(frames):
            blob, _ = yolox_input(frame, YOLOX_SIZE)
            out["yolox"].append(det(torch.from_numpy(blob))[0].numpy())
            for k, (h, w) in DAV2_SIZES.items():
                out[f"depth_{k}"].append(depth(torch.from_numpy(dav2_input(frame, h, w)))[0].numpy())
            x, _ = depth.image2tensor(frame, DAV2_UPSTREAM_INPUT)
            out["upstream"].append(depth(x.cpu())[0].numpy())
            print(f"  frame {n + 1}/{len(frames)}  {time.perf_counter() - t0:.0f} s", end="\r")
    print()
    path = resolve(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: np.stack(v) if isinstance(v, list) else v for k, v in out.items()})
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
