"""Save every n-th frame of a video as JPEG, for labelling in a tool such as CVAT.

  python code/aerial/sample_frames.py <video> --out <folder> [--every-n 25] [--max-frames 300]

Frame files are named <video stem>_<frame index>.jpg so labels can be traced back.
"""
import argparse
from pathlib import Path

import cv2
import yaml

DEFAULT_CFG = Path(__file__).resolve().parents[1] / "configs" / "aerial.yaml"


def sample(video: Path, out: Path, every_n: int, max_frames: int) -> int:
    if every_n < 1:
        raise ValueError("every_n must be at least 1")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"could not open video: {video}")
    out.mkdir(parents=True, exist_ok=True)
    saved = idx = 0
    try:
        while not max_frames or saved < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % every_n == 0:
                path = out / f"{video.stem}_{idx:06d}.jpg"
                if not cv2.imwrite(str(path), frame):
                    raise OSError(f"could not write {path}")
                saved += 1
            idx += 1
    finally:
        cap.release()
    return saved


def main(argv=None) -> None:
    cfg = yaml.safe_load(DEFAULT_CFG.read_text())["frames"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--every-n", type=int, default=cfg["every_n"])
    ap.add_argument("--max-frames", type=int, default=cfg["max_frames"], help="0 = no limit")
    a = ap.parse_args(argv)
    print(f"saved {sample(a.video, a.out, a.every_n, a.max_frames)} frames to {a.out}")


if __name__ == "__main__":
    main()
