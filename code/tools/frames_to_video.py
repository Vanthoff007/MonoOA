"""Join a folder of numbered frames (TartanAir, AirSim recordings) into one video.

    python code/tools/frames_to_video.py <frames dir> <out.mp4> [--fps 25] [--glob '*.png']
Frames are taken in sorted file-name order and must all have the same size.
"""
import argparse
from pathlib import Path

import cv2


def frames_to_video(frames_dir: Path, out: Path, fps: float, pattern: str) -> int:
    paths = sorted(frames_dir.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"no frames matching {pattern} in {frames_dir}")
    first = cv2.imread(str(paths[0]), cv2.IMREAD_COLOR)
    if first is None:
        raise OSError(f"could not read {paths[0]}")
    h, w = first.shape[:2]
    out.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not vw.isOpened():
        raise OSError(f"could not open video writer for {out}")
    try:
        for p in paths:
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None or img.shape[:2] != (h, w):
                raise ValueError(f"unreadable frame or size change at {p}")
            vw.write(img)
    finally:
        vw.release()
    return len(paths)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("frames", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--fps", type=float, default=25.0)
    ap.add_argument("--glob", default="*.png")
    a = ap.parse_args(argv)
    print(f"wrote {frames_to_video(a.frames, a.out, a.fps, a.glob)} frames to {a.out}")


if __name__ == "__main__":
    main()
