"""Write the settings file (and, for tests, raw frames) that the RB5 program in code/rb5 reads.

    .venv/bin/python code/realtime/prepare_rb5.py --out outputs/rb5_kit
    .venv/bin/python code/realtime/prepare_rb5.py --out outputs/rb5_kit --frames <list.txt or video>

settings.txt holds the same values the Python pipeline uses, so code/configs/default.yaml stays
the only place to change them.
"""
import argparse
import sys
from dataclasses import asdict
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from obstacle.config import DEFAULT_CONFIG, load_config  # noqa: E402
from realtime.advisor import AdvisorConfig  # noqa: E402
from realtime.height_scale import HeightConfig  # noqa: E402


def settings(cfg: dict) -> dict:
    """Flat name -> number table of everything code/rb5/pipeline.hpp needs."""
    if cfg["detector"].get("keep_classes"):
        raise ValueError("detector.keep_classes is not supported by the RB5 program")
    parts = {
        "detector": {k: cfg["detector"][k] for k in ("num_classes", "conf_threshold", "nms_threshold")},
        "distance": {k: cfg["distance"][k] for k in ("percentile", "box_shrink", "min_pixels")},
        "advisor": asdict(AdvisorConfig.from_dict(cfg["advisor"])),
        "height": asdict(HeightConfig.from_dict(cfg.get("height", {}))),
    }
    return {f"{p}.{k}": float(v) for p, d in parts.items() for k, v in d.items()}


def write_settings(cfg: dict, path: Path) -> None:
    path.write_text("".join(f"{k} {v!r}\n" for k, v in settings(cfg).items()))


def read_frames(src: Path):
    """Frames of a video, or of the images named in a .txt list."""
    if src.suffix == ".txt":
        for name in src.read_text().split():
            img = cv2.imread(name)
            if img is None:
                raise FileNotFoundError(f"cannot read image: {name}")
            yield img
        return
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {src}")
    while True:
        ok, img = cap.read()
        if not ok:
            break
        yield img
    cap.release()


def write_frames(src: Path, out: Path, limit: int) -> None:
    size, n = None, 0
    with open(out / "frames.bgr", "wb") as f:
        for img in read_frames(src):
            if size not in (None, img.shape):
                raise ValueError(f"frame {n} is {img.shape}, the first one was {size}")
            size, n = img.shape, n + 1
            f.write(img.tobytes())
            if limit and n >= limit:
                break
    if not n:
        raise ValueError(f"no frames in {src}")
    (out / "frames.size").write_text(f"{size[1]} {size[0]}\n")
    print(f"{n} frames of {size[1]}x{size[0]}, {n * size[0] * size[1] * 3 / 1e6:.0f} MB")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--frames", type=Path, help="video, or .txt list of images, to replay on the board")
    p.add_argument("--max-frames", type=int, default=0)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    write_settings(load_config(Path(a.config)), a.out / "settings.txt")
    if a.frames:
        write_frames(a.frames, a.out, a.max_frames)


if __name__ == "__main__":
    main()
