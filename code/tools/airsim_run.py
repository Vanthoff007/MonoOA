"""Prepare an AirSim run folder for the pipeline: link colour and depth frames into two folders
(same count, same order) and join the colour frames into a video.

    python code/tools/airsim_run.py <run folder> [--fps 13]

Expects <run>/images/img_<camera>_0_<time>.png (colour) and img_<camera>_1_<time>.pfm (depth, or
.npz after compress_depth.py),
as written by AirSim recording or the standalone guide. Writes <run>/colour/, <run>/depth/ (links)
and <run>/run.mp4. The original files are not changed.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frames_to_video import frames_to_video  # noqa: E402


def _stamp(p: Path) -> int:
    return int(p.stem.rsplit("_", 1)[1])


def link_frames(run: Path, camera: str = "front_center") -> int:
    images = run / "images"
    if not images.is_dir():
        raise FileNotFoundError(f"no images/ folder in {run}")
    colour = sorted(images.glob(f"img_{camera}_0_*.png"), key=_stamp)
    depth = sorted((p for p in images.glob(f"img_{camera}_1_*") if p.suffix in (".pfm", ".npz")),
                   key=_stamp)
    if not colour or len(colour) != len(depth):
        raise ValueError(f"{len(colour)} colour and {len(depth)} depth frames in {images}")
    bad = [c.name for c, d in zip(colour, depth) if _stamp(c) != _stamp(d)]
    if bad:
        raise ValueError(f"colour and depth timestamps differ, first: {bad[0]}")
    for sub, files in (("colour", colour), ("depth", depth)):
        out = run / sub
        out.mkdir(exist_ok=True)
        for old in out.iterdir():
            if old.is_symlink():
                old.unlink()
        for i, f in enumerate(files):
            (out / f"{i:06d}{f.suffix}").symlink_to(f.resolve())
    return len(colour)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--fps", type=float, default=13.0, help="video frame rate (display only)")
    ap.add_argument("--camera", default="front_center")
    a = ap.parse_args(argv)
    n = link_frames(a.run, a.camera)
    frames_to_video(a.run / "colour", a.run / "run.mp4", a.fps, "*.png")
    print(f"{a.run.name}: {n} frames")


if __name__ == "__main__":
    main()
