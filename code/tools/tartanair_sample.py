"""Make a fixed test set from extracted TartanAir trajectories: every n-th frame, as two folders of
links (colour, depth) plus a manifest with SHA-256 of every file, so later runs can check they
use exactly the same frames.

    python code/tools/tartanair_sample.py <extracted env/Easy dir> <out dir> [--every-n 10]

Output: <out>/img/<traj>_<frame>.png, <out>/dep/<traj>_<frame>.npy (or .npz), <out>/manifest.txt.
A compressed .npz depth file gets the hash of its original .npy, so the manifest does not change.
"""
import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from obstacle.depth_file import compressed_or_original, sha256_as_npy  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build(src: Path, out: Path, every_n: int) -> int:
    if not src.is_dir():
        raise FileNotFoundError(f"not a folder: {src}")
    (out / "img").mkdir(parents=True, exist_ok=True)
    (out / "dep").mkdir(parents=True, exist_ok=True)
    lines = []
    for traj in sorted(p for p in src.iterdir() if p.is_dir()):
        for img in sorted((traj / "image_left").glob("*_left.png")):
            idx = img.name.split("_")[0]
            if int(idx) % every_n:
                continue
            dep = compressed_or_original(traj / "depth_left" / f"{idx}_left_depth.npy")
            if not dep.is_file():
                raise FileNotFoundError(f"missing depth for {img}")
            name = f"{traj.name}_{idx}"
            for link, target in ((out / "img" / f"{name}.png", img), (out / "dep" / f"{name}{dep.suffix}", dep)):
                if link.is_symlink() or link.exists():
                    link.unlink()
                link.symlink_to(target.resolve())
            dep_hash = sha256_as_npy(dep) if dep.suffix == ".npz" else sha256(dep)
            lines.append(f"{name} {sha256(img)} {dep_hash}")
    (out / "manifest.txt").write_text("\n".join(lines) + "\n")
    return len(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--every-n", type=int, default=10)
    a = ap.parse_args(argv)
    print(f"{build(a.src, a.out, a.every_n)} frames -> {a.out}")


if __name__ == "__main__":
    main()
