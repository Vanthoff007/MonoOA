"""Replace true-depth files (.npy, .pfm) under a folder with lossless .npz copies.

    python code/tools/compress_depth.py <folder> [<folder> ...] [--jobs 8]

Each copy is read back from disk and compared bit for bit with its original; the original is
deleted only when they match. Links to converted files are updated. A stopped run can be started
again. The scoring tools read .npy, .pfm and .npz.
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from obstacle.depth_file import NPZ_KEY, load_array  # noqa: E402

SOURCE_EXT = {".npy", ".pfm"}


def write_npz(path: Path, arr: np.ndarray) -> None:
    with open(path, "wb") as f:
        np.savez_compressed(f, **{NPZ_KEY: arr})
        f.flush()
        os.fsync(f.fileno())


def read_pfm_raw(path: Path) -> np.ndarray:
    """Parse a one-channel PFM without OpenCV, as a second check on what was stored."""
    with open(path, "rb") as f:
        if f.readline().strip() != b"Pf":
            raise ValueError(f"not a one-channel PFM: {path}")
        w, h = map(int, f.readline().split())
        scale = float(f.readline())
        data = np.frombuffer(f.read(), "<f4" if scale < 0 else ">f4")
    if abs(scale) != 1.0 or data.size != w * h:
        raise ValueError(f"unexpected PFM scale or size: {path}")
    return np.flipud(data.reshape(h, w)).astype(np.float32)


def _same(a: np.ndarray, b: np.ndarray) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def compress_file(src: Path) -> tuple[int, int]:
    """Returns (bytes before, bytes after). Raises, keeping the original, if anything differs."""
    dst = src.with_suffix(".npz")
    arr = load_array(src)
    if dst.exists():
        if not _same(load_array(dst), arr):
            raise FileExistsError(f"{dst} already exists and differs; {src.name} left as it is")
        before, after = src.stat().st_size, dst.stat().st_size
        src.unlink()                     # a stopped run had already written the checked copy
        return before, after
    tmp = dst.with_name(dst.stem + ".part.npz")
    try:
        write_npz(tmp, arr)
        if not _same(load_array(tmp), arr):
            raise ValueError(f"compressed copy differs from {src}")
        if src.suffix.lower() == ".pfm" and not _same(read_pfm_raw(src), arr):
            raise ValueError(f"PFM reader disagrees with the raw file: {src}")
        before, after = src.stat().st_size, tmp.stat().st_size
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)
    src.unlink()
    return before, after


def update_links(root: Path) -> int:
    """Point links whose target was converted at the .npz file (and rename them to match)."""
    n = 0
    for link in [p for p in root.rglob("*") if p.is_symlink()]:
        target = Path(os.readlink(link))
        full = target if target.is_absolute() else link.parent / target
        if full.suffix.lower() not in SOURCE_EXT or full.exists():
            continue
        if full.with_suffix(".npz").is_file():
            link.with_suffix(".npz").symlink_to(target.with_suffix(".npz"))
            link.unlink()
            n += 1
    return n


def compress_tree(root: Path, jobs: int = 8) -> tuple[int, int, int]:
    if not root.is_dir():
        raise FileNotFoundError(f"not a folder: {root}")
    files = sorted(p for p in root.rglob("*")
                   if p.suffix.lower() in SOURCE_EXT and p.is_file() and not p.is_symlink())
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as pool:
            sizes = list(pool.map(compress_file, files, chunksize=8))
    else:
        sizes = [compress_file(f) for f in files]
    update_links(root)
    return len(files), sum(s[0] for s in sizes), sum(s[1] for s in sizes)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("folders", type=Path, nargs="+")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args(argv)
    for folder in a.folders:
        n, before, after = compress_tree(folder, a.jobs)
        print(f"{folder}: {n} files, {before / 1e9:.2f} GB -> {after / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
