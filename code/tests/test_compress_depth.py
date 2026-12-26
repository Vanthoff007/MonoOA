"""Compressed depth files: same values as the originals, originals kept unless the copy is exact."""
import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import compress_depth  # noqa: E402
from airsim_run import link_frames  # noqa: E402
from obstacle.depth_file import load_array, sha256_as_npy  # noqa: E402


def _depth(dtype=np.float32):
    return (np.arange(12).reshape(3, 4) * 1.37 + 0.1).astype(dtype)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_npy_round_trip_keeps_values_type_and_hash(tmp_path, dtype):
    src = tmp_path / "a_depth.npy"
    np.save(src, _depth(dtype))
    before = hashlib.sha256(src.read_bytes()).hexdigest()
    compress_depth.compress_tree(tmp_path, jobs=1)
    out = tmp_path / "a_depth.npz"
    assert not src.exists()
    assert load_array(out).dtype == dtype
    assert load_array(out).tobytes() == _depth(dtype).tobytes()
    assert sha256_as_npy(out) == before


def test_pfm_round_trip(tmp_path):
    src = tmp_path / "b.pfm"
    cv2.imwrite(str(src), _depth())
    before = load_array(src)
    compress_depth.compress_tree(tmp_path, jobs=1)
    assert not src.exists()
    assert load_array(tmp_path / "b.npz").tobytes() == before.tobytes()


def test_original_stays_when_the_copy_differs(tmp_path, monkeypatch):
    src = tmp_path / "a.npy"
    np.save(src, _depth())
    monkeypatch.setattr(compress_depth, "write_npz",
                        lambda path, arr: np.savez_compressed(path, depth=arr + 1))
    with pytest.raises(ValueError):
        compress_depth.compress_file(src)
    assert src.exists()
    assert list(tmp_path.iterdir()) == [src]


def test_existing_npz_is_not_overwritten(tmp_path):
    np.save(tmp_path / "a.npy", _depth())
    np.savez_compressed(tmp_path / "a.npz", depth=_depth() + 1)
    with pytest.raises(FileExistsError):
        compress_depth.compress_file(tmp_path / "a.npy")
    assert (tmp_path / "a.npy").exists()


def test_stopped_run_can_continue(tmp_path):
    np.save(tmp_path / "a.npy", _depth())
    np.savez_compressed(tmp_path / "a.npz", depth=_depth())
    compress_depth.compress_file(tmp_path / "a.npy")
    assert [p.name for p in tmp_path.iterdir()] == ["a.npz"]


def test_links_follow_the_compressed_file(tmp_path):
    img = tmp_path / "run" / "images"
    img.mkdir(parents=True)
    (img / "img_front_center_0_5.png").write_bytes(b"x")
    cv2.imwrite(str(img / "img_front_center_1_5.pfm"), _depth())
    link_frames(tmp_path / "run")
    compress_depth.compress_tree(tmp_path, jobs=1)
    links = list((tmp_path / "run" / "depth").iterdir())
    assert [p.name for p in links] == ["000000.npz"]
    assert np.allclose(load_array(links[0]), _depth())
    assert link_frames(tmp_path / "run") == 1               # relinking a compressed run works
    assert [p.name for p in (tmp_path / "run" / "depth").iterdir()] == ["000000.npz"]


def test_tartanair_manifest_is_the_same_after_compression(tmp_path):
    from tartanair_sample import build
    traj = tmp_path / "src" / "P000"
    (traj / "image_left").mkdir(parents=True)
    (traj / "depth_left").mkdir()
    cv2.imwrite(str(traj / "image_left" / "000000_left.png"), np.zeros((4, 4, 3), np.uint8))
    np.save(traj / "depth_left" / "000000_left_depth.npy", _depth())
    out = tmp_path / "out"
    build(tmp_path / "src", out, 10)
    before = (out / "manifest.txt").read_text()
    compress_depth.compress_tree(tmp_path, jobs=1)
    build(tmp_path / "src", out, 10)
    assert (out / "manifest.txt").read_text() == before
    assert [p.name for p in (out / "dep").iterdir()] == ["P000_000000.npz"]


def test_unreadable_depth_raises(tmp_path):
    (tmp_path / "x.pfm").write_bytes(b"nope")
    with pytest.raises(OSError):
        load_array(tmp_path / "x.pfm")
