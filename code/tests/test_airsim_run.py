"""airsim_run.link_frames: pairs colour and depth frames by timestamp."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from airsim_run import link_frames  # noqa: E402


def _make(run: Path, stamps_c, stamps_d):
    img = run / "images"
    img.mkdir(parents=True)
    for t in stamps_c:
        (img / f"img_front_center_0_{t}.png").write_bytes(b"x")
    for t in stamps_d:
        (img / f"img_front_center_1_{t}.pfm").write_bytes(b"x")


def test_links_in_time_order(tmp_path):
    _make(tmp_path, [200, 1000, 30], [30, 1000, 200])
    assert link_frames(tmp_path) == 3
    names = [p.resolve().name for p in sorted((tmp_path / "colour").iterdir())]
    assert names == ["img_front_center_0_30.png", "img_front_center_0_200.png",
                     "img_front_center_0_1000.png"]
    assert len(list((tmp_path / "depth").iterdir())) == 3


def test_rejects_mismatch(tmp_path):
    _make(tmp_path, [1, 2], [1, 3])
    with pytest.raises(ValueError):
        link_frames(tmp_path)
