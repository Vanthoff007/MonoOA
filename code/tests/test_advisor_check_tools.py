import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from frames_to_video import frames_to_video  # noqa: E402
from realtime.check_advisor import load_depth, summarize  # noqa: E402


def test_load_depth_npy_and_pfm(tmp_path):
    d = np.arange(12, dtype=np.float32).reshape(3, 4) + 1
    np.save(tmp_path / "a.npy", d)
    cv2.imwrite(str(tmp_path / "b.pfm"), d)
    assert np.allclose(load_depth(tmp_path / "a.npy"), d)
    assert np.allclose(load_depth(tmp_path / "b.pfm"), d)


def test_summarize_counts_unsafe_and_cautious():
    rows = [(0.1, 0.2, "FORWARD", "FORWARD"), (0.1, 0.2, "FORWARD", "STOP"),
            (0.1, 0.2, "LEFT", "SLOW"), (0.1, 0.2, "UP", "UP")]
    s = summarize(rows)
    assert (s["agree"], s["unsafe"], s["over_cautious"]) == (0.5, 0.25, 0.25)


def test_frames_to_video(tmp_path):
    for i in range(5):
        cv2.imwrite(str(tmp_path / f"{i:06d}_left.png"), np.full((48, 64, 3), i * 40, np.uint8))
    out = tmp_path / "v.mp4"
    assert frames_to_video(tmp_path, out, 25, "*_left.png") == 5
    cap = cv2.VideoCapture(str(out))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 5


def test_tartanair_sample_builds_links_and_manifest(tmp_path):
    from tartanair_sample import build
    traj = tmp_path / "src" / "P000"
    (traj / "image_left").mkdir(parents=True)
    (traj / "depth_left").mkdir()
    for i in range(12):
        cv2.imwrite(str(traj / "image_left" / f"{i:06d}_left.png"), np.zeros((4, 4, 3), np.uint8))
        np.save(traj / "depth_left" / f"{i:06d}_left_depth.npy", np.ones((4, 4), np.float32))
    out = tmp_path / "out"
    assert build(tmp_path / "src", out, 10) == 2               # frames 0 and 10
    assert sorted(p.name for p in (out / "img").iterdir()) == ["P000_000000.png", "P000_000010.png"]
    lines = (out / "manifest.txt").read_text().split("\n")
    assert lines[0].startswith("P000_000000 ") and len(lines[0].split()) == 3
    assert build(tmp_path / "src", out, 10) == 2               # rebuild over existing links


def test_bench_fps_pattern():
    from realtime.bench import FPS_RE
    assert FPS_RE.search("end-to-end: 58.3 FPS over 714 frames").group(1) == "58.3"
