"""The RB5 C++ steps must give the same answers as the Python pipeline (needs g++, no Qualcomm SDK)."""
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from obstacle.config import DEFAULT_CONFIG, load_config
from realtime.advisor import AdvisorConfig, decide, no_depth
from realtime.height_scale import HeightConfig, metres_from_height, row_slopes
from realtime.post import box_distance, yolox_decode, yolox_grids
from realtime.prep import midas_input, yolox_input
from realtime.prepare_rb5 import write_settings

SRC = Path(__file__).resolve().parents[1] / "rb5"
H, W = 480, 640
pytestmark = pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not installed")


@pytest.fixture(scope="module")
def tool(tmp_path_factory):
    d = tmp_path_factory.mktemp("rb5")
    subprocess.run(["g++", "-std=c++14", "-O2", "-Wall", "-Wextra", "-Werror", "-D_GLIBCXX_ASSERTIONS",
                    "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                    str(SRC / "replay.cpp"), "-o", str(d / "replay")], check=True)
    cfg = load_config(Path(DEFAULT_CONFIG))
    write_settings(cfg, d / "settings.txt")
    return d, cfg


def run(d, mode, *args):
    r = subprocess.run([str(d / "replay"), mode, str(d / "settings.txt"), str(W), str(H), *map(str, args)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout


def python_post(cfg, rel, heads, height, pitch):
    grids, strides = yolox_grids(416)
    raw = np.concatenate([np.concatenate([a.reshape(-1, a.shape[-1]) for a in h], 1) for h in heads])
    det, dist, adv = cfg["detector"], cfg["distance"], AdvisorConfig.from_dict(cfg["advisor"])
    boxes = yolox_decode(raw, grids, strides, 416 / W, (H, W), det["conf_threshold"], det["nms_threshold"])
    scaled = metres_from_height(rel, height, (H, W), HeightConfig.from_dict(cfg["height"]), pitch)
    out, people = [], []
    for b in boxes:
        m = scaled and box_distance(scaled[0], b.xyxy, (H, W), dist["box_shrink"], dist["percentile"],
                                    dist["min_pixels"])
        out.append((b, m))
        centre = (b.xyxy[0] + b.xyxy[2]) / 2
        if b.class_id == 0 and m and W / 3 <= centre < 2 * W / 3:
            people.append(m)
    return (decide(scaled[0], adv, people, scaled[1]) if scaled else no_depth(adv, "")), out


def fake_case(seed):
    """Ground plus random blocks as MiDaS output, and a few overlapping boxes as detector output."""
    g = np.random.default_rng(seed)
    height, pitch = g.uniform(1.2, 6), g.uniform(-3, 15)
    inv = np.maximum(row_slopes(np.arange(256), 256, (H, W), 90.0, pitch) / height, 1 / 80)
    inv = np.repeat(inv[:, None], 256, 1)
    for _ in range(g.integers(0, 4)):
        c, r = g.integers(0, 220), g.integers(0, 150)
        inv[r:r + 80, c:c + g.integers(5, 60)] = 1 / g.uniform(4, 60)
    rel = ((inv + 0.2) * 900 + g.normal(0, 1.0, inv.shape)).astype(np.float32)
    if seed % 5 == 4:
        rel = rel[::-1].copy()                       # no ground can be found
    heads = []
    for s in (8, 16, 32):
        n = 416 // s
        reg = g.normal(0, .5, (n, n, 4)).astype(np.float32)
        reg[..., 2:] += 1.5
        obj = (g.random((n, n, 1)) ** 12).astype(np.float32)
        cls = (g.random((n, n, 80)) * .3).astype(np.float32)
        cls[..., 0] = g.random((n, n))
        heads.append((reg, obj, cls))
    return rel, heads, float(height), float(pitch)


@pytest.mark.parametrize("seed", range(15))
def test_post_matches_python(tool, seed):
    d, cfg = tool
    rel, heads, height, pitch = fake_case(seed)
    files = [d / "midas.raw"]
    rel.tofile(files[0])
    for k, h in enumerate(heads):
        for name, a in zip(("reg", "obj", "cls"), h):
            files.append(d / f"{name}{k}.raw")
            a.tofile(files[-1])
    lines = [x.split() for x in run(d, "post", repr(height), repr(pitch), *files).splitlines()]
    want, boxes = python_post(cfg, rel, heads, height, pitch)
    assert lines[0][0] == want.command
    assert float(lines[0][1]) == pytest.approx(want.ahead_m, rel=1e-3, nan_ok=True)
    assert len(lines) - 1 == len(boxes) > 0
    for got, (b, m) in zip(lines[1:], boxes):
        assert int(got[0]) == b.class_id
        assert [float(x) for x in got[2:6]] == pytest.approx(b.xyxy, abs=0.02)
        assert float(got[6]) == pytest.approx(math.nan if m is None else m, rel=1e-3, nan_ok=True)


def test_prep_matches_python(tool):
    d, _ = tool
    g = np.random.default_rng(0)
    img = np.clip(np.add.outer(np.arange(H) * .3, np.arange(W) * .2)[..., None]
                  + g.normal(0, 25, (H, W, 3)), 0, 255).astype(np.uint8)
    img.tofile(d / "f.bgr")
    run(d, "prep", d / "f.bgr", d / "y.raw", d / "m.raw")
    y = np.fromfile(d / "y.raw", np.float32).reshape(416, 416, 3).transpose(2, 0, 1)
    m = np.fromfile(d / "m.raw", np.float32).reshape(256, 256, 3).transpose(2, 0, 1)
    assert np.abs(y - yolox_input(img, 416)[0][0]).max() <= 1.01                 # rounding, of 255
    assert np.abs(m - midas_input(img, 256, 256)[0]).max() <= 1.01 / 255


def test_settings_missing_name_is_an_error(tool):
    d, _ = tool
    (d / "bad.txt").write_text("advisor.rows 3\n")
    r = subprocess.run([str(d / "replay"), "prep", str(d / "bad.txt"), "1", "1", "a", "b", "c"],
                       capture_output=True, text=True)
    assert r.returncode == 1 and "setting missing" in r.stderr
