"""Score the forward-view advisor against true depth (TartanAir .npy, AirSim .pfm,
or the lossless .npz made by tools/compress_depth.py).

For each frame: run the depth engine, then compare (a) depth AbsRel against the true depth,
(b) per-sector distances, and (c) the command from predicted depth vs from true depth.
"Unsafe" = true depth says the path is blocked (turn/climb/STOP) but the prediction says
FORWARD or SLOW. "Over-cautious" = the reverse. No command filter: raw per-frame commands.

From the project root (no upstream model code needed):
    .venv/bin/python code/realtime/check_advisor.py --images <frames dir> --depth <true depth dir> \
        --height 2.7 --out outputs/realtime/advisor_check.md
Frames and depth files are paired by sorted order; both folders must hold the same count.
"""
import argparse
import dataclasses
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from obstacle.config import DEFAULT_CONFIG, load_config, resolve  # noqa: E402
from obstacle.depth_file import DEPTH_EXT, load_array  # noqa: E402
from realtime.advisor import FORWARD, SLOW, AdvisorConfig, decide, no_depth  # noqa: E402
from realtime.ground import GroundConfig, obstacle_mask  # noqa: E402
from realtime.height_scale import HeightConfig, metres_from_height  # noqa: E402
from realtime.prep import dav2_input, midas_input  # noqa: E402
from realtime.depth_engine import (DEFAULT_DEPTH_MODEL, DEPTH_MODELS, DEPTH_MODEL_HELP,  # noqa: E402
                                   RELATIVE_MODELS, open_depth_engine)
from realtime.sizes import depth_scale, pick_depth_size  # noqa: E402
from realtime.telemetry import Telemetry  # noqa: E402
from realtime.trt_runtime import init_cuda  # noqa: E402

IMG_EXT = {".png", ".jpg", ".jpeg"}
GO = {FORWARD, SLOW}


def load_depth(path: Path) -> np.ndarray:
    d = np.asarray(load_array(path), dtype=np.float32)
    if d.ndim == 3:
        d = d[..., 0]
    return d


def _files(d: Path, ext: set) -> list:
    if not d.is_dir():
        raise FileNotFoundError(f"not a folder: {d}")
    return sorted(p for p in d.iterdir() if p.suffix.lower() in ext)


def summarize(rows: list) -> dict:
    """rows: (abs_rel, sector_abs_rel, cmd_pred, cmd_true) per frame."""
    n = len(rows)
    agree = sum(r[2] == r[3] for r in rows)
    unsafe = sum(r[3] not in GO and r[2] in GO for r in rows)
    cautious = sum(r[3] in GO and r[2] not in GO for r in rows)
    return {"frames": n, "abs_rel": float(np.nanmean([r[0] for r in rows])),
            "sector_abs_rel": float(np.nanmean([r[1] for r in rows])),
            "agree": agree / n, "unsafe": unsafe / n, "over_cautious": cautious / n}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--depth", type=Path, required=True)
    p.add_argument("--depth-model", default=DEFAULT_DEPTH_MODEL, choices=DEPTH_MODELS, help=DEPTH_MODEL_HELP)
    p.add_argument("--depth-size", default=None,
                   help="engine input size key (dav2: 518/392; metric3d: 560/448/616; vda, vda1: 518); "
                        "default: the first one")
    p.add_argument("--height", type=float, help="fixed flight height above the ground in metres (midas)")
    p.add_argument("--pitch-down", type=float, default=0.0, help="with --height: camera tilt in degrees")
    p.add_argument("--telemetry", help="CSV with height_m[,pitch_down_deg], one row per frame (midas)")
    p.add_argument("--precision", default="fp16", choices=["fp16", "fp16all", "fp32"])
    p.add_argument("--every-n", type=int, default=1, help="use every n-th frame")
    p.add_argument("--onnx-dir", default="models/onnx")
    p.add_argument("--engines", default="models/trt")
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--margin", type=float, help="override advisor.distance_margin (>= 1)")
    p.add_argument("--out", help="write a markdown summary here")
    a = p.parse_args(argv)
    relative = a.depth_model in RELATIVE_MODELS
    if relative and (a.height is None) == (a.telemetry is None):
        p.error(f"--depth-model {a.depth_model} needs the flight height: --height or --telemetry")
    telemetry = Telemetry(a.height, a.pitch_down, a.telemetry) if relative else None

    cfg = load_config(Path(a.config))
    adv_cfg = dict(cfg.get("advisor", {}))
    if a.margin is not None:
        adv_cfg["distance_margin"] = a.margin
    adv = AdvisorConfig.from_dict(adv_cfg)
    gcfg = GroundConfig.from_dict(cfg.get("ground", {}))
    height_cfg = HeightConfig.from_dict(cfg.get("height", {}))

    # True depth needs no safety margin: it is the reference.
    adv_true = dataclasses.replace(adv, distance_margin=1.0)

    def run_decide(depth, acfg):
        if not gcfg.enabled:
            return decide(depth, acfg), False
        keep, found = obstacle_mask(depth, gcfg)
        return decide(depth, acfg, keep_mask=keep if found else None), found

    def predict(rel, state, frame_hw):
        """(depth or None, decision, ground found) for a model that needs the flight height."""
        scaled = metres_from_height(rel, state.height_m, frame_hw, height_cfg, state.pitch_down_deg)
        if scaled is None:
            return None, no_depth(adv, "no height or no ground found"), False
        return scaled[0], decide(scaled[0], adv, keep_mask=scaled[1]), True

    max_m = float(cfg["depth"]["depth_anything_v2"]["max_depth"])
    imgs, deps = _files(a.images, IMG_EXT), _files(a.depth, DEPTH_EXT)
    if len(imgs) != len(deps) or not imgs:
        raise ValueError(f"{len(imgs)} images but {len(deps)} depth files")
    size_key, (dh, dw) = pick_depth_size(a.depth_model, a.depth_size)
    d_scale = depth_scale(a.depth_model, dw, gcfg.hfov_deg)
    init_cuda()
    eng = open_depth_engine(a.depth_model, size_key, resolve(a.onnx_dir), resolve(a.engines),
                            a.precision)
    rows, confusion, ground_found = [], {}, [0, 0]
    try:
        for i, img_p, dep_p in list(zip(range(len(imgs)), imgs, deps))[:: max(1, a.every_n)]:
            frame = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
            if frame is None:
                raise OSError(f"could not read image {img_p}")
            (midas_input if relative else dav2_input)(frame, dh, dw, out=eng.input())
            eng.launch()
            eng.sync()
            pred = eng.output("depth")[0] * d_scale
            true = cv2.resize(load_depth(dep_p), (dw, dh), interpolation=cv2.INTER_NEAREST)
            true = np.minimum(true, max_m)          # beyond the model's range = "far"
            valid = np.isfinite(true) & (true > 0) & (true < max_m)
            if relative:
                pred, dp, fp = predict(pred, telemetry[i], frame.shape[:2])
            else:
                dp, fp = run_decide(pred, adv)
            dt, ft = run_decide(true, adv_true)
            ar = np.nan if pred is None or not valid.any() else \
                float(np.mean(np.abs(pred[valid] - true[valid]) / true[valid]))
            ground_found[0] += fp
            ground_found[1] += ft
            ok = np.isfinite(dt.sectors) & (dt.sectors > 0)
            sar = float(np.mean(np.abs(dp.sectors[ok] - dt.sectors[ok]) / dt.sectors[ok])) \
                if ok.any() and pred is not None else np.nan
            rows.append((ar, sar, dp.command, dt.command))
            key = (dt.command, dp.command)
            confusion[key] = confusion.get(key, 0) + 1
    finally:
        eng.close()

    s = summarize(rows)
    lines = [f"# Advisor check: {a.images.name} ({a.depth_model}, {s['frames']} frames, depth {dh}x{dw}, "
             f"{a.precision}, safety margin x{adv.distance_margin:g})", "",
             f"- Depth AbsRel vs true depth (pixels under {max_m:.0f} m): {s['abs_rel']:.3f}",
             f"- Sector distance AbsRel: {s['sector_abs_rel']:.3f}",
             f"- Same command as with true depth: {s['agree']:.1%}",
             f"- Unsafe (true: blocked, predicted: go): {s['unsafe']:.1%}",
             f"- Over-cautious (true: go, predicted: blocked): {s['over_cautious']:.1%}",
             f"- Ground plane found: predicted depth {ground_found[0] / s['frames']:.1%}, "
             f"true depth {ground_found[1] / s['frames']:.1%} (ground removal "
             f"{'on' if gcfg.enabled else 'off'})", "",
             "| true command | predicted command | frames |", "|---|---|---|"]
    lines += [f"| {t} | {pr} | {n} |" for (t, pr), n in sorted(confusion.items())]
    text = "\n".join(lines)
    print(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
