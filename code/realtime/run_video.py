"""Run detection + depth + distance on a video with TensorRT, and benchmark it.

From the project root (no upstream model code needed; engines from build_engines.py):
    .venv/bin/python code/realtime/run_video.py --video <path to video> --height 2.7
    .venv/bin/python code/realtime/run_video.py --video <...> --depth-model vda1 --save outputs/realtime/out.mp4
    .venv/bin/python code/realtime/run_video.py --video <forward video> --height 2.7 --advise \
        --save outputs/realtime/demo.mp4 --log outputs/realtime/commands.csv
The default depth model (MiDaS Small) needs the flight height to give metres: --height for a fixed
value, or --telemetry for a CSV with one row per frame. Without a usable depth the command is STOP.
--advise turns on the forward-view demo: one drone command per frame (advice only), shown
top-left, with detections and the depth map side by side in the saved/shown video.
--mode gpu picks the more accurate pair for a machine with a good GPU (RF-DETR Large + Video Depth
Anything Small, no flight height needed); the default --mode edge is the pair for small boards.
The two engines run on separate CUDA streams at the same time. By default the CPU
post-processing of frame t-1 also overlaps the GPU work of frame t (--no-pipeline turns
this off). The video path is only ever a command-line argument.
"""
import argparse
import resource
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from obstacle.coco_classes import COCO_CLASSES  # noqa: E402
from obstacle.config import DEFAULT_CONFIG, load_config, resolve  # noqa: E402
from realtime.advisor import AdvisorConfig, CommandFilter, decide, no_depth  # noqa: E402
from realtime.detector_engine import DetectorEngine, open_detector  # noqa: E402
from realtime.ground import GroundConfig, obstacle_mask  # noqa: E402
from realtime.height_scale import HeightConfig, metres_from_height  # noqa: E402
from realtime.modes import DEFAULT_MODE, MODE_HELP, MODES, apply_mode  # noqa: E402
from realtime.post import Box, box_distance  # noqa: E402
from realtime.render import compose  # noqa: E402
from realtime.prep import dav2_input, midas_input  # noqa: E402
from realtime.depth_engine import (DEPTH_MODELS, DEPTH_MODEL_HELP, RELATIVE_MODELS,  # noqa: E402
                                   open_depth_engine)
from realtime.sizes import DETECTORS, depth_scale, pick_depth_size  # noqa: E402
from realtime.stats import format_table, summarize_ms  # noqa: E402
from realtime.telemetry import Telemetry  # noqa: E402
from realtime.trt_runtime import gpu_memory_used_mb, init_cuda  # noqa: E402
from realtime.video_source import VideoSource  # noqa: E402

WARMUP = 10


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--video", required=True, help="path to a video file")
    p.add_argument("--mode", default=DEFAULT_MODE, choices=list(MODES), help=MODE_HELP)
    p.add_argument("--depth-model", choices=DEPTH_MODELS, help=DEPTH_MODEL_HELP)
    p.add_argument("--detector", choices=DETECTORS,
                   help="yolox_tiny (default), yolox = YOLOX-Nano (smaller, less accurate) or "
                        "rfdetr_large = RF-DETR Large (more accurate, needs a good GPU)")
    p.add_argument("--height", type=float, help="fixed flight height above the ground in metres (midas)")
    p.add_argument("--pitch-down", type=float, default=0.0,
                   help="with --height: degrees the camera looks below the horizon (default 0)")
    p.add_argument("--telemetry", help="CSV with height_m[,pitch_down_deg], one row per frame (midas)")
    p.add_argument("--depth-size", default=None,
                   help="dav2: 518 -> 392x518, 392 -> 294x392; metric3d: 560 -> 420x560, "
                        "448 -> 336x448, 616 -> 616x812; vda/vda1: 518 -> 392x518 (default: first)")
    p.add_argument("--precision", default="fp16", choices=["fp16", "fp16all", "fp32"])
    p.add_argument("--depth-precision", choices=["fp16", "fp16all", "fp32"],
                   help="depth engine precision if different from --precision (vda streaming "
                        "builds in fp32 only for now, ISSUE #35)")
    p.add_argument("--frames", type=int, default=0, help="stop after this many frames (0 = all)")
    p.add_argument("--no-pipeline", action="store_true", help="do not overlap CPU and GPU work")
    p.add_argument("--save", help="write an annotated video here")
    p.add_argument("--show", action="store_true", help="show the annotated video in a window")
    p.add_argument("--advise", action="store_true",
                   help="forward-view demo: per-frame command + side-by-side depth view")
    p.add_argument("--log", help="with --advise: write per-frame commands to this CSV file")
    p.add_argument("--onnx-dir", default="models/onnx")
    p.add_argument("--engines", default="models/trt")
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    a = p.parse_args(argv)
    a.detector, a.depth_model = apply_mode(a.mode, a.detector, a.depth_model)
    if a.depth_model in RELATIVE_MODELS and (a.height is None) == (a.telemetry is None):
        p.error(f"--depth-model {a.depth_model} needs the flight height: --height or --telemetry")
    return a


def people_in_path(boxes: list[Box], frame_w: int, cols: int) -> list[float]:
    """Distances of people whose box centre lies in the centre column of the advisor grid."""
    x1, x2 = frame_w * (cols // 2) / cols, frame_w * (cols // 2 + 1) / cols
    return [b.distance for b in boxes
            if COCO_CLASSES[b.class_id] == "person" and b.distance is not None
            and x1 <= (b.xyxy[0] + b.xyxy[2]) / 2 < x2]


class Advise:
    """Per-frame command from depth + people, filtered against flicker, logged to CSV."""

    def __init__(self, cfg: dict, frame_w: int, log_path):
        self.cfg = AdvisorConfig.from_dict(cfg.get("advisor", {}))
        self.max_m = float(cfg.get("advisor", {}).get(
            "display_max_m", cfg["depth"]["depth_anything_v2"]["max_depth"]))
        self.ground = GroundConfig.from_dict(cfg.get("ground", {}))
        self.filter = CommandFilter(self.cfg.hold_frames)
        self.frame_w = frame_w
        self.log = None
        self.n = 0
        if log_path:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            self.log = open(log_path, "w")
            self.log.write("frame,command,proposed,ahead_m,reason\n")

    def __call__(self, depth, boxes, times, keep=None):
        """keep: ground mask if already known; depth None: no usable depth, so STOP."""
        t0 = time.perf_counter()
        if depth is not None and keep is None and self.ground.enabled:
            keep, found = obstacle_mask(depth, self.ground)
            keep = keep if found else None          # no ground found: ignore bottom rows
        if depth is None:
            d = no_depth(self.cfg, "no height or no ground found")
        else:
            d = decide(depth, self.cfg, people_in_path(boxes, self.frame_w, self.cfg.cols), keep)
        cmd = self.filter(d.command)
        times["advise"].append((time.perf_counter() - t0) * 1e3)
        if self.log is not None:
            self.log.write(f"{self.n},{cmd},{d.command},{d.ahead_m:.2f},\"{d.reason}\"\n")
        self.n += 1
        return d, cmd, keep

    def close(self):
        if self.log is not None:
            self.log.close()


def draw(frame: np.ndarray, boxes: list[Box], fps: float, show_fps: bool = True) -> np.ndarray:
    out = frame.copy()
    for b in boxes:
        x1, y1, x2, y2 = map(int, b.xyxy)
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        dist = "n/a" if b.distance is None else f"{b.distance:.1f} m"
        cv2.putText(out, f"{COCO_CLASSES[b.class_id]} {dist}", (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    if show_fps:
        cv2.putText(out, f"{fps:.1f} FPS", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return out


class Postprocess:
    """Decode boxes and read one distance per box from the depth map."""

    def __init__(self, cfg: dict, frame_hw: tuple[int, int], detector: DetectorEngine):
        d, dist = cfg["detector"], cfg["distance"]
        keep = set(d.get("keep_classes") or [])
        self.keep_ids = {COCO_CLASSES.index(n) for n in keep} or None
        self.conf, self.nms = float(d["conf_threshold"]), float(d["nms_threshold"])
        self.shrink, self.pct = float(dist["box_shrink"]), float(dist["percentile"])
        self.min_px = int(dist["min_pixels"])
        self.detector = detector
        self.hw = frame_hw

    def __call__(self, raw, ratio, depth, times):
        t0 = time.perf_counter()
        boxes = self.detector.decode(raw, ratio, self.hw, self.conf, self.nms, self.keep_ids)
        t1 = time.perf_counter()
        boxes = [Box(b.xyxy, b.score, b.class_id,
                     None if depth is None else
                     box_distance(depth, b.xyxy, self.hw, self.shrink, self.pct, self.min_px))
                 for b in boxes]
        times["decode_nms"].append((t1 - t0) * 1e3)
        times["distance"].append((time.perf_counter() - t1) * 1e3)
        return boxes


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = load_config(Path(args.config))
    onnx_dir, eng_dir = resolve(args.onnx_dir), resolve(args.engines)
    init_cuda()
    gpu0 = gpu_memory_used_mb()
    det = open_detector(args.detector, onnx_dir, eng_dir, args.precision)
    size_key, (dh, dw) = pick_depth_size(args.depth_model, args.depth_size)
    dep = open_depth_engine(args.depth_model, size_key, onnx_dir, eng_dir,
                            args.depth_precision or args.precision)
    d_scale = depth_scale(args.depth_model, dw, float(cfg.get("ground", {}).get("hfov_deg", 90.0)))
    relative = args.depth_model in RELATIVE_MODELS
    telemetry = Telemetry(args.height, args.pitch_down, args.telemetry) if relative else None
    height_cfg = HeightConfig.from_dict(cfg.get("height", {}))
    depth_input = midas_input if relative else dav2_input
    gpu_engines = gpu_memory_used_mb() - gpu0

    src = VideoSource(args.video, args.frames)
    fw, fh = src.size
    post = Postprocess(cfg, (fh, fw), det)
    advise = Advise(cfg, fw, args.log) if args.advise else None
    writer = None
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        out_w = 2 * fw if advise else fw
        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), src.fps, (out_w, fh))
        if not writer.isOpened():
            raise OSError(f"could not open video writer for {args.save}")
    keys = ["decode", "prep_detect", "prep_depth", "gpu_detect", "gpu_depth", "gpu_wait",
            "metres", "decode_nms", "distance", "advise", "frame"]
    times = {k: [] for k in keys}
    pending = None           # (frame, raw, ratio, depth) waiting for post-processing
    no_depth_frames = 0
    n, fps_shown, t_start, t_prev = 0, 0.0, None, time.perf_counter()
    peak_gpu = gpu_memory_used_mb()

    blank = np.full((dh, dw), np.nan, np.float32)    # shown when there is no depth

    def finish(item):
        nonlocal no_depth_frames
        frame, raw, ratio, depth, state = item
        keep = None
        if relative:
            t0 = time.perf_counter()
            scaled = metres_from_height(depth, state.height_m, (fh, fw), height_cfg, state.pitch_down_deg)
            depth, keep = scaled if scaled else (None, None)
            no_depth_frames += depth is None
            times["metres"].append((time.perf_counter() - t0) * 1e3)
        boxes = post(raw, ratio, depth, times)
        decision = advise(depth, boxes, times, keep) if advise else None
        if writer is not None or args.show:
            if decision is not None:
                d, cmd, keep = decision
                shown = compose(draw(frame, boxes, fps_shown, show_fps=False), blank if depth is None else depth, d, cmd,
                                advise.max_m, fps_shown, keep)
            else:
                shown = draw(frame, boxes, fps_shown)
            if writer is not None:
                writer.write(shown)
            if args.show:
                cv2.imshow("MonoOA", shown)
                cv2.waitKey(1)
        return boxes

    try:
        for frame, decode_ms in src:
            if n == WARMUP:
                t_start = time.perf_counter()
            times["decode"].append(decode_ms)
            t0 = time.perf_counter()
            ratio = det.prepare(frame)
            t1 = time.perf_counter()
            depth_input(frame, dh, dw, out=dep.input())
            t2 = time.perf_counter()
            det.launch()
            dep.launch()
            if pending is not None and not args.no_pipeline:
                finish(pending)
                pending = None
            t3 = time.perf_counter()
            times["gpu_detect"].append(det.sync())
            times["gpu_depth"].append(dep.sync())
            t4 = time.perf_counter()
            pending = (frame, det.raw(), ratio, dep.output("depth")[0] * d_scale,
                       telemetry[n] if relative else None)
            if args.no_pipeline:
                finish(pending)
                pending = None
            times["prep_detect"].append((t1 - t0) * 1e3)
            times["prep_depth"].append((t2 - t1) * 1e3)
            times["gpu_wait"].append((t4 - t3) * 1e3)
            now = time.perf_counter()
            times["frame"].append((now - t_prev) * 1e3)
            fps_shown = 0.9 * fps_shown + 0.1 * (1e3 / max(times["frame"][-1], 1e-3))
            t_prev = now
            n += 1
            if n % 50 == 0:
                peak_gpu = max(peak_gpu, gpu_memory_used_mb())
        if pending is not None:
            finish(pending)
        t_end = time.perf_counter()
    finally:
        src.close()
        if writer is not None:
            writer.release()
        if advise is not None:
            advise.close()
        det.close()
        dep.close()

    timed = n - WARMUP
    if timed <= 0:
        raise RuntimeError(f"only {n} frames read; need more than {WARMUP} for a benchmark")
    fps = timed / (t_end - t_start)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"frames {n} ({fw}x{fh}), {args.detector} + {args.depth_model}, depth input {dh}x{dw}, {args.depth_precision or args.precision}, "
          f"pipeline {'off' if args.no_pipeline else 'on'}")
    if relative:
        print(f"frames without usable depth: {no_depth_frames}")
    print(f"end-to-end: {fps:.1f} FPS over {timed} frames (first {WARMUP} skipped as warm-up)")
    print(f"GPU memory: engines + buffers {gpu_engines:.0f} MB; whole GPU in use (all processes) "
          f"peak {peak_gpu:.0f} MB")
    if hasattr(dep, "memory_mb"):
        print(f"GPU memory for the temporal memory slots: {dep.memory_mb:.0f} MB (in the peak above)")
    print(f"CPU RAM: peak resident {rss:.0f} MB")
    print(format_table(summarize_ms(times, skip=WARMUP)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
