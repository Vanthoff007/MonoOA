"""Depth and per-object distance accuracy on DIODE outdoor (metric laser ground truth).

    .venv/bin/python code/evaluation/eval_diode.py [--limit 10]
    # fair depth check only (no masks, two depth models, separate output files):
    .venv/bin/python code/evaluation/eval_diode.py --depths dav2_vits midas --no-masks --tag fair

Metric models are scored twice: raw (as on the drone) and "<name>_aligned", re-scaled per
image with the ground truth exactly like MiDaS, so all models can be compared on equal terms.
"""
import argparse
import time

import numpy as np

from common import (DEPTH_VARIANTS, PROJECT_ROOT, SEG_VARIANTS, base_config, variant_config,
                    write_json)
from evaluation.metrics import (align_inverse_depth, align_metric_depth, depth_errors,
                                inverse_to_depth, summarise)
from obstacle.depth import build_depth
from obstacle.depth_file import compressed_or_original, load_array
from obstacle.detector import YoloxDetector
from obstacle.distance import inner_box_mask, object_distance
from obstacle.preprocess import load_image
from obstacle.segmenter import build_segmenter

DIODE_OUTDOOR = PROJECT_ROOT / "data" / "diode" / "val" / "outdoor"


def load_gt(image_path, max_depth: float) -> tuple[np.ndarray, np.ndarray]:
    stem = str(image_path)[: -len(".png")]
    depth = load_array(compressed_or_original(stem + "_depth.npy"))[..., 0]
    mask = load_array(compressed_or_original(stem + "_depth_mask.npy"))
    valid = (mask > 0) & (depth > 0) & (depth <= max_depth)
    return depth, valid


def metric_prediction(result, gt: np.ndarray, valid: np.ndarray, max_depth: float):
    """Metric depth map from a model output; MiDaS is aligned per image with the ground truth."""
    if result.kind == "metric":
        return result.depth
    s, t = align_inverse_depth(result.depth[valid], gt[valid])
    return inverse_to_depth(result.depth, s, t, max_depth)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--limit", type=int, default=0,
                   help="use N images spread evenly over all scenes (quick runs)")
    p.add_argument("--depths", nargs="+", default=list(DEPTH_VARIANTS), choices=DEPTH_VARIANTS,
                   help="depth models to score (default: all)")
    p.add_argument("--no-masks", action="store_true", help="score inner boxes only, skip SAM")
    p.add_argument("--tag", default="",
                   help="write diode_*_<tag>.json instead of overwriting the main results")
    args = p.parse_args()
    suffix = f"_{args.tag}" if args.tag else ""

    base = base_config()
    dcfg = base["distance"]
    max_depth = float(base["depth"]["depth_anything_v2"]["max_depth"])
    images = sorted(DIODE_OUTDOOR.rglob("*.png"))
    if not images:
        raise FileNotFoundError(f"no DIODE images in {DIODE_OUTDOOR}")
    if args.limit:  # spread over scenes, not the first N frames of one scan
        idx = np.linspace(0, len(images) - 1, num=min(args.limit, len(images))).round()
        images = [images[int(i)] for i in sorted(set(idx))]

    detector = YoloxDetector(base)
    segmenters = ({} if args.no_masks else
                  {s: build_segmenter(variant_config(base, segmenter=s)) for s in SEG_VARIANTS})
    depths = {d: build_depth(variant_config(base, depth=d)) for d in args.depths}

    dense = {}
    rows, det_counts = [], {}
    start = time.time()
    for i, path in enumerate(images):
        image = load_image(path)
        gt, valid = load_gt(path, max_depth)
        if valid.sum() < 100:
            continue
        preds = {}
        for d, model in depths.items():
            result = model(image)
            preds[d] = metric_prediction(result, gt, valid, max_depth)
            if result.kind == "metric":
                preds[f"{d}_aligned"] = align_metric_depth(result.depth, gt, valid, max_depth)
        for d, pred in preds.items():
            dense.setdefault(d, []).append(depth_errors(pred[valid], gt[valid]))

        dets = detector(image)
        det_counts[path.name] = [d.label for d in dets]
        regions = {"box": [inner_box_mask(gt.shape, det.box_xyxy, dcfg["box_shrink"])
                           for det in dets]}
        for s, seg in segmenters.items():
            regions[s] = [det.mask for det in seg(image, dets)]
        for k, det in enumerate(dets):
            for region_name, masks in regions.items():
                region = masks[k] & valid  # score only where the laser has a reading
                gt_dist = object_distance(gt, region, "metric", dcfg["percentile"],
                                          dcfg["min_pixels"])
                if gt_dist is None:
                    continue
                for d, pred in preds.items():
                    pred_dist = object_distance(pred, region, "metric",
                                                dcfg["percentile"], dcfg["min_pixels"])
                    rows.append({"image": path.name, "label": det.label, "score": det.score,
                                 "region": region_name, "depth": d,
                                 "gt": gt_dist, "pred": pred_dist})
        print(f"[{i + 1}/{len(images)}] {path.name}: {len(dets)} objects, "
              f"{time.time() - start:.0f}s", flush=True)

    write_json(f"diode_dense{suffix}.json", {d: summarise(v) for d, v in dense.items()})
    write_json(f"diode_detections{suffix}.json", det_counts)
    print("wrote", write_json(f"diode_objects{suffix}.json", rows))


if __name__ == "__main__":
    main()
