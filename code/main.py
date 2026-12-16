"""Run the pipeline on one image.

Example (from the project root):
    .venv/bin/python code/main.py --image path/to/image.png --out outputs/
"""
import argparse
import sys
from pathlib import Path

import cv2

from obstacle.config import DEFAULT_CONFIG, load_config
from obstacle.pipeline import Pipeline
from obstacle.preprocess import load_image
from obstacle.visualize import colorize_depth, draw, format_distance


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--image", required=True, help="input image")
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--depth", choices=["depth_anything_v2", "midas"], help="override depth.kind")
    p.add_argument("--segmenter", choices=["mobile_sam", "sam2"], help="override segmenter.kind")
    p.add_argument("--encoder", choices=["vits", "vitb"], help="Depth Anything V2 size")
    p.add_argument("--no-segment", action="store_true", help="skip segmentation, use boxes")
    p.add_argument("--out", help="folder for annotated image and depth map")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = load_config(Path(args.config))
    if args.depth:
        cfg["depth"]["kind"] = args.depth
    if args.segmenter:
        cfg["segmenter"]["kind"] = args.segmenter
    if args.encoder:
        cfg["depth"]["depth_anything_v2"]["encoder"] = args.encoder
    if args.no_segment:
        cfg["segmenter"]["enabled"] = False

    image = load_image(args.image)
    result = Pipeline(cfg)(image)

    kind = result.depth.kind
    print(f"{len(result.detections)} objects (depth: {kind})")
    for det in result.detections:
        box = ", ".join(f"{v:.0f}" for v in det.box_xyxy)
        print(f"  {det.label:<14} score {det.score:.2f}  box [{box}]  "
              f"distance {format_distance(det, kind)}")
    print("timings ms: " + ", ".join(f"{k} {v:.0f}" for k, v in result.timings_ms.items()))

    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        stem = Path(args.image).stem
        cv2.imwrite(str(out / f"{stem}_objects.png"), draw(image, result.detections, kind))
        cv2.imwrite(str(out / f"{stem}_depth.png"), colorize_depth(result.depth))
        print(f"wrote results to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
