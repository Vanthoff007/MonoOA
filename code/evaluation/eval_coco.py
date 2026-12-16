"""Detection and mask AP on COCO val2017 (pycocotools).

Two runs:
  * detection: YOLOX-Nano on all 5,000 images at the standard evaluation thresholds
    (conf 0.01, NMS 0.65), comparable with the published YOLOX-Nano number.
  * segmentation: on the street subset (people plus car/bus/bicycle/motorcycle/traffic light),
    at the pipeline's own thresholds (from default.yaml). The same boxes are turned into
    masks three ways: filled box, MobileSAM, SAM 2.1 Tiny.

    .venv/bin/python code/evaluation/eval_coco.py [--limit 50] [--skip-detection]
"""
import argparse
import copy
import time

import numpy as np
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from common import PROJECT_ROOT, SEG_VARIANTS, base_config, variant_config, write_json
from obstacle.detector import YoloxDetector
from obstacle.preprocess import load_image
from obstacle.segmenter import build_segmenter

COCO_DIR = PROJECT_ROOT / "data" / "coco"
STREET_CLASSES = ("car", "bus", "bicycle", "motorcycle", "traffic light")
STAT_NAMES = ("AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large")


def street_subset(coco: COCO) -> list[int]:
    name_to_id = {c["name"]: c["id"] for c in coco.loadCats(coco.getCatIds())}
    people = set(coco.getImgIds(catIds=[name_to_id["person"]]))
    street = set()
    for name in STREET_CLASSES:
        street |= set(coco.getImgIds(catIds=[name_to_id[name]]))
    return sorted(people & street)


def evaluate(coco: COCO, results: list, iou_type: str, img_ids: list[int], cat_ids=None) -> dict:
    if not results:
        return {k: 0.0 for k in STAT_NAMES}
    ev = COCOeval(coco, coco.loadRes(copy.deepcopy(results)), iou_type)
    ev.params.imgIds = img_ids
    if cat_ids:
        ev.params.catIds = cat_ids
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return {k: float(v) for k, v in zip(STAT_NAMES, ev.stats[:6])}


def box_entry(img_id, cat_id, det) -> dict:
    x1, y1, x2, y2 = det.box_xyxy
    return {"image_id": img_id, "category_id": cat_id, "score": det.score,
            "bbox": [x1, y1, x2 - x1, y2 - y1]}


def mask_entry(img_id, cat_id, det, mask: np.ndarray) -> dict:
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode("ascii")
    return {"image_id": img_id, "category_id": cat_id, "score": det.score, "segmentation": rle}


def filled_box(shape, box) -> np.ndarray:
    m = np.zeros(shape, dtype=bool)
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    m[max(y1, 0):y2, max(x1, 0):x2] = True
    return m


def run_detection(coco, base, cat_ids, img_ids) -> dict:
    cfg = copy.deepcopy(base)
    cfg["detector"]["conf_threshold"], cfg["detector"]["nms_threshold"] = 0.01, 0.65
    detector = YoloxDetector(cfg)
    results, start = [], time.time()
    for i, img_id in enumerate(img_ids):
        info = coco.loadImgs(img_id)[0]
        for det in detector(load_image(COCO_DIR / "val2017" / info["file_name"])):
            results.append(box_entry(img_id, cat_ids[det.class_id], det))
        if (i + 1) % 250 == 0:
            print(f"[detection {i + 1}/{len(img_ids)}] {time.time() - start:.0f}s", flush=True)
    return {"all_classes": evaluate(coco, results, "bbox", img_ids),
            "person": evaluate(coco, results, "bbox", img_ids, [1]), "images": len(img_ids)}


def run_segmentation(coco, base, cat_ids, img_ids) -> dict:
    detector = YoloxDetector(base)
    segmenters = {s: build_segmenter(variant_config(base, segmenter=s)) for s in SEG_VARIANTS}
    boxes, masks = [], {"filled_box": [], **{s: [] for s in SEG_VARIANTS}}
    start = time.time()
    for i, img_id in enumerate(img_ids):
        info = coco.loadImgs(img_id)[0]
        image = load_image(COCO_DIR / "val2017" / info["file_name"])
        dets = detector(image)
        for det in dets:
            cat = cat_ids[det.class_id]
            boxes.append(box_entry(img_id, cat, det))
            masks["filled_box"].append(mask_entry(img_id, cat, det,
                                                  filled_box(image.shape[:2], det.box_xyxy)))
        for s, seg in segmenters.items():
            for det in seg(image, dets):
                masks[s].append(mask_entry(img_id, cat_ids[det.class_id], det, det.mask))
        print(f"[segmentation {i + 1}/{len(img_ids)}] {len(dets)} objects, "
              f"{time.time() - start:.0f}s", flush=True)
    out = {"images": len(img_ids), "conf_threshold": base["detector"]["conf_threshold"],
           "bbox": {"all_classes": evaluate(coco, boxes, "bbox", img_ids),
                    "person": evaluate(coco, boxes, "bbox", img_ids, [1])}}
    for name, res in masks.items():
        out[name] = {"all_classes": evaluate(coco, res, "segm", img_ids),
                     "person": evaluate(coco, res, "segm", img_ids, [1])}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--limit", type=int, default=0, help="use only the first N images per run")
    p.add_argument("--skip-detection", action="store_true")
    args = p.parse_args()

    ann = COCO_DIR / "annotations" / "instances_val2017.json"
    if not ann.is_file():
        raise FileNotFoundError(f"COCO labels not found: {ann}")
    coco = COCO(str(ann))
    cat_ids = sorted(coco.getCatIds())  # YOLOX class index -> COCO category id
    if len(cat_ids) != 80:
        raise ValueError(f"expected 80 COCO categories, got {len(cat_ids)}")
    base = base_config()
    all_ids, street_ids = sorted(coco.getImgIds()), street_subset(coco)
    if args.limit:
        all_ids, street_ids = all_ids[: args.limit], street_ids[: args.limit]

    if not args.skip_detection:
        print("wrote", write_json("coco_detection.json", run_detection(coco, base, cat_ids, all_ids)))
    print("wrote", write_json("coco_segmentation.json",
                              run_segmentation(coco, base, cat_ids, street_ids)))


if __name__ == "__main__":
    main()
