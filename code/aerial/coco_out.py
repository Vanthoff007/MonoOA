"""Write images and boxes as a COCO-style set in the layout YOLOX's COCODataset reads.

<out>/train2017/*.jpg, <out>/val2017/*.jpg, <out>/annotations/instances_{train,val}2017.json
"""
import json
from pathlib import Path

import cv2
import numpy as np

SPLITS = {"train": "train2017", "val": "val2017"}


def resize_max_side(img: np.ndarray, max_side: int) -> tuple:
    """Shrink so the longest side is at most max_side; returns (image, scale)."""
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return img, s


class CocoWriter:
    def __init__(self, out_dir: Path, classes: list, jpeg_quality: int, min_box_side: float):
        self.out = Path(out_dir)
        self.cat_id = {name: i + 1 for i, name in enumerate(classes)}  # COCO ids start at 1
        self.quality = int(jpeg_quality)
        self.min_side = float(min_box_side)
        self.data = {s: {"images": [], "annotations": [],
                         "categories": [{"id": i, "name": n} for n, i in self.cat_id.items()]}
                     for s in SPLITS}
        self._img_id = 0
        self._ann_id = 0
        for d in SPLITS.values():
            (self.out / d).mkdir(parents=True, exist_ok=True)
        (self.out / "annotations").mkdir(parents=True, exist_ok=True)

    def add(self, split: str, name: str, img: np.ndarray, boxes: list) -> int:
        """Save one image (already resized) and its boxes; returns boxes kept."""
        if split not in SPLITS:
            raise ValueError(f"unknown split {split}")
        h, w = img.shape[:2]
        path = self.out / SPLITS[split] / f"{name}.jpg"
        if not cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, self.quality]):
            raise OSError(f"could not write {path}")
        self._img_id += 1
        d = self.data[split]
        d["images"].append({"id": self._img_id, "file_name": path.name, "width": w, "height": h})
        kept = 0
        for b in boxes:
            x1, y1 = max(0.0, b.x), max(0.0, b.y)
            x2, y2 = min(float(w), b.x + b.w), min(float(h), b.y + b.h)
            bw, bh = x2 - x1, y2 - y1
            if min(bw, bh) < self.min_side:
                continue
            if b.label not in self.cat_id:
                raise KeyError(f"class '{b.label}' not in {list(self.cat_id)}")
            self._ann_id += 1
            d["annotations"].append({
                "id": self._ann_id, "image_id": self._img_id, "category_id": self.cat_id[b.label],
                "bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                "area": round(bw * bh, 2), "iscrowd": 0})
            kept += 1
        return kept

    def close(self) -> dict:
        """Write the json files; returns per-split counts."""
        counts = {}
        for split, d in self.data.items():
            with open(self.out / "annotations" / f"instances_{SPLITS[split]}.json", "w") as f:
                json.dump(d, f)
            per_class = {n: 0 for n in self.cat_id}
            inv = {i: n for n, i in self.cat_id.items()}
            for a in d["annotations"]:
                per_class[inv[a["category_id"]]] += 1
            counts[split] = {"images": len(d["images"]), **per_class}
        return counts
