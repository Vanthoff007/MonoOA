"""Build one 3-class (person, tree, building) COCO set for YOLOX from top-down sources.

Sources (any mix; each is optional, at least one is needed):
  VisDrone-DET   people seen from drones      --visdrone-train DIR --visdrone-val DIR
                 (each DIR holds images/ and annotations/, as in the official zips)
  Semantic Drone trees, roofs, people (masks) --sdd-images DIR --sdd-labels DIR --sdd-class-dict CSV
                 (RGB label images matched to photos by file stem)
  Own frames     your labelled flight frames  --own-coco JSON --own-images DIR
                 (COCO export from a labelling tool; category names person/tree/building)

Example:
  python code/aerial/build_dataset.py --out <data>/aerial \
      --visdrone-train <dl>/VisDrone2019-DET-train --visdrone-val <dl>/VisDrone2019-DET-val \
      --sdd-images <dl>/semantic_drone/images --sdd-labels <dl>/semantic_drone/label_images \
      --sdd-class-dict <dl>/semantic_drone/class_dict.csv
"""
import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aerial.coco_out import CocoWriter, resize_max_side  # noqa: E402
from aerial.labels import Box, parse_visdrone, read_class_dict, semantic_rgb_to_boxes  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png"}
DEFAULT_CFG = Path(__file__).resolve().parents[1] / "configs" / "aerial.yaml"


def _images(d: Path) -> list:
    if not d.is_dir():
        raise FileNotFoundError(f"not a folder: {d}")
    return sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXT)


def _read(path: Path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise OSError(f"could not read image {path}")
    return img


def _split_for(i: int, order: list, val_n: int) -> str:
    return "val" if order[i] < val_n else "train"


def _shuffled_ranks(n: int, seed: int) -> list:
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    ranks = [0] * n
    for r, i in enumerate(idx):
        ranks[i] = r
    return ranks


def add_visdrone(w: CocoWriter, root: Path, split: str, cfg: dict, max_side: int) -> int:
    vc = cfg["visdrone"]
    cmap = {int(k): v for k, v in vc["category_map"].items()}
    n = 0
    for img_path in _images(root / "images"):
        ann = root / "annotations" / f"{img_path.stem}.txt"
        if not ann.is_file():
            raise FileNotFoundError(f"no annotation for {img_path.name}: {ann}")
        boxes = parse_visdrone(ann.read_text(), cmap, vc["skip_score_zero"], vc["max_truncation"])
        img, s = resize_max_side(_read(img_path), max_side)
        w.add(split, f"visdrone_{img_path.stem}", img, [b.scaled(s) for b in boxes])
        n += 1
    return n


def add_semantic_drone(w: CocoWriter, images: Path, labels: Path, class_dict: Path,
                       cfg: dict, max_side: int) -> int:
    sc = cfg["semantic_drone"]
    colours = read_class_dict(class_dict)
    paths = _images(images)
    ranks = _shuffled_ranks(len(paths), cfg["split"]["seed"])
    val_n = round(len(paths) * cfg["split"]["val_fraction"])
    for i, img_path in enumerate(paths):
        lab = next((labels / f"{img_path.stem}{e}" for e in (".png", ".PNG")
                    if (labels / f"{img_path.stem}{e}").is_file()), None)
        if lab is None:
            raise FileNotFoundError(f"no label image for {img_path.name} in {labels}")
        img, _ = resize_max_side(_read(img_path), max_side)
        h, wd = img.shape[:2]
        # Nearest-neighbour keeps label colours exact; boxes come out at the resized scale.
        lab_rgb = cv2.cvtColor(cv2.resize(_read(lab), (wd, h), interpolation=cv2.INTER_NEAREST),
                               cv2.COLOR_BGR2RGB)
        boxes = semantic_rgb_to_boxes(lab_rgb, colours, sc["class_map"],
                                      sc["min_component_area"], sc["morph_close_px"])
        w.add(_split_for(i, ranks, val_n), f"sdd_{img_path.stem}", img, boxes)
    return len(paths)


def add_own_coco(w: CocoWriter, ann_json: Path, images: Path, cfg: dict, max_side: int) -> int:
    with open(ann_json) as f:
        coco = json.load(f)
    wanted = {c.lower() for c in cfg["classes"]}
    cat_name = {c["id"]: c["name"].lower() for c in coco.get("categories", [])}
    unknown = set(cat_name.values()) - wanted
    if unknown:
        print(f"note: own labels with classes {sorted(unknown)} are dropped")
    by_img = {}
    for a in coco.get("annotations", []):
        name = cat_name.get(a["category_id"])
        if name in wanted:
            by_img.setdefault(a["image_id"], []).append(Box(*map(float, a["bbox"]), name))
    imgs = coco.get("images", [])
    ranks = _shuffled_ranks(len(imgs), cfg["split"]["seed"])
    val_n = round(len(imgs) * cfg["split"]["val_fraction"])
    for i, im in enumerate(imgs):
        img, s = resize_max_side(_read(images / im["file_name"]), max_side)
        stem = Path(im["file_name"]).stem
        w.add(_split_for(i, ranks, val_n), f"own_{stem}", img,
              [b.scaled(s) for b in by_img.get(im["id"], [])])
    return len(imgs)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=DEFAULT_CFG)
    ap.add_argument("--visdrone-train", type=Path)
    ap.add_argument("--visdrone-val", type=Path)
    ap.add_argument("--sdd-images", type=Path)
    ap.add_argument("--sdd-labels", type=Path)
    ap.add_argument("--sdd-class-dict", type=Path)
    ap.add_argument("--own-coco", type=Path)
    ap.add_argument("--own-images", type=Path)
    a = ap.parse_args(argv)

    sdd = [a.sdd_images, a.sdd_labels, a.sdd_class_dict]
    own = [a.own_coco, a.own_images]
    if any(sdd) and not all(sdd):
        ap.error("Semantic Drone needs --sdd-images, --sdd-labels and --sdd-class-dict")
    if any(own) and not all(own):
        ap.error("own frames need --own-coco and --own-images")
    if not (a.visdrone_train or a.visdrone_val or all(sdd) or all(own)):
        ap.error("give at least one source")

    cfg = yaml.safe_load(a.config.read_text())
    max_side = int(cfg["resize"]["max_side"])
    w = CocoWriter(a.out, cfg["classes"], cfg["resize"]["jpeg_quality"],
                   cfg["visdrone"]["min_box_side"])
    if a.visdrone_train:
        print(f"VisDrone train: {add_visdrone(w, a.visdrone_train, 'train', cfg, max_side)} images")
    if a.visdrone_val:
        print(f"VisDrone val: {add_visdrone(w, a.visdrone_val, 'val', cfg, max_side)} images")
    if all(sdd):
        print(f"Semantic Drone: {add_semantic_drone(w, *sdd, cfg, max_side)} images")
    if all(own):
        print(f"Own frames: {add_own_coco(w, *own, cfg, max_side)} images")
    for split, c in w.close().items():
        print(f"{split}: {c}")


if __name__ == "__main__":
    main()
