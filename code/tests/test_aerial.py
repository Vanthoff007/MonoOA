import json

import cv2
import numpy as np
import pytest

from aerial import build_dataset, sample_frames
from aerial.labels import (Box, mask_to_boxes, parse_visdrone, read_class_dict,
                           semantic_rgb_to_boxes)

CMAP = {1: "person", 2: "person"}


def test_parse_visdrone_keeps_people_drops_rest():
    text = "\n".join([
        "10,20,5,12,1,1,0,0",     # pedestrian
        "30,40,6,6,1,2,0,1,",     # people (trailing comma, as in some files)
        "0,0,50,50,0,0,0,0",      # ignored region
        "1,1,20,10,1,4,0,0",      # car -> dropped
        "5,5,4,4,0,1,0,0",        # score 0 -> dropped
        "5,5,4,4,1,1,2,0",        # truncation 2 -> dropped
    ])
    boxes = parse_visdrone(text, CMAP)
    assert boxes == [Box(10, 20, 5, 12, "person"), Box(30, 40, 6, 6, "person")]


def test_parse_visdrone_rejects_short_line():
    with pytest.raises(ValueError):
        parse_visdrone("1,2,3", CMAP)


def test_mask_to_boxes_splits_blobs_and_drops_small():
    m = np.zeros((100, 100), bool)
    m[10:30, 10:40] = True       # 600 px
    m[60:90, 50:60] = True       # 300 px
    m[0:2, 98:100] = True        # 4 px, below 1% of 10,000
    boxes = mask_to_boxes(m, "tree", min_area_frac=0.01)
    assert sorted((b.x, b.y, b.w, b.h) for b in boxes) == [(10, 10, 30, 20), (50, 60, 10, 30)]


def test_semantic_rgb_to_boxes(tmp_path):
    csv = tmp_path / "class_dict.csv"
    csv.write_text("name, r, g, b\nunlabeled,0,0,0\ntree,51,51,0\nroof,70,70,70\n")
    colours = read_class_dict(csv)
    assert colours["tree"] == (51, 51, 0)
    lab = np.zeros((50, 50, 3), np.uint8)
    lab[5:15, 5:15] = (51, 51, 0)
    lab[30:45, 20:40] = (70, 70, 70)
    boxes = semantic_rgb_to_boxes(lab, colours, {"tree": "tree", "roof": "building"}, 0.01)
    assert {(b.label, b.x, b.y, b.w, b.h) for b in boxes} == {
        ("tree", 5, 5, 10, 10), ("building", 20, 30, 20, 15)}
    with pytest.raises(KeyError):
        semantic_rgb_to_boxes(lab, colours, {"pool": "x"}, 0.01)


def _write_img(path, h, w):
    cv2.imwrite(str(path), np.full((h, w, 3), 128, np.uint8))


def test_build_dataset_end_to_end(tmp_path):
    vd = tmp_path / "vd"
    (vd / "images").mkdir(parents=True)
    (vd / "annotations").mkdir()
    _write_img(vd / "images" / "a.jpg", 1000, 2000)          # resized by 1333/2000
    (vd / "annotations" / "a.txt").write_text("200,100,30,60,1,1,0,0\n")

    sdd = tmp_path / "sdd"
    (sdd / "img").mkdir(parents=True)
    (sdd / "lab").mkdir()
    (sdd / "class_dict.csv").write_text("name,r,g,b\ntree,51,51,0\nroof,70,70,70\nperson,255,22,96\n")
    for i in range(3):
        _write_img(sdd / "img" / f"{i:03d}.jpg", 400, 600)
        lab = np.zeros((400, 600, 3), np.uint8)
        lab[50:150, 50:200] = (0, 51, 51)                     # tree, written as BGR
        cv2.imwrite(str(sdd / "lab" / f"{i:03d}.png"), lab)

    out = tmp_path / "out"
    build_dataset.main(["--out", str(out), "--visdrone-train", str(vd),
                        "--sdd-images", str(sdd / "img"), "--sdd-labels", str(sdd / "lab"),
                        "--sdd-class-dict", str(sdd / "class_dict.csv")])
    train = json.loads((out / "annotations" / "instances_train2017.json").read_text())
    val = json.loads((out / "annotations" / "instances_val2017.json").read_text())
    assert [c["name"] for c in train["categories"]] == ["person", "tree", "building"]
    assert len(train["images"]) + len(val["images"]) == 4
    vd_img = next(i for i in train["images"] if i["file_name"] == "visdrone_a.jpg")
    assert vd_img["width"] == 1333
    person = next(a for a in train["annotations"] if a["image_id"] == vd_img["id"])
    assert person["bbox"] == pytest.approx([133.3, 66.65, 20.0, 40.0], abs=0.01)
    trees = [a for a in train["annotations"] + val["annotations"] if a["category_id"] == 2]
    assert len(trees) == 3
    assert trees[0]["bbox"] == [50, 50, 150, 100]
    for img in train["images"]:
        assert (out / "train2017" / img["file_name"]).is_file()


def test_build_dataset_needs_a_source(tmp_path):
    with pytest.raises(SystemExit):
        build_dataset.main(["--out", str(tmp_path)])


def test_sample_frames(tmp_path):
    video = tmp_path / "v.avi"
    vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 48))
    for i in range(60):
        vw.write(np.full((48, 64, 3), i, np.uint8))
    vw.release()
    out = tmp_path / "frames"
    assert sample_frames.sample(video, out, every_n=25, max_frames=0) == 3
    assert sorted(p.name for p in out.iterdir()) == ["v_000000.jpg", "v_000025.jpg", "v_000050.jpg"]
    assert sample_frames.sample(video, tmp_path / "f2", every_n=10, max_frames=2) == 2
