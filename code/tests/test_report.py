import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))

import report  # noqa: E402

AP = {k: 0.1 for k in ("AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large")}


def test_report_builds_from_fake_results(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "OUT_DIR", tmp_path)
    (tmp_path / "bench_yolox.json").write_text(json.dumps({
        "total": {"median_ms": 10, "p90_ms": 12}, "peak_rss_mb": 500, "rss_after_import_mb": 400,
        "cpu": "x", "threads": 4, "torch": "t", "image_hw": [1, 1]}))
    (tmp_path / "bench_sam2.json").write_text(json.dumps({
        "image_encoder": {"median_ms": 900, "p90_ms": 950}, "per_box_decoder": {"median_ms": 20},
        "peak_rss_mb": 900, "rss_after_import_mb": 400}))
    (tmp_path / "diode_dense.json").write_text(json.dumps(
        {"midas": {"abs_rel": 0.2, "rmse": 5.0, "delta1": 0.7, "images": 3}}))
    rows = [{"image": "a", "label": "person", "score": 0.9, "region": r, "depth": "midas",
             "gt": g, "pred": 2.0} for r, g in (("box", 4.0), ("sam2", 2.0))]
    (tmp_path / "diode_objects.json").write_text(json.dumps(rows))
    fair = [{"image": "a", "label": "car", "score": 0.5, "region": "box", "depth": d,
             "gt": 5.0, "pred": p} for d, p in (("dav2_vits", 10.0), ("dav2_vits_aligned", 5.0))]
    (tmp_path / "diode_objects_fair.json").write_text(json.dumps(fair))
    (tmp_path / "diode_dense_fair.json").write_text(json.dumps(
        {"dav2_vits_aligned": {"abs_rel": 0.1, "rmse": 1.0, "delta1": 0.9, "images": 1},
         "dav2_vits": {"abs_rel": 0.5, "rmse": 4.0, "delta1": 0.2, "images": 1}}))
    (tmp_path / "coco_detection.json").write_text(json.dumps(
        {"images": 5, "all_classes": AP, "person": AP}))
    seg = {"images": 2, "conf_threshold": 0.35, "bbox": {"all_classes": AP, "person": AP}}
    for k in ("filled_box", "mobile_sam", "sam2"):
        seg[k] = {"all_classes": AP, "person": AP}
    (tmp_path / "coco_segmentation.json").write_text(json.dumps(seg))
    report.main()
    text = (tmp_path / "report.md").read_text()
    assert "900 encoder + 20 per box" in text
    assert "| sam2 | 1 | 1.000 | 2.00 |" in text  # box gt 4 m vs mask gt 2 m
    assert "not run" in text  # missing benchmarks are marked
    assert "## Fair depth check" in text
    # raw listed before aligned; near band shows the 2x overestimate of the raw model
    assert text.index("| Depth Anything V2 metric ViT-S | 1 |") < text.index(
        "| Depth Anything V2 metric ViT-S (aligned per image) | 1 |")
    assert "| 0 to 10 m | Depth Anything V2 metric ViT-S | 1 | 1.000 | 5.00 | 0.000 | 2.00 |" in text
