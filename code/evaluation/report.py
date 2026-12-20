"""Turn outputs/ablation/*.json into a Markdown report (outputs/ablation/report.md)."""
import json
from collections import defaultdict

import numpy as np

from common import DEPTH_VARIANTS, OUT_DIR, PROJECT_ROOT, SEG_VARIANTS
from evaluation.metrics import depth_errors

# Parameter counts summed from the weight files (see docs/architecture.md).
MODELS = {
    "yolox": ("YOLOX-Nano", "models/yolox/yolox_nano.pth", "0.91 M", "Apache-2.0"),
    "mobile_sam": ("MobileSAM", "models/sam/mobile_sam.pt", "10.1 M", "Apache-2.0"),
    "sam2": ("SAM 2.1 Hiera-Tiny", "models/sam/sam2.1_hiera_tiny.pt", "39.0 M", "Apache-2.0"),
    "dav2_vits": ("Depth Anything V2 metric ViT-S",
                  "models/depth_anything/depth_anything_v2_metric_vkitti_vits.pth", "24.8 M",
                  "Apache-2.0"),
    "dav2_vitb": ("Depth Anything V2 metric ViT-B",
                  "models/depth_anything/depth_anything_v2_metric_vkitti_vitb.pth", "97.5 M",
                  "CC BY-NC 4.0"),
    "midas": ("MiDaS v3.1 Swin2-Tiny-256", "models/midas/dpt_swin2_tiny_256.pt", "43.0 M", "MIT"),
}
REGIONS = ("box",) + SEG_VARIANTS


def load(name):
    path = OUT_DIR / name
    return json.loads(path.read_text()) if path.is_file() else None


def table(header, rows) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def f(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


def model_section() -> list[str]:
    rows = []
    for key, (name, weights, params, lic) in MODELS.items():
        b = load(f"bench_{key}.json")
        size = (PROJECT_ROOT / weights).stat().st_size / 1e6
        if b is None:
            rows.append([name, params, f"{size:.1f}", lic, "not run", "", ""])
            continue
        if "total" in b:
            lat, p90 = b["total"]["median_ms"], b["total"]["p90_ms"]
            lat_s = f"{lat:.0f}"
        else:
            lat, p90 = b["image_encoder"]["median_ms"], b["image_encoder"]["p90_ms"]
            lat_s = f"{lat:.0f} encoder + {b['per_box_decoder']['median_ms']:.0f} per box"
        rows.append([name, params, f"{size:.1f}", lic, lat_s, f"{p90:.0f}",
                     f"{b['peak_rss_mb'] - b['rss_after_import_mb']:.0f}"])
    b = load("bench_yolox.json") or {}
    note = (f"CPU: {b.get('cpu', '?')}, {b.get('threads', '?')} threads, PyTorch {b.get('torch', '?')}, "
            f"image {b.get('image_hw', '?')}. Memory = peak RSS minus RSS after imports.")
    return ["## Models: size, speed, memory (desktop CPU)", "", note, ""] + table(
        ["Model", "Params", "File MB", "Licence", "Median ms", "p90 ms", "Extra memory MB"], rows)


RANGES = ((0.0, 10.0), (10.0, 20.0), (20.0, 80.0))  # ground-truth distance bands, metres


def depth_name(key: str) -> str:
    """Display name of a depth result key, e.g. 'dav2_vits_aligned'."""
    base = key[: -len("_aligned")] if key.endswith("_aligned") else key
    name = MODELS[base][0]
    if key.endswith("_aligned") or base == "midas":
        name += " (aligned per image)"
    return name


def _depth_keys(keys) -> list[str]:
    """Depth result keys in a stable order: each model raw, then aligned."""
    order = [k for d in DEPTH_VARIANTS for k in (d, f"{d}_aligned")]
    return [k for k in order if k in set(keys)]


def _errors_row(pairs):
    p, g = map(np.array, zip(*pairs))
    e = depth_errors(p, g)
    return [e["n"], f(e["abs_rel"]), f(e["rmse"], 2), f(e["delta1"])]


def diode_section(suffix: str = "", title: str = None) -> list[str]:
    title = title or "Depth accuracy on DIODE outdoor (metric laser ground truth, 0 to 80 m)"
    out = ["", f"## {title}", ""]
    dense = load(f"diode_dense{suffix}.json")
    if dense:
        out += table(["Depth model", "Images", "AbsRel", "RMSE m", "delta1"],
                     [[depth_name(d), dense[d].get("images"), f(dense[d].get("abs_rel")),
                       f(dense[d].get("rmse"), 2), f(dense[d].get("delta1"))]
                      for d in _depth_keys(dense)])
        out += ["", "\"Aligned per image\" means scale and shift fitted to the ground truth on "
                "every image (MiDaS always; metric models as a second score). That is not possible "
                "on the drone, so aligned numbers are an upper bound. Compare aligned with aligned "
                "for depth quality, and raw metric numbers for what the drone would see."]
    counts = load(f"diode_detections{suffix}.json") or {}
    n_dets = sum(len(v) for v in counts.values())
    out += ["", f"Detections on DIODE outdoor (conf as in default.yaml): {n_dets} objects in "
            f"{sum(1 for v in counts.values() if v)} of {len(counts)} images."]
    rows = load(f"diode_objects{suffix}.json")
    if not rows:
        return out + ["", "No per-object results."]
    out += ["", "### Per-object distance (10th percentile of depth inside the region)", ""]
    groups = defaultdict(list)
    for r in rows:
        if r["pred"] is not None:
            groups[(r["region"], r["depth"])].append((r["pred"], r["gt"]))
    keys = _depth_keys({d for _, d in groups})
    body = [[region, depth_name(d), *_errors_row(groups[(region, d)])]
            for region in REGIONS for d in keys if groups.get((region, d))]
    out += table(["Region", "Depth model", "Objects", "AbsRel", "RMSE m", "delta1"], body)
    out += _range_section(groups, keys)
    out += ["", f"Objects detected on DIODE outdoor: "
            f"{len({(r['image'], r['label'], r['score']) for r in rows})}; labels: "
            + ", ".join(f"{k} {v}" for k, v in _label_counts(rows).items())]
    if any(r["region"] != "box" for r in rows):
        out += _box_vs_mask(rows)
    return out


def _range_section(groups, keys) -> list[str]:
    """Box-region distance errors split by true distance: near objects matter most."""
    out = ["", "### Per-object distance by true distance (box regions)", ""]
    body = []
    for lo, hi in RANGES:
        for d in keys:
            pairs = [(p, g) for p, g in groups.get(("box", d), []) if lo <= g < hi]
            if pairs:
                ratio = float(np.median([p / g for p, g in pairs]))
                body.append([f"{lo:.0f} to {hi:.0f} m", depth_name(d), *_errors_row(pairs),
                             f(ratio, 2)])
    return out + table(["True distance", "Depth model", "Objects", "AbsRel", "RMSE m", "delta1",
                        "Median predicted / true"], body)


def _label_counts(rows) -> dict:
    seen, counts = set(), defaultdict(int)
    for r in rows:
        key = (r["image"], r["label"], r["score"])
        if key not in seen:
            seen.add(key)
            counts[r["label"]] += 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


def _box_vs_mask(rows) -> list[str]:
    """How far the ground-truth distance over a box is from the one over a mask."""
    gt = defaultdict(dict)
    for r in rows:
        gt[(r["image"], r["label"], r["score"])][r["region"]] = r["gt"]
    out = ["", "### Box vs mask: ground-truth distance gap", ""]
    body = []
    for s in SEG_VARIANTS:
        pairs = [(v["box"], v[s]) for v in gt.values() if "box" in v and s in v]
        if pairs:
            b, m = map(np.array, zip(*pairs))
            body.append([s, len(pairs), f(float(np.mean(np.abs(b - m) / m))),
                         f(float(np.mean(b - m)), 2)])
    return out + table(["Mask", "Objects", "Mean relative gap", "Mean gap m (box minus mask)"],
                       body)


def coco_section() -> list[str]:
    out = ["", "## COCO val2017", ""]
    det = load("coco_detection.json")
    if det:
        a, p = det["all_classes"], det["person"]
        out += [f"Detection, all {det['images']} images, conf 0.01, NMS 0.65 (standard settings):", ""]
        out += table(["Classes", "AP", "AP50", "AP75", "AP small", "AP medium", "AP large"],
                     [["all 80", *(f(a[k]) for k in a)], ["person", *(f(p[k]) for k in p)]])
    seg = load("coco_segmentation.json")
    if seg:
        out += ["", f"Street subset ({seg['images']} images), pipeline threshold "
                f"conf {seg['conf_threshold']}. Same boxes, three ways to make masks:", ""]
        body = [["boxes (bbox AP)", f(seg["bbox"]["all_classes"]["AP"]),
                 f(seg["bbox"]["all_classes"]["AP50"]), f(seg["bbox"]["person"]["AP"])]]
        for k in ("filled_box",) + SEG_VARIANTS:
            body.append([f"{k} (mask AP)", f(seg[k]["all_classes"]["AP"]),
                         f(seg[k]["all_classes"]["AP50"]), f(seg[k]["person"]["AP"])])
        out += table(["Output", "AP all", "AP50 all", "AP person"], body)
    return out


def main() -> None:
    lines = ["# Ablation results (generated)", ""] + model_section() + diode_section()
    if load("diode_dense_fair.json"):
        lines += diode_section("_fair", "Fair depth check on DIODE outdoor (eval_diode.py --tag fair)")
    lines += coco_section()
    path = OUT_DIR / "report.md"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("\nwrote", path)


if __name__ == "__main__":
    main()
