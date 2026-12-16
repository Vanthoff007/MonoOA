# FEATURES

## Done
- Model weights (2026-12-17): YOLOX-Nano 7.7 MB, MobileSAM 40.7 MB, SAM 2.1 Tiny 156 MB, MiDaS Swin2-Tiny 172 MB. Depth Anything V2 metric ViT-B (390 MB) was already there.
- Single-image pipeline boilerplate (2026-12-17): YOLOX-Nano detection -> MobileSAM masks (optional) -> depth (Depth Anything V2 metric or MiDaS) -> distance per object. CLI in `code/main.py`, prints per-stage timings, saves annotated image and depth map.
- Unit tests for distance, pre-processing and config (no weights needed).
- Architecture docs for all five models in `docs/architecture.md` (2026-12-17): diagrams, layer settings, parameter counts from the weight files.
- PDF of the architecture doc (`docs/architecture.pdf`, 558 kB, 7 pages), built by `code/tools/md_to_pdf.py` (mermaid-cli + headless Chrome) (2026-12-17).
- COCO val2017 test set (2026-12-17): 5,000 photos, 2,693 with people; boxes, masks and keypoints. See `docs/datasets.md`.

## Working on
- Ablation scripts in `code/evaluation/` (bench, DIODE, COCO, report) and SAM 2.1 Tiny as a second segmenter (`--segmenter sam2`). Waiting for the first run.
- DIODE validation set download and a first end-to-end run (desktop CPU numbers only, not RB5).

## Planned
- Measure speed and memory per stage on RB5.
- Smaller depth model for the drone (Depth Anything V2 Small metric, about 100 MB vs 390 MB for ViT-B) and ONNX / QNN export.
- Tree and building detection (YOLOX-Nano is COCO-only).
- Offline SAM labelling of tree/building masks.
- Compare distances against DIODE ground-truth depth.

## Decided against
- Ultralytics YOLO (v8/11): AGPL-3.0 conflicts with an Apache-2.0 release.
- Full SAM ViT-H/ViT-B: 375 MB to 2.4 GB; MobileSAM / SAM 2.1 Tiny are enough.
- MiDaS OpenVINO models: the person does not want OpenVINO.
- MiDaS v2.1 Small: loads code from the internet through torch.hub.
