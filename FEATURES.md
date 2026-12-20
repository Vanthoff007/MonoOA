# FEATURES

## Done
- Depth model picked (2026-12-20): Depth Anything V2 metric ViT-S (Apache-2.0, 99 MB, 24.8 M params; 1180 ms on desktop CPU). Beat MiDaS on equal terms (per-object AbsRel 0.40 vs 0.46). Now the default in `default.yaml`. Region: inner box, no SAM at runtime.
- Model weights (2026-12-17): YOLOX-Nano 7.7 MB, MobileSAM 40.7 MB, SAM 2.1 Tiny 156 MB, MiDaS Swin2-Tiny 172 MB. Depth Anything V2 metric ViT-B (390 MB) was already there.
- Single-image pipeline boilerplate (2026-12-17): YOLOX-Nano detection -> MobileSAM masks (optional) -> depth (Depth Anything V2 metric or MiDaS) -> distance per object. CLI in `code/main.py`, prints per-stage timings, saves annotated image and depth map.
- Unit tests for distance, pre-processing and config (no weights needed).
- Architecture docs for all five models in `docs/architecture.md` (2026-12-17): diagrams, layer settings, parameter counts from the weight files.
- PDF of the architecture doc (`docs/architecture.pdf`, 558 kB, 7 pages), built by `code/tools/md_to_pdf.py` (mermaid-cli + headless Chrome) (2026-12-17).
- COCO val2017 test set (2026-12-17): 5,000 photos, 2,693 with people; boxes, masks and keypoints. See `docs/datasets.md`.

- Ablation run (2026-12-17, desktop CPU, 4 threads): results in `outputs/ablation/report.md`. Per model: YOLOX-Nano 29 ms / 7.7 MB / +141 MB RAM; MiDaS Swin2-Tiny 266 ms / 172 MB / +486 MB; DA V2 ViT-S 1180 ms / 99 MB / +528 MB; DA V2 ViT-B 2832 ms / 390 MB / +956 MB; MobileSAM 849 ms + 40 ms per box / 41 MB / +504 MB; SAM 2.1 Tiny 1386 ms + 32 ms per box / 156 MB / +893 MB. YOLOX-Nano COCO AP 0.257 (person 0.384).
- SAM 2.1 Tiny as a second segmenter (`--segmenter sam2`).

- Fair depth check code (2026-12-20): metric depth models also scored with per-image alignment like MiDaS; `eval_diode.py --depths ... --no-masks --tag fair`; report adds per-object errors by true distance (under 10 m, 10 to 20 m, over 20 m). Evaluation only, nothing changes on the drone.
- Real-time video pipeline code (2026-12-20, `code/realtime/`): static-shape ONNX export (opset 17, no custom ops), PyTorch FP32 reference on 50 frames, TensorRT engine build (FP16 via an FP16 ONNX copy), engine-vs-FP32 accuracy check, and `run_video.py` (decode thread, both engines on separate CUDA streams, CPU post-processing of frame t-1 overlapped with GPU work on frame t, distance read from the depth map at model resolution, optional save/show, per-stage benchmark). Plumbing tested with small stand-in engines on a 640 x 480 video: everything except the two models costs about 3.8 ms per frame (ceiling about 260 FPS), CPU RAM peak about 740 MB (mostly TensorRT libraries), GPU about 88 MB for the stand-in engines. Faster pre-processing: Depth Anything input 4.6 ms -> 0.28 ms per frame (OpenCV writes straight into the engine buffer). Real model numbers in ISSUE #19.
- Install size (2026-12-20): TensorRT 11.5 + cuda-bindings + onnx + onnxconverter-common added about 4.6 GB to `.venv` (1,151 MB -> 5,742 MB). Running engines alone would need only the about 46 MB lean runtime (not tried).

## Working on
- Laptop goal reached (2026-12-20, ISSUE #19): YOLOX-Nano + DA V2 Small metric FP16 engines at 60.1 FPS with depth 392 x 518 (AbsRel 0.105 vs the upstream 518 x 686 input) or 100.7 FPS at 294 x 392 (AbsRel 0.235). Engine files: YOLOX 11 MB, depth 57.5 / 58.1 MB. GPU memory 134 / 112 MB, CPU RAM peak 875 MB.
- Was the main goal (2026-12-20): run the whole pipeline (YOLOX-Nano + Depth Anything V2 Small metric + distance per object from the inner 60% of the box, no SAM) at 25 to 30 FPS on the development laptop's NVIDIA RTX A500, using TensorRT FP16 engines built from static-shape ONNX exports. Input: 640 x 480 video. Size, memory and speed numbers will be added once measured (ISSUE #19). Needs new libraries (TensorRT, onnx); install plan pending approval.
- Fixing the metric scale of DA V2 ViT-S for near objects (ISSUE #5).

## Planned
- Tree and building detection (YOLOX-Nano is COCO-only).
- Offline SAM labelling of tree/building masks.

## Decided against
- MiDaS Swin2-Tiny as the depth model (2026-12-20): slightly worse depth than DA V2 ViT-S when both are scaled the same way, bigger file (172 MB), and no metres at all. It was 4.4x faster on CPU.
- Other hardware (2026-12-20): Raspberry Pi 5 / CM5 with Hailo-8 or Hailo-10H, Jetson Orin Nano Super, RK3588 / RK3576 boards. Compared with sourced numbers (https://claude.ai/artifact/YWtiac6ce4EjjJwieVnz3X); the person chose to stay on RB5. Reasons from the comparison: nothing near the first budget (about $50) reached 10 to 15 FPS, the cheaper accelerators only run Depth Anything V2 at 224 px INT8 with unknown accuracy, and each alternative would cost about ₹26,000 to ₹47,000 to buy (Indian listings, 20 Dec 2026).
- Depth Anything V2 ViT-B: non-commercial licence, 390 MB, 2.4x slower than ViT-S, no better on DIODE (2026-12-17).
- Ultralytics YOLO (v8/11): AGPL-3.0 conflicts with an Apache-2.0 release.
- Full SAM ViT-H/ViT-B: 375 MB to 2.4 GB; MobileSAM / SAM 2.1 Tiny are enough.
- MiDaS OpenVINO models: the person does not want OpenVINO.
- MiDaS v2.1 Small: loads code from the internet through torch.hub.
