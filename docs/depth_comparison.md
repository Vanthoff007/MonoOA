# Depth model comparison for forward-view commands

Date: 2026-12-22. Laptop RTX A500 4 GB, TensorRT 11.5, on mains power, CPU governor `powersave`.
All numbers below were measured; nothing is estimated.

## What is compared

| key | model | input | engine | licence |
|---|---|---|---|---|
| dav2 | Depth Anything V2 metric ViT-S (current default) | 392 x 518 | FP16, 57.5 MB | Apache-2.0 |
| m3 | Metric3D v2 ViT-S | 420 x 560 | FP16, 87.8 MB | BSD-2-Clause |
| m3616 | Metric3D v2 ViT-S at its upstream input height | 616 x 812 | FP16, 95.7 MB | BSD-2-Clause |
| vda1 | Metric Video Depth Anything Small, one frame at a time | 392 x 518 | FP16, 69.2 MB | Apache-2.0 |
| vda | the same model streaming, with memory of the last 31 frames (upstream rule) | 392 x 518 | FP32 only, 137.5 + 143.1 MB (ISSUE #35) | Apache-2.0 |

`_x1.5` / `_x1.0` is the advisor's safety margin (ISSUE #30).

## Command agreement with true depth

Each cell: depth AbsRel (pixels under 80 m) · same command % / unsafe % / over-cautious %.
Unsafe = true depth says blocked, prediction says go. Frame-weighted over the runs in each set.

- AirSim 3 m: the person's round-2 recordings at 2.6 to 2.7 m (9 runs, 2,187 frames). This is the main test set.
- AirSim low: round 1, 0.4 to 1.5 m (8 runs, 1,639 frames).
- TartanAir flights: neighborhood Easy P002, P005, P015, every frame (1,612 frames).
- TartanAir sample: every 10th frame of all 21 neighborhood trajectories (2,883 frames). Not consecutive, so the streaming model is not scored on it.

| model | AirSim 3m (9 runs) | AirSim low (8 runs) | TartanAir flights (3) | TartanAir sample |
|---|---|---|---|---|
| dav2_x1.5 | 1.95 · 70 / 6.3 / 4.9 | 3.50 · 56 / 12.1 / 5.4 | 0.60 · 57 / 3.2 / 19.8 | 0.66 · 56 / 5.9 / 22.4 |
| dav2_x1.0 | 1.95 · 58 / 14.4 / 3.8 | 3.50 · 55 / 17.7 / 3.8 | 0.60 · 61 / 9.4 / 12.2 | 0.66 · 52 / 15.8 / 11.9 |
| m3_x1.5 | 0.62 · 28 / 5.0 / 34.8 | 0.47 · 28 / 5.1 / 29.8 | 0.60 · 25 / 40.6 / 18.4 | 0.59 · 42 / 19.2 / 25.7 |
| m3_x1.0 | 0.62 · 36 / 5.5 / 16.8 | 0.47 · 45 / 5.4 / 8.9 | 0.60 · 25 / 40.6 / 15.9 | 0.59 · 42 / 20.1 / 23.6 |
| m3616_x1.5 | 0.57 · 28 / 2.6 / 26.6 | 0.53 · 35 / 4.0 / 17.8 | 0.53 · 30 / 32.2 / 19.0 | 0.52 · 46 / 14.0 / 26.2 |
| m3616_x1.0 | 0.57 · 54 / 4.0 / 11.6 | 0.53 · 67 / 4.6 / 3.7 | 0.53 · 31 / 32.2 / 16.3 | 0.52 · 48 / 15.4 / 21.6 |
| vda_x1.5 | 1.52 · 69 / 5.8 / 5.1 | 2.92 · 59 / 11.5 / 3.4 | 0.58 · 68 / 3.4 / 13.8 | – |
| vda_x1.0 | 1.52 · 60 / 14.3 / 4.1 | 2.92 · 58 / 17.1 / 1.6 | 0.58 · 65 / 14.1 / 5.8 | – |
| vda1_x1.5 | 0.86 · 78 / 2.1 / 5.4 | 1.84 · 66 / 8.7 / 3.4 | 0.29 · 61 / 4.5 / 14.9 | 0.52 · 68 / 8.4 / 8.5 |
| vda1_x1.0 | 0.86 · 69 / 11.5 / 3.3 | 1.84 · 61 / 13.3 / 2.2 | 0.29 · 64 / 9.2 / 9.8 | 0.52 · 59 / 19.0 / 3.9 |

## Speed and memory

TartanAir P005 video (724 frames, 640 x 480), YOLOX-Nano FP16 + depth + advisor, `run_video.py --advise`,
two runs each (both runs agreed to 0.2 FPS; first run shown).

| key | precision | end-to-end FPS | GPU depth time | engines + buffers (GPU) | peak GPU in use | peak CPU RAM |
|---|---|---|---|---|---|---|
| dav2 | FP16 | 61.7 | 13.2 ms | 134 MB | 223 MB | 871 MB |
| m3 | FP16 | 26.8 | 34.0 ms | 188 MB | 277 MB | 994 MB |
| m3616 | FP16 | 13.1 | 72.0 ms | 264 MB | 353 MB | 1018 MB |
| vda1 | FP16 | 49.9 | 17.2 ms | 184 MB | 273 MB | 913 MB |
| vda1 | FP32 | 19.9 | 47.0 ms | 302 MB | 391 MB | 877 MB |
| vda | FP32 | 14.0 | 62.2 ms | 860 MB (208 MB of it frame memory) | 1177 MB | 1061 MB |

## Reading

- **vda1 is the best trade-off measured.** On the 3 m AirSim set at margin x1.5 it agrees with true depth on
  78 % of frames with 2.1 % unsafe, against 70 % / 6.3 % for dav2. Depth error is about half of dav2's
  (AbsRel 0.86 vs 1.95 on AirSim 3 m, 0.29 vs 0.60 on the TartanAir flights). Cost: 19 % slower
  (49.9 vs 61.7 FPS), +50 MB GPU memory, +12 MB engine.
- **Metric3D at 616 x 812** has the lowest AbsRel on AirSim but its commands are poor: it reads too near on
  open streets (over-cautious) and misses obstacles on TartanAir (32 % unsafe). It is also 4.7x slower than dav2.
- **Streaming vda scored worse than vda1**, which is not what upstream reports. Our streaming engine matches a CPU
  run of the exported graph frame by frame, so the wrapper follows the graph; whether the export caches the same
  tensors as upstream is not yet checked against upstream PyTorch (ISSUE #35). Treat this result as unconfirmed.
- On the fence run the drone flies over a fence lower than the camera; the "true" command comes from the depth
  advisor, so some "unsafe" frames there may not be real dangers.

Per-run reports: `outputs/compare/<key>_<run>.md` (git-ignored).
