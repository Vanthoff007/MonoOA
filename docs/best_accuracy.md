# Best accuracy on a laptop GPU

Question: how good can the results get when a GPU is available? Tested 2026-12-27 on an NVIDIA RTX A500 Laptop GPU
(4 GB). Only models with a licence that allows public use were tested. The scripts are not in the repository.

**Short answer:** RF-DETR Large (896x896) with Video Depth Anything Small gives the best overall result: 19 frames per second,
268 MB of GPU memory. A better detector helps a lot. A depth model about 12 times bigger does not clearly improve the
drone's commands. Using the flight height as a ruler improves distances more than a bigger depth model does.

## Detectors

Same test as `rb5_ablation.md`: 200 COCO photos and 141 AirSim frames with a person. TensorRT 16-bit where a pair below
uses the model, PyTorch 16-bit otherwise. Precision and recall at a score of 0.35.

| Model | Person AP50 | Precision / recall | Found 0-10 m | Found 10-20 m | Found 20-45 m | False boxes (AirSim) |
|---|---|---|---|---|---|---|
| YOLOX-Tiny 416 (default) | 68.8 | 87 / 60% | 8/12 | 12/23 | 1/60 | 6 |
| RF-DETR Nano 384 | 80.2 | 79 / 74% | 8/12 | 21/23 | 11/60 | 8 |
| RF-DETR Nano 640 | 85.0 | 82 / 78% | 9/12 | 22/23 | 37/60 | 6 |
| RF-DETR Medium 576 | 86.5 | 80 / 80% | 9/12 | 23/23 | 36/60 | 5 |
| RF-DETR Medium 768 | 89.7 | 81 / 84% | 9/12 | 23/23 | 44/60 | 6 |
| RF-DETR Large 704 | 88.5 | 81 / 83% | 9/12 | 23/23 | 42/60 | 6 |
| **RF-DETR Large 896** | **90.4** | 81 / 86% | 9/12 | 23/23 | 43/60 | 6 |
| RF-DETR Large 1024 | 90.2 | 79 / 86% | 9/12 | 23/23 | 44/60 | 6 |

All RF-DETR models have 30 to 35 M parameters (YOLOX-Tiny: 5 M). Precision is a little lower than YOLOX-Tiny's.

## Depth: distance error between 1 and 20 m

Median over the AirSim frames. "With height" rescales the depth with the known flight height (2.7 m), as the default
MiDaS mode already does; frames where no ground is found are left out.

| Model | As it comes: older flights / round 3 | With height: older flights / round 3 |
|---|---|---|
| Video Depth Anything Small, single frame (`vda1`) | 62% / 70% (reads too far) | 8% / 8% |
| Depth Anything 3 Metric Large, 518x686 | 48% / 46% (reads too near) | 8% / 7% |

Depth Anything 3 also reads about 0.65 (outdoor) and 0.69 (indoor) of the true distance on 194 real DIODE photos,
with the official focal length formula. Number format, resizing and colour order were ruled out as causes, and other
users report short distances too, but a mistake on our side is not fully excluded. The height step removes the error.

## Full pairs: from picture to command

756 AirSim frames: 276 from the older flights, 480 from round 3. "Same" = same command as with true depth. "Unsafe" =
says go when the way is blocked. "Too careful" = says blocked when the way is free. Times include preparation, both
models and the command, not reading the picture.

| Detector + depth | Older flights: same / unsafe / too careful | Round 3: same / unsafe / too careful | Time | FPS | GPU memory |
|---|---|---|---|---|---|
| YOLOX-Tiny + MiDaS Small (default) | 70.3 / 3.6 / 7.2% | 69.2 / 2.5 / 3.5% | 6.4 ms | 156 | 102 MB |
| YOLOX-Tiny + `vda1` | 77.9 / 1.8 / 5.8% | 83.3 / 0.4 / 0.6% | 21.4 ms | 47 | 186 MB |
| RF-DETR Medium 576 + `vda1` | 77.9 / 1.8 / 5.8% | 83.3 / 0.4 / 0.6% | 32.8 ms | 30 | 238 MB |
| **RF-DETR Large 896 + `vda1`** | 77.9 / 1.8 / 5.8% | 83.3 / 0.4 / 0.6% | 51.4 ms | 19 | 268 MB |
| RF-DETR Medium 576 + Depth Anything 3 | 73.6 / 1.4 / 6.9% | 85.6 / 0.6 / 2.3% | 193.4 ms | 5 | 1100 MB |
| RF-DETR Large 896 + Depth Anything 3 | 73.6 / 1.4 / 6.9% | 85.6 / 0.6 / 2.3% | 214.1 ms | 5 | 1130 MB |

Safety margins: 1.5 for MiDaS and `vda1` (project default), 1.0 with height for Depth Anything 3. Margins from 1.0 to
1.6 were tried for every depth model, picked on one set of flights and scored on the other.

Averaging `vda1` and Depth Anything 3 (PyTorch) gave the same command in 82.6% and 85.4% of frames, with 1.8% and 1.5%
unsafe. That is more unsafe commands on round 3 than `vda1` alone, for both models' cost, so it was not taken further.

## Limits

- Commands are scored from depth only, so the detector does not change them in this table. Its effect is in the first table.
- The 1.5 margin of `vda1` was chosen earlier on some of these flights, which may favour it.
- Few frames have a person close by (12 under 10 m), and most wrong commands are SLOW against FORWARD near the limit.
- Simulated flights only, with an exact flight height. A barometer drifts.

## Models

| Model | Licence | Source |
|---|---|---|
| RF-DETR Nano, Medium, Large | Apache-2.0 | Roboflow, package `rfdetr` 1.14.1 |
| Depth Anything 3 Metric Large (334 M parameters) | Apache-2.0 | Hugging Face `depth-anything/DA3METRIC-LARGE` |

Left out for their licence: MoGe-2, Video Depth Anything Base and Large metric (non-commercial), Depth Pro (research
licence), RF-DETR XL and 2XL (Roboflow's own licence).
