# YOLOE-26n test (2026-12-22)

Question: does YOLOE-26n, given the names person, tree and building, detect those obstacles well enough on the forward-view AirSim flights to replace YOLOX-Nano, and what does it cost?

**Result: not adopted. The person chose to keep YOLOX-Nano (2026-12-22).** It is good on buildings and slightly better on people, costs almost no extra speed at the same input width, but misses most conifers, and its licences do not fit this project's permissive licence.

## Setup
- Ultralytics 8.4.253, weights `yoloe-26n-seg.pt`, names fixed before export. Tested in its own environment; nothing from it is in the main environment or in this repository.
- Exported to static ONNX (opset 17, standard ops only), then TensorRT FP16 with the project's own builder. Engine boxes match the original PyTorch model within about 2 pixels on 19 sample frames.
- Two inputs: 480 x 640 (native frame size) and 320 x 416 (same width as YOLOX-Nano).

## Nearest obstacle found, 9 flights at 2.6 to 2.7 m
354 frames where the nearest thing ahead is a tree or building 2 to 20 m away. "Nearest" comes from the true depth (centre third of the image, ground removed); frame ranges were checked by eye on sampled frames. Found = a box with the right name covers at least half of that surface.

| Confidence 0.25 | YOLOE 320 x 416 | YOLOE 480 x 640 | YOLOX-Nano |
|---|---|---|---|
| Buildings (231 frames) | 90% | 33% | 0% (no such class) |
| Trees (123 frames) | 25% | 0% | 0% (no such class) |
| of which conifer row (111) | 20% | 0% | 0% |
| All (354) | 67% | 21% | 0% |

- At 320 x 416, 2 to 10 m: 78%; 10 to 20 m: 40%. Lowering the confidence to 0.1 gives 100% of buildings and 52% of trees.
- The larger input is worse here. The original PyTorch model shows the same, so it is not an export fault.
- On every 10th frame, extra names (house, wall, fir tree, tree trunk, bush, skyscraper) or a 256 x 320 input did not fix trees: 42% at best at confidence 0.25.
- YOLOX-Nano puts some box with a wrong name (often "train" on a house) on 18% of these frames.
- No people appear in the frames looked at, so person boxes there count as false: 1.1% of all 2,187 frames for YOLOE 320 x 416, 2.8% for 480 x 640, 2.9% for YOLOX-Nano.

## People, COCO val2017
3,499 photos with width / height of at least 1.25. Person box AP: YOLOX-Nano 0.373, YOLOE 320 x 416 0.413, YOLOE 480 x 640 0.483. These are ground-level photos, not drone views.

## Cost on the development laptop (RTX A500, TensorRT FP16, detector alone, GPU otherwise idle)

| | YOLOX-Nano 416 x 416 | YOLOE 320 x 416 | YOLOE 480 x 640 |
|---|---|---|---|
| Time per frame, with pre- and post-processing | 3.1 ms | 2.9 ms | 4.6 ms |
| GPU memory | 50 MB | 52 MB | 96 MB |
| ONNX file (FP32) | 3.7 MB | 11.0 MB | 11.1 MB |
| Engine file (FP16) | 11.1 MB | 25.7 MB | 48.1 MB |

The YOLOE input has 23% fewer pixels than YOLOX's square one, which helps its speed. Not measured: full-pipeline FPS, and anything on the RB5 (conversion to QNN or SNPE was not tried).

## Licences
- Ultralytics code, its CLIP package and the YOLOE weights: AGPL-3.0 (package metadata and the licence of the repository that hosts the weights).
- Text encoder (MobileCLIP2-B, 254 MB, used only before export): Apple's model page lists `apple-amlr`, Apple's research licence. Check its terms before publishing anything made with it.
- MonoOA has a permissive licence (Apache-2.0), so shipping YOLOE would probably mean changing the project licence. This is a reading of the licences, not legal advice.

## Limits
Simulated scenes only, few distinct obstacles (one conifer row, one tree trunk, a few buildings), and neighbouring frames are nearly the same, so treat the percentages as rough.
