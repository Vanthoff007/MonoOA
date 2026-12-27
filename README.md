# MonoOA: monocular obstacle avoidance

MonoOA helps a small drone avoid obstacles with **one ordinary camera**: no lidar, no stereo pair. For every frame it
finds objects, estimates how far away everything is, removes the ground, and suggests one command: FORWARD, SLOW,
LEFT, RIGHT, UP or STOP.

It is built for small, low-power hardware first. The default models hold 10 frames per second on a Qualcomm RB5 board.
A second mode uses larger models on a computer with a good NVIDIA GPU.

**Status: research prototype.** It runs on recorded video and simulated flights. It only gives advice: nothing is sent
to a drone, and it has not been tested in real flight. Do not rely on it for safety.

## Architecture

```mermaid
flowchart LR
    CAM["Camera frame<br/>(recorded video)"] --> DET["Detector<br/>YOLOX-Tiny"]
    CAM --> DEP["Depth model<br/>MiDaS v2.1 Small"]
    TEL["Flight height, pitch<br/>(typed in or file)"] --> MET["Metres and<br/>ground removal"]
    DEP --> MET
    DET -->|"boxes"| DIST["Distance<br/>per object"]
    MET --> DIST
    DET -->|"people"| ADV["Advisor<br/>3 x 3 grid,<br/>hold filter"]
    MET --> ADV
    ADV --> CMD["FORWARD, SLOW,<br/>LEFT, RIGHT,<br/>UP or STOP"]
    CMD -.-> FC["Flight controller<br/>(not built yet)"]
    classDef todo stroke-dasharray: 5 5
    class FC todo
```

The diagram shows the default mode. The dashed box is not built yet, and neither are
live camera and height input. The two models run at the same time. If the height
is missing or no ground is found in this mode, the command is STOP.

The detector knows the 80 COCO classes, such as people and cars, but not trees or buildings. Those are avoided through
the depth map only.

| | Edge mode (default) | GPU mode (`--mode gpu`) |
|---|---|---|
| Detector | YOLOX-Tiny, 416 x 416 | RF-DETR Large, 896 x 896 |
| Depth | MiDaS v2.1 Small, 256 x 256 | Video Depth Anything Small (metric), 392 x 518 |
| Metres come from | the flight height | the depth model itself, no height needed |
| Speed on an RTX A500 laptop GPU | 171 FPS | 19 FPS |
| GPU memory / process memory there | 102 / 829 MB | 268 / 900 MB |
| Person detection (AP50, 200 COCO photos) | 68.8 | 90.4 |
| Speed on the RB5 | 10 FPS | not meant for it |

On the RB5 the default pair held 10 FPS for 15 minutes, with about 84 ms from frame to command. Heat is the limit there.
Each model is explained in `docs/architecture.md`; the measurements are in `docs/rb5_ablation.md` and
`docs/best_accuracy.md`.

## Tech stack

| Part | What is used |
|---|---|
| Languages | Python 3.12 (laptop, tools, tests), C++14 (RB5 program) |
| Models | YOLOX, MiDaS, RF-DETR, Video Depth Anything; MobileSAM in the single-image tool |
| Laptop inference | NVIDIA TensorRT 11.5, 16-bit, called directly without PyTorch |
| Board inference | Qualcomm SNPE 2.50: depth on the GPU (16-bit), detector on the DSP (8-bit) |
| Model exchange | PyTorch 2.15 to ONNX (opset 17), then TensorRT or SNPE |
| Image and maths | OpenCV, NumPy; the RB5 program uses only the C++ standard library and SNPE |
| Hardware used | Qualcomm RB5 (QRB5165, 8 GB), NVIDIA RTX A500 laptop GPU (4 GB) |
| Test data | AirSim, TartanAir, DIODE, COCO (`docs/datasets.md`) |
| Environment and tests | uv, pytest |

## Not built yet

- Live camera capture. The programs read recorded frames.
- Live height from the barometer and live pitch. The camera is assumed fixed to the drone, so pitch is needed for every frame.
- The link to a flight controller.
- Tests on real flights and longer runs with the drone's own cooling.

Known problems and open questions are in `ISSUE.md`, the full feature list in `FEATURES.md`.

## Layout

    docs/architecture.md    the pipeline and how each model is built (PDF: docs/architecture.pdf)
    docs/datasets.md        test datasets, sizes, licences
    docs/rb5_test.md        convert the models with SNPE and test them on the RB5
    docs/best_accuracy.md   what a laptop GPU can reach with stronger models
    code/main.py            run on one image
    code/obstacle/          pipeline stages (detector, segmenter, depth, distance)
    code/configs/           YAML settings
    code/realtime/          video pipeline: ONNX export, TensorRT engines, benchmark
    code/rb5/               the same pipeline in C++ for the RB5 (SNPE)
    code/evaluation/        ablation: speed, memory, depth and AP scoring
    code/tools/             helpers (Markdown to PDF)
    code/tests/             unit tests (no model weights needed)
    models/                 weights (not committed), see models/README.md
    third_party/            upstream model code (not committed), see third_party/README.md
    data/                   datasets (not committed)

## Setup

    git clone https://github.com/Vanthoff007/MonoOA.git && cd MonoOA
    uv venv .venv --python 3.12
    uv pip install -p .venv torch==2.15.0 torchvision --index-url https://download.pytorch.org/whl/cpu
    uv pip install -p .venv -r requirements.txt

Python environments are managed with [uv](https://docs.astral.sh/uv/). To get exactly the versions
the laptop numbers were measured with (TensorRT 11.5, CPU PyTorch 2.15), use the lock file instead:

    uv venv .venv --python 3.12
    uv pip sync -p .venv requirements-lock.txt

After adding a package with `uv pip install -p .venv ...`, add it to `requirements.txt` and
refresh the lock with `uv pip freeze -p .venv` (header lines kept).

Then fetch the weights (models/README.md) and the upstream repos (third_party/README.md).

## Run on a single image

This is the first, CPU-only version: YOLOX-Nano, MobileSAM and a depth model on one picture, objects with distances out.
For video and commands see "Real-time video pipeline" below.

    .venv/bin/python code/main.py --image data/diode/val/outdoor/<...>.png --out outputs/
    .venv/bin/python code/main.py --image <img> --depth midas      # relative depth, no metres
    .venv/bin/python code/main.py --image <img> --no-segment       # boxes only, faster

## How the distance is computed

For each detected object the pipeline takes the depth pixels inside its MobileSAM mask
(or the inner part of its box when segmentation is off) and reports a low percentile
(default 10th) of the metric depth: an estimate of the nearest surface of that object.
MiDaS gives relative inverse depth only, so its numbers are not metres.

## Ablation

    .venv/bin/python code/evaluation/run_ablation.py --quick   # smoke test
    .venv/bin/python code/evaluation/run_ablation.py           # full run, writes outputs/ablation/report.md

Fair depth check (Depth Anything V2 re-scaled per image like MiDaS, boxes only, about 15 min on a laptop CPU):

    .venv/bin/python code/evaluation/eval_diode.py --depths dav2_vits midas --no-masks --tag fair
    .venv/bin/python code/evaluation/report.py

## Real-time video pipeline (NVIDIA GPU, TensorRT)

YOLOX-Tiny + MiDaS v2.1 Small (the default since 2026-12-26, because it is the pair that holds
10 FPS on the RB5) on video, both as TensorRT FP16 engines
running at the same time on separate CUDA streams; distance per object from the inner box.
Needs an NVIDIA GPU and the TensorRT lines in `requirements.txt`.

MiDaS gives no metres of its own. They come from the flight height: a plane at that height is fitted
to the ground in the lower part of the picture. So the default needs `--height <metres>` or
`--telemetry <csv>` (columns `height_m` and optionally `pitch_down_deg`, one row per frame), fairly
flat ground in view, and a camera that is level or whose tilt is known. When the height is missing or
no ground is found the command is STOP. The old default needs none of this and is more accurate, but
is far too slow for the RB5: `--depth-model vda1 --detector yolox`. Numbers: `docs/rb5_ablation.md`.

    # 1. export static-shape ONNX (runs the upstream model code once)
    .venv/bin/python code/realtime/export_onnx.py
    .venv/bin/python code/realtime/export_vda.py
    # 2. PyTorch FP32 reference on 50 frames, for the accuracy check
    .venv/bin/python code/realtime/make_reference.py --video <path to video>
    # 3. build TensorRT engines (tied to this GPU and TensorRT version)
    .venv/bin/python code/realtime/build_engines.py
    # 4. compare engines with the FP32 reference (YOLOX-Nano and Depth Anything V2; the Video Depth
    #    Anything engine was checked against a CPU run of its ONNX file, ISSUE #35)
    .venv/bin/python code/realtime/check_engines.py
    # 5. run and benchmark on a video
    .venv/bin/python code/realtime/run_video.py --video <path to video> --height 2.7 [--save out.mp4]

The ONNX files use opset 17 and no custom ops so the same files can be converted for
the Qualcomm RB5.

### GPU mode (more accurate, needs a good GPU)

`--mode gpu` runs RF-DETR Large (896 x 896) + Video Depth Anything Small instead. It finds far more people
(AP50 90.4 against 68.8) and needs no flight height, but is about 9 times slower: 19 FPS against 171 FPS on an
NVIDIA RTX A500 laptop GPU, with 268 MB of GPU memory against 102 MB. The default stays `--mode edge`; this mode
is not meant for the RB5. Numbers: `docs/best_accuracy.md`.

    # RF-DETR is exported once, in its own environment; running it needs no new library
    uv venv outputs/rfdetr_env
    uv pip install -p outputs/rfdetr_env "rfdetr[onnx]==1.14.1"
    outputs/rfdetr_env/bin/python code/realtime/export_rfdetr.py
    .venv/bin/python code/realtime/export_vda.py
    .venv/bin/python code/realtime/build_engines.py --names rfdetr_large_896.onnx
    .venv/bin/python code/realtime/run_video.py --video <path to video> --mode gpu [--advise] [--save out.mp4]

## Qualcomm RB5 (SNPE)

`code/rb5/` is the whole pipeline in C++: MiDaS Small on the GPU (16-bit), YOLOX-Tiny on the DSP (8-bit), then
metres from the flight height and one command per frame. It holds 10 frames per second on the board (2026-12-26).
It reads recorded frames only: no camera capture and no link to a flight controller yet. The board gets hot, so
runs stop at 85 C.

`code/realtime/prepare_snpe.py` and `prepare_dsp.py` prepare the models, `prepare_rb5.py` writes
the settings and test frames for the board.
Steps: `docs/rb5_test.md`. Results and limits: `docs/rb5_ablation.md`. Qualcomm's SDK is closed software and is
not included.

## Forward-view demo (drone commands)

`run_video.py --advise` reads a forward-facing video and prints one command per frame in the
top-left corner (FORWARD, SLOW, LEFT, RIGHT, UP or STOP), with detections on the left and the
depth map with per-sector distances on the right. It is advice only; nothing is sent to a drone.

```bash
.venv/bin/python code/realtime/run_video.py --video <forward video> --height 2.7 --advise --save outputs/realtime/demo.mp4 --log outputs/realtime/commands.csv
```

The ground (road, grass) is found by fitting a plane to the depth and is not counted as an
obstacle; it is tinted green in the depth view. Thresholds are under `advisor:` and `ground:` in
`code/configs/default.yaml`. To score the commands against true depth (TartanAir `.npy` or AirSim
`.pfm`, or compressed `.npz`), run `code/realtime/check_advisor.py --images <frames> --depth <true depth> --height <metres>`. To record a
test video in AirSim, see `docs/airsim_recording.md` (written to be used on its own, outside
this repo). For a handed-over AirSim run folder (`images/` with `.png` colour and `.pfm` depth):

```bash
.venv/bin/python code/tools/airsim_run.py <run>          # links colour/ and depth/, writes <run>/run.mp4
.venv/bin/python code/realtime/run_video.py --video <run>/run.mp4 --height 2.7 --advise --save outputs/airsim/run_demo.mp4 --log outputs/airsim/run_commands.csv
.venv/bin/python code/realtime/check_advisor.py --images <run>/colour --depth <run>/depth --height 2.7 --out outputs/airsim/run_check.md
```

To save disk space, true-depth files can be replaced with lossless `.npz` copies (about 5x to 8x
smaller for TartanAir and AirSim). Each copy is checked bit for bit before its original is deleted:

```bash
.venv/bin/python code/tools/compress_depth.py data/airsim3m data/tartanair
```

### Other depth models (being tested)

Results for all depth options, with speed and memory: `docs/depth_comparison.md`.

#### Metric3D v2 ViT-S

Metric3D (BSD-2-Clause, 150 MB weights) predicts depth for a camera with a 1000 px focal length;
the pipeline rescales it with the real focal length (`ground.hfov_deg`, 90 deg here). Export and
build once (the export runs upstream model code, on the CPU; no mmcv needed):

```bash
.venv/bin/python code/realtime/export_metric3d.py
.venv/bin/python code/realtime/build_engines.py --names metric3d_vits_420x560.onnx metric3d_vits_336x448.onnx
```

Then add `--depth-model metric3d` (optionally `--depth-size 448` or `616`; build
`metric3d_vits_616x812.onnx` after `export_metric3d.py --sizes 616`) to `run_video.py` or
`check_advisor.py`.

#### Metric Video Depth Anything Small

Apache-2.0, 116 MB weights in `models/video_depth_anything/` (checksum in `models/SHA256SUMS`),
code pinned in `third_party/Video-Depth-Anything`. The export needs `einops` (in
`requirements.txt`). It writes a one-frame graph and a streaming graph with 31 frames of memory:

```bash
.venv/bin/python code/realtime/export_vda.py
.venv/bin/python code/realtime/build_engines.py --names vda_vits_metric_392x518_single.onnx
.venv/bin/python code/realtime/build_engines.py --fp32 --names vda_vits_metric_392x518_single.onnx vda_vits_metric_392x518_stream.onnx
```

Use `--depth-model vda1` (one frame, FP16), or `--depth-model vda` with `--depth-precision fp32`
for `run_video.py` (`--precision fp32` for `check_advisor.py`): the streaming engine builds in FP32
only for now (ISSUE #35).

### Repeatable tests

Commands are deterministic: the same video and config give byte-identical command logs. Speed is
not (power source, CPU governor, GPU clock and temperature change it), so benchmark with repeats
and keep the machine state with the result:

```bash
.venv/bin/python code/tools/tartanair_sample.py data/tartanair/extracted/neighborhood/Easy data/tartanair/sample10
.venv/bin/python code/realtime/check_advisor.py --depth-model vda1 --images data/tartanair/sample10/img --depth data/tartanair/sample10/dep --out outputs/tartanair/all_check.md
.venv/bin/python code/realtime/bench.py --video <video> --height 2.7 --repeats 5 --out outputs/realtime/bench.md
```

For the fairest speed numbers: laptop on mains power, CPU governor `performance`, nothing else
using the GPU, and compare only reports from the same engine files (their SHA-256 is in the report).

## Top-down detector (person, tree, building)

YOLOX-Nano trained on COCO finds almost nothing in straight-down drone video. `code/aerial/` builds a
3-class training set from top-down sources and fine-tunes YOLOX with the upstream trainer.

1. Get the data (not in this repo): VisDrone2019-DET train and val (github.com/VisDrone/VisDrone-Dataset,
   1.44 GB + 0.07 GB) and the Semantic Drone Dataset (TU Graz, application form). Both are for
   non-commercial use; check their terms before sharing anything trained on them.
2. Pick frames from your own flights to label (one per second by default), label them in a tool
   such as CVAT and export COCO json:
   `python code/aerial/sample_frames.py <video> --out <frames folder>`
3. Build the set: `python code/aerial/build_dataset.py --out <data>/aerial --visdrone-train ... --visdrone-val ... --sdd-images ... --sdd-labels ... --sdd-class-dict ... --own-coco ... --own-images ...`
   (each source is optional; settings in `code/configs/aerial.yaml`).
4. Train (needs a CUDA build of PyTorch):
   `AERIAL_DATA_DIR=<data>/aerial python third_party/YOLOX/tools/train.py -f code/aerial/yolox_aerial.py -d 1 -b 16 --fp16 -c models/yolox/yolox_nano.pth`

Trained weights follow the training data's licence, not this repo's Apache-2.0 licence.

## Tests

    .venv/bin/python -m pytest -q code/tests

## Licence

The code in this repository is under the Apache License 2.0 (see `LICENSE`).
Model weights, upstream code and datasets are not included and keep their own licences:
see `models/README.md`, `third_party/README.md` and `docs/datasets.md`.
In particular, Depth Anything V2 ViT-B weights are CC BY-NC 4.0 (non-commercial), and many
COCO images are under non-commercial Flickr licences.
