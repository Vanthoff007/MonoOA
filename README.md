# MonoOA: monocular obstacle avoidance

Detect obstacles in an image, estimate depth from the same image, and report a distance for
each object. The target is small, low-power hardware (Qualcomm RB5 on a UAV).

This is early boilerplate: one image in, objects with distances out.

## Layout

    docs/architecture.md    how each model is built (PDF: docs/architecture.pdf)
    docs/datasets.md        test datasets, sizes, licences
    docs/rb5_test.md        convert the models with SNPE and test them on the RB5
    code/main.py            run on one image
    code/obstacle/          pipeline stages (detector, segmenter, depth, distance)
    code/configs/           YAML settings
    code/realtime/          video pipeline: ONNX export, TensorRT engines, benchmark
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

## Run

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

YOLOX-Nano + Metric Video Depth Anything Small (one frame at a time, `--depth-model vda1`, the
default since 2026-12-22; `--depth-model dav2` for Depth Anything V2 Small, 24% faster but more
unsafe commands, see `docs/depth_comparison.md`) on video, both as TensorRT FP16 engines
running at the same time on separate CUDA streams; distance per object from the inner box.
Needs an NVIDIA GPU and the TensorRT lines in `requirements.txt`.

    # 1. export static-shape ONNX (runs the upstream model code once)
    .venv/bin/python code/realtime/export_onnx.py
    .venv/bin/python code/realtime/export_vda.py
    # 2. PyTorch FP32 reference on 50 frames, for the accuracy check
    .venv/bin/python code/realtime/make_reference.py --video <path to video>
    # 3. build TensorRT engines (tied to this GPU and TensorRT version)
    .venv/bin/python code/realtime/build_engines.py
    # 4. compare engines with the FP32 reference (YOLOX and Depth Anything V2; the Video Depth
    #    Anything engine was checked against a CPU run of its ONNX file, ISSUE #35)
    .venv/bin/python code/realtime/check_engines.py
    # 5. run and benchmark on a video
    .venv/bin/python code/realtime/run_video.py --video <path to video> [--depth-size 392] [--save out.mp4]

The ONNX files use opset 17 and no custom ops so the same files can be converted for
the Qualcomm RB5.

## Qualcomm RB5 (SNPE)

Both models run on the RB5's GPU with SNPE 2.50 (2026-12-26). YOLOX-Nano takes about 17 ms per
frame; the depth model takes about 0.9 s and slows down as the board heats up, so the pair is not real
time there yet. `code/realtime/prepare_snpe.py` prepares the
ONNX files, and `code/realtime/snpe_test.py` makes a test set and compares the board's outputs.
All steps: `docs/rb5_test.md`. Qualcomm's SDK is closed software and is not included.

## Forward-view demo (drone commands)

`run_video.py --advise` reads a forward-facing video and prints one command per frame in the
top-left corner (FORWARD, SLOW, LEFT, RIGHT, UP or STOP), with detections on the left and the
depth map with per-sector distances on the right. It is advice only; nothing is sent to a drone.

```bash
.venv/bin/python code/realtime/run_video.py --video <forward video> --advise --save outputs/realtime/demo.mp4 --log outputs/realtime/commands.csv
```

The ground (road, grass) is found by fitting a plane to the depth and is not counted as an
obstacle; it is tinted green in the depth view. Thresholds are under `advisor:` and `ground:` in
`code/configs/default.yaml`. To score the commands against true depth (TartanAir `.npy` or AirSim
`.pfm`, or compressed `.npz`), run `code/realtime/check_advisor.py --images <frames> --depth <true depth>`. To record a
test video in AirSim, see `docs/airsim_recording.md` (written to be used on its own, outside
this repo). For a handed-over AirSim run folder (`images/` with `.png` colour and `.pfm` depth):

```bash
.venv/bin/python code/tools/airsim_run.py <run>          # links colour/ and depth/, writes <run>/run.mp4
.venv/bin/python code/realtime/run_video.py --video <run>/run.mp4 --advise --save outputs/airsim/run_demo.mp4 --log outputs/airsim/run_commands.csv
.venv/bin/python code/realtime/check_advisor.py --images <run>/colour --depth <run>/depth --out outputs/airsim/run_check.md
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
.venv/bin/python code/realtime/check_advisor.py --images data/tartanair/sample10/img --depth data/tartanair/sample10/dep --out outputs/tartanair/all_check.md
.venv/bin/python code/realtime/bench.py --video <video> --repeats 5 --out outputs/realtime/bench.md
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

Trained weights follow the training data's licence, not this repo's MIT licence.

## Tests

    .venv/bin/python -m pytest -q code/tests

## Licence

The code in this repository is under the MIT licence (see `LICENSE`).
Model weights, upstream code and datasets are not included and keep their own licences:
see `models/README.md`, `third_party/README.md` and `docs/datasets.md`.
In particular, Depth Anything V2 ViT-B weights are CC BY-NC 4.0 (non-commercial), and many
COCO images are under non-commercial Flickr licences.
