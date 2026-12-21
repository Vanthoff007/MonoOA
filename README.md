# MonoOA: monocular obstacle avoidance

Detect obstacles in an image, estimate depth from the same image, and report a distance for
each object. The target is small, low-power hardware (Qualcomm RB5 on a UAV).

This is early boilerplate: one image in, objects with distances out.

## Layout

    docs/architecture.md    how each model is built (PDF: docs/architecture.pdf)
    docs/datasets.md        test datasets, sizes, licences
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

YOLOX-Nano + Depth Anything V2 Small (metric) on video, both as TensorRT FP16 engines
running at the same time on separate CUDA streams; distance per object from the inner box.
Needs an NVIDIA GPU and the TensorRT lines in `requirements.txt`.

    # 1. export static-shape ONNX (runs the upstream model code once)
    .venv/bin/python code/realtime/export_onnx.py
    # 2. PyTorch FP32 reference on 50 frames, for the accuracy check
    .venv/bin/python code/realtime/make_reference.py --video <path to video>
    # 3. build TensorRT engines (tied to this GPU and TensorRT version)
    .venv/bin/python code/realtime/build_engines.py
    # 4. compare engines with the FP32 reference
    .venv/bin/python code/realtime/check_engines.py
    # 5. run and benchmark on a video
    .venv/bin/python code/realtime/run_video.py --video <path to video> [--depth-size 392] [--save out.mp4]

The ONNX files use opset 17 and no custom ops so the same files can later be converted for
the Qualcomm RB5 with SNPE / QNN.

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
`.pfm`), run `code/realtime/check_advisor.py --images <frames> --depth <true depth>`. To record a
test video in AirSim, see `docs/airsim_recording.md` (written to be used on its own, outside
this repo). For a handed-over AirSim run folder (`images/` with `.png` colour and `.pfm` depth):

```bash
mkdir -p <run>/colour <run>/depth
mv <run>/images/img_front_center_0_*.png <run>/colour/ && mv <run>/images/img_front_center_1_*.pfm <run>/depth/
.venv/bin/python code/tools/frames_to_video.py <run>/colour <run>/run.mp4
.venv/bin/python code/realtime/run_video.py --video <run>/run.mp4 --advise --save outputs/airsim/run_demo.mp4 --log outputs/airsim/run_commands.csv
.venv/bin/python code/realtime/check_advisor.py --images <run>/colour --depth <run>/depth --out outputs/airsim/run_check.md
```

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
