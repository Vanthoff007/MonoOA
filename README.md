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

## Tests

    .venv/bin/python -m pytest -q code/tests

## Licence

The code in this repository is under the MIT licence (see `LICENSE`).
Model weights, upstream code and datasets are not included and keep their own licences:
see `models/README.md`, `third_party/README.md` and `docs/datasets.md`.
In particular, Depth Anything V2 ViT-B weights are CC BY-NC 4.0 (non-commercial), and many
COCO images are under non-commercial Flickr licences.
