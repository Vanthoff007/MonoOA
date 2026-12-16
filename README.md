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

## Tests

    .venv/bin/python -m pytest -q code/tests

## Licence

The code in this repository is under the MIT licence (see `LICENSE`).
Model weights, upstream code and datasets are not included and keep their own licences:
see `models/README.md`, `third_party/README.md` and `docs/datasets.md`.
In particular, Depth Anything V2 ViT-B weights are CC BY-NC 4.0 (non-commercial), and many
COCO images are under non-commercial Flickr licences.
