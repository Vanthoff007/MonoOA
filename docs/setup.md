# Setup

How to install MonoOA, get the models and run the tests. To run it, see `usage.md`.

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

Then fetch the weights (`models/README.md`) and the upstream repos (`third_party/README.md`).

The video pipeline also needs an NVIDIA GPU and engines built on your own machine: see "Real-time video pipeline" in
`usage.md`. For the Qualcomm RB5, see `rb5_test.md`.

## Tests

    .venv/bin/python -m pytest -q code/tests

## Repository layout

    docs/setup.md           install, tests and this layout
    docs/usage.md           every command: single image, video, evaluation, training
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
