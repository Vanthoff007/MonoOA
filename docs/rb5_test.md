# Running the models on the Qualcomm RB5 (SNPE)

Steps to convert YOLOX-Nano and the default depth model (Metric Video Depth Anything Small, one
frame at a time) and check them on an RB5 (QRB5165, Ubuntu 20.04, 8 GB memory).

Status on 2026-12-25: conversion and the laptop CPU check are done. **Nothing has run on the RB5
yet**, so the board steps are untested there and there are no RB5 speed or accuracy numbers.

## 1. Set up Qualcomm's SDK (laptop)

Tested with SNPE / QAIRT 2.50.0.260828 on Ubuntu 24.04 with Python 3.12. The SDK is closed
software under Qualcomm's licence: get it from [Qualcomm](https://softwarecenter.qualcomm.com),
keep it outside this repo, and never commit its files. The zip is 2.6 GB (6.4 GB if fully
unpacked). Use a separate Python environment, because the SDK pins older packages:

```bash
export SDK=<unpacked SDK>/qairt/2.50.0.260828
uv venv <sdk env> --python 3.12
uv pip install --python <sdk env>/bin/python numpy==1.26.4 onnx==1.19.1 onnxruntime==1.23.2 \
  onnxsim==0.6.2 absl-py==2.1.0 aenum==3.1.15 attrs==23.2.0 decorator==4.4.2 joblib==1.4.0 \
  jsonschema==4.19.0 lxml==5.2.1 mako==1.2.0 packaging==24.0 pandas==2.3.3 pillow==10.2.0 \
  psutil==6.1.1 pydantic==2.8.2 pyyaml==6.0.3 rich==13.9.4 safetensors==0.4.3 scipy==1.15.3 \
  six==1.16.0 tabulate==0.9.0 typing-extensions==4.14.0 opencv-python==4.8.1.78 setuptools
```

## 2. Prepare the models and the test set (project environment)

Needs the ONNX files from `export_onnx.py` and `export_vda.py` (see README).

```bash
.venv/bin/python code/realtime/prepare_snpe.py --models yolox vda1 --check
.venv/bin/python code/realtime/snpe_test.py make --frames <folder of PNG frames>
```

`prepare_snpe.py` fixes all shapes and removes two operations the RB5's GPU does not support
(`If` and `Mod`). `snpe_test.py make` writes five input frames, the expected outputs and
`run_board.sh` to `outputs/snpe_test/`.

## 3. Convert (a new terminal, SDK environment)

```bash
export PATH=<sdk env>/bin:$SDK/bin/x86_64-linux-clang:$PATH
export PYTHONPATH=$SDK/lib/python LD_LIBRARY_PATH=$SDK/lib/x86_64-linux-clang
snpe-onnx-to-dlc -i models/snpe/yolox_nano_416.onnx -o models/snpe/yolox.dlc
snpe-onnx-to-dlc -i models/snpe/vda_vits_metric_392x518_single.onnx -o models/snpe/vda1.dlc
```

## 4. Run on the RB5

Copy these into one folder on the board:

- `inputs/`, `yolox.txt`, `vda1.txt` and `run_board.sh` from `outputs/snpe_test/`
- `yolox.dlc` and `vda1.dlc` from `models/snpe/`
- in `bin/`: `snpe-net-run` and `snpe-platform-validator` from `$SDK/bin/aarch64-ubuntu-gcc9.4/`
- in `lib/`, from `$SDK/lib/aarch64-ubuntu-gcc9.4/`: `libSNPE.so`, `libQairtGpu.so`,
  `libQairtGpuBackendExtensions.so`, `libQnnGpu.so`, `libQnnGpuNetRunExtensions.so`,
  `libQnnGpuProfilingReader.so`, `libQnnSystem.so`, `libSnpeDspV66Stub.so`,
  `libPlatformValidatorShared.so` (chosen by name; the board may need fewer or more)

Then, in that folder on the board (the number is seconds per speed run, default 20):

```bash
sh run_board.sh 20
```

It runs each model on the GPU in two modes (`default`: 32-bit maths with 16-bit storage;
`float16`: 16-bit maths and storage), once for accuracy and once for speed. There is no CPU
fallback: a model the GPU cannot run is reported as FAILED, with the reason in its `log.txt`.

## 5. Compare (laptop)

Copy `results/` and `speed/` back, then:

```bash
.venv/bin/python code/realtime/snpe_test.py check --results <copied results folder>
snpe-diagview --input_log <copied speed folder>/vda1_gpu_float16/SNPEDiag_0.log   # SDK terminal
```

## Laptop CPU result (2026-12-25)

Converted models against the original ONNX, five AirSim frames from one flight:

| Model | Converted size | Difference from the original | SNPE's memory estimate |
|---|---|---|---|
| YOLOX-Nano | 4.0 MB | 4 of 4 boxes match | 74 MiB |
| Depth | 116.0 MB | AbsRel 0.00075 mean, 0.00089 worst | 916 MiB |

The memory figures are the SDK's own estimates, not measurements. Laptop results say nothing
about RB5 speed.
