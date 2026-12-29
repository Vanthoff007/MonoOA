# Running the models on the Qualcomm RB5 (SNPE)

Sections 1 to 5 test the old default models one at a time. To run the whole pipeline with the default
models (MiDaS Small and YOLOX-Tiny), do section 1 and then section 6.

Steps to convert YOLOX-Nano and the old default depth model (Metric Video Depth Anything Small, one
frame at a time) and check them on an RB5 (QRB5165, Ubuntu 20.04, 8 GB memory).

Status on 2026-12-26: both models run on the RB5's GPU. YOLOX-Nano takes about 17 ms per frame. The
depth model takes about 0.9 s, which is far too slow for real time. Results are at the end.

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

Needs the ONNX files from `export_onnx.py` and `export_vda.py` (see `usage.md`).

```bash
.venv/bin/python code/realtime/prepare_snpe.py --models yolox vda1 --check
.venv/bin/python code/realtime/snpe_test.py make --frames <folder of PNG frames>
```

`prepare_snpe.py` fixes all shapes, removes two operations the RB5's GPU does not support
(`If` and `Mod`) and writes fully connected layers as 1x1 convolutions, which made the depth model
about four times faster on that GPU. `snpe_test.py make` writes five input frames, the expected outputs and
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

- `inputs/`, all `.txt` files and `run_board.sh` from `outputs/snpe_test/`
- `yolox.dlc` and `vda1.dlc` from `models/snpe/`
- in `bin/`: `snpe-net-run` and `snpe-platform-validator` from `$SDK/bin/aarch64-ubuntu-gcc9.4/`
- in `lib/`, from `$SDK/lib/aarch64-ubuntu-gcc9.4/`: `libSNPE.so`, `libQairtGpu.so`,
  `libQairtGpuBackendExtensions.so`, `libQnnGpu.so`, `libQnnGpuNetRunExtensions.so`,
  `libQnnGpuProfilingReader.so`, `libQnnSystem.so`, `libSnpeDspV66Stub.so`,
  `libPlatformValidatorShared.so` (chosen by name; the board may need fewer or more)

Then, in that folder on the board (about 6 minutes):

```bash
sh run_board.sh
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

## 6. The whole pipeline (default models)

Laptop, project environment, then the SDK terminal from section 3:

```bash
.venv/bin/python code/realtime/prepare_snpe.py
```

```bash
# list.txt: paths of about 60 varied flight pictures, one per line; they set the 8-bit ranges
python code/realtime/prepare_dsp.py --frames <list.txt>
snpe-onnx-to-dlc -i models/midas/midas_v21_small_256.onnx -o models/snpe/midas.dlc
snpe-onnx-to-dlc -i models/snpe/yolox_tiny_416_dsp.onnx -o models/snpe/yolox_tiny_float.dlc \
  --quantization_overrides models/snpe/yolox_tiny_416_dsp.json
snpe-dlc-quant --input_dlc models/snpe/yolox_tiny_float.dlc --output_dlc models/snpe/yolox_tiny.dlc \
  --input_list models/snpe/yolox_tiny_416_calib/list.txt --use_per_channel_quantization --override_params
```

Settings and test frames (project environment):

```bash
.venv/bin/python code/realtime/prepare_rb5.py --out outputs/rb5_kit --frames <list.txt or video>
```

Copy these into one folder on the board: everything in `outputs/rb5_kit/`, the files in `code/rb5/`, `midas.dlc`,
`yolox_tiny.dlc`, `lib/` (section 4), `inc/` (the contents of `$SDK/include/SNPE`) and `dsp/` with
`libSnpeDspV66Skel.so` and `libQairtDspV66Skel.so` from `$SDK/lib/hexagon-v66/unsigned/`. There:

```bash
g++ -std=c++14 -O3 -march=armv8.2-a -Iinc main.cpp -o monooa_rb5 -Llib -lSNPE -lpthread
bash run_test.sh <name> <seconds> <ms per frame> <height_m or telemetry.csv> [stop at, 1/1000 C] [high|balanced|saver]
```

Building heats the chip above 90 C for a moment, and the heat stop then ends the run at once, so let it cool first.
The test repeats recorded frames. There is no camera capture and no link to a flight controller.

## RB5 result (2026-12-26)

SNPE 2.50 on the board, "high performance" profile. Speed is SNPE's own time per frame for the
model only (no camera, resizing, box decoding or drawing), over 3,000 YOLOX and 60 depth frames on
the GPU, and 100 and 15 on the CPU. Accuracy is against the original ONNX on five AirSim frames.

| Run | Median | Slowest 5% | Load time | Peak process memory | Of which GPU | Accuracy |
|---|---|---|---|---|---|---|
| YOLOX-Nano, GPU float16 | 16.8 ms | 17.6 ms | 1.5 s | 131 MiB | 53 MiB | 3 of 4 boxes |
| YOLOX-Nano, GPU default | 17.7 ms | 18.5 ms | 1.0 s | 112 MiB | 35 MiB | 3 of 4 boxes |
| YOLOX-Nano, CPU | 445 ms | 488 ms | 0.04 s | 76 MiB | none | 4 of 4 boxes |
| Depth, GPU float16 | 875 ms | 1,002 ms | 3.3 s | 708 MiB | 499 MiB | AbsRel 0.0062 |
| Depth, GPU default | 1,112 ms | 1,296 ms | 2.8 s | 419 MiB | 201 MiB | AbsRel 0.0074 |
| Depth, CPU | 3,033 ms | 3,263 ms | 0.2 s | 801 MiB | none | AbsRel 0.00075 |

An earlier, very short CPU run gave 266 ms and 1,703 ms, so CPU times vary a lot with conditions.

| Run | Length | GPU busy | GPU clock | GPU temperature | CPU load, 8 cores | Hottest sensor |
|---|---|---|---|---|---|---|
| YOLOX-Nano, GPU float16 | 110 s | 34% | 525 MHz | 77 to 83 °C | 12% | 97 °C |
| YOLOX-Nano, GPU default | 114 s | 35% | 525 MHz | 72 to 80 °C | 12% | 95 °C |
| YOLOX-Nano, CPU | 44 s | 0% | idle | 81 to 87 °C | 74% | 96 °C |
| Depth, GPU float16 | 58 s | 97% | 525 MHz | 70 to 95 °C | 5% | 95 °C |
| Depth, GPU default | 71 s | 97% | 525 falling to 400 MHz | 76 to 98 °C | 5% | 98 °C |
| Depth, CPU | 45 s | 0% | idle | 78 to 87 °C | 60% | 97 °C |
| Both, GPU float16 | 100 s | 98% | 525 falling to 305 MHz | 79 to 97 °C | 8% | 98 °C |

Both models at once (two processes, float16): depth slowed from 0.87 s to 1.84 s per frame as the GPU
heated up and lowered its clock. While depth was running, YOLOX-Nano took 1.34 s per frame instead of
17 ms, because it waits for the depth model to finish. Together they used 839 MiB.

Converting the fully connected layers to 1x1 convolutions took depth from 3.7 s to about 0.9 s per
frame, and fixed the `default` mode, which had returned one constant value. Over half of the time left
is attention (matrix products of two computed inputs).

Not measured: power (the board's battery sensors return nothing) and the DSP (needs 8-bit
models). Runs followed each other, so they did not start from a cool board.

## Laptop CPU result (2026-12-25)

Converted models against the original ONNX, five AirSim frames from one flight:

| Model | Converted size | Difference from the original | SNPE's memory estimate |
|---|---|---|---|
| YOLOX-Nano | 4.0 MB | 4 of 4 boxes match | 74 MiB |
| Depth | 116.0 MB | AbsRel 0.00075 mean, 0.00089 worst | 916 MiB |

The memory figures are the SDK's own estimates, not measurements. These are from before the 1x1
convolution change; the RB5's CPU gives the same depth accuracy after it.
