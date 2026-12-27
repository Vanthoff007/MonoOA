# Architecture

This page explains the pipeline and the networks in it. Shapes, settings and parameter counts are read from the code,
the weight files and the exported ONNX models. Speeds are not repeated here: see `rb5_ablation.md` (board) and
`best_accuracy.md` (laptop GPU).

## The pipeline

```mermaid
flowchart TB
    F["Frame"] --> PD["Resize for the detector"] --> DET["Detector"]
    F --> PZ["Resize for the depth model"] --> DEP["Depth model"]
    DEP --> Q{"Does the model<br/>give metres?"}
    Q -->|"no: MiDaS (default)"| H["Fit the ground,<br/>scale with the flight height"]
    Q -->|"yes: Video Depth Anything"| G["Fit the ground plane"]
    T["Height, pitch"] --> H
    H --> D["Depth in metres<br/>+ ground mask"]
    G --> D
    DET --> B["Boxes after<br/>score filter and NMS"]
    B --> O["Distance per object"]
    D --> O
    D --> A["Advisor: 3 x 3 grid"]
    B -->|"people"| A
    A --> C["Hold filter"] --> CMD["Command"]
```

| Step | What it does | Laptop code | RB5 code |
|---|---|---|---|
| Detector and depth model | run at the same time, each on its own GPU stream (laptop) or chip part (RB5) | `run_video.py`, `trt_runtime.py` | `main.cpp` |
| Metres from height | MiDaS gives inverse depth with unknown scale and shift. The true inverse depth of flat ground is known from the flight height and the image row, so a straight line is fitted between the two (RANSAC, then least squares) | `height_scale.py` | `pipeline.hpp` |
| Ground removal | pixels less than 0.5 m above the ground are not obstacles. With a metric model a plane is fitted to the depth instead | `height_scale.py`, `ground.py` | `pipeline.hpp` (height method only) |
| Distance per object | a low percentile (10th) of the depth in the inner part of the box | `obstacle/distance.py` | `pipeline.hpp` |
| Advisor | the 5th percentile of the depth in each of 3 x 3 sectors. The centre is the flight path: closer than 20 m gives SLOW; closer than 10 m gives a clear side or UP, else STOP. A person in the path counts as blocking closer than 15 m. All limits are multiplied by a safety margin of 1.5 | `advisor.py` | `pipeline.hpp` |
| Hold filter | a new command must repeat for 3 frames; STOP acts at once | `advisor.py` | `pipeline.hpp` |

Files without a folder are in `code/realtime/` (laptop) and `code/rb5/` (board). All limits are in
`code/configs/default.yaml`. When no height is given or the ground fit fails in the default mode, there is no depth and
the command is STOP. Camera capture, live height and pitch, and the flight controller link are not built yet.

## From weights to the device

```mermaid
flowchart LR
    W["Published weights"] --> X["ONNX<br/>fixed shapes, opset 17"]
    X --> FP["16-bit copy"] --> TRT["TensorRT engine<br/>laptop GPU"]
    X --> SN["prepare_snpe.py"] --> D1["SNPE model, 16-bit<br/>RB5 GPU: depth"]
    X --> DS["prepare_dsp.py"] --> D2["SNPE model, 8-bit<br/>RB5 DSP: detector"]
```

Engines and SNPE models are built on your own machine and are not in the repository. MiDaS v2.1 Small is already
published as ONNX.

## Models in use

| Role | Model | Input | Params | Weight file | Licence |
|---|---|---|---|---|---|
| Detector, edge mode (default) | YOLOX-Tiny | 416 x 416 | 5.06 M | 40.8 MB | Apache-2.0 |
| Depth, edge mode (default) | MiDaS v2.1 Small | 256 x 256 | 16.6 M | 66.8 MB | MIT |
| Detector, GPU mode | RF-DETR Large | 896 x 896 | 30.8 M | 136 MB | Apache-2.0 |
| Depth, GPU mode | Video Depth Anything Small, metric | 392 x 518 | 29.1 M | 116 MB | Apache-2.0 |

### YOLOX-Tiny

The same network as YOLOX-Nano, described in section 1 below, with two differences: it is wider (width multiplier 0.375
instead of 0.25, so the backbone stages have 48, 96, 192 and 384 channels) and it uses normal convolutions instead of
depthwise ones. Same 416 x 416 input, 3549 predictions and 80 COCO classes. Parameters: backbone 2.37 M, neck 1.60 M,
head 1.09 M.

It was chosen because it is made of plain convolutions, which the RB5's DSP runs well in 8-bit.

### MiDaS v2.1 Small

Paper: Ranftl et al., *Towards Robust Monocular Depth Estimation*, arXiv:1907.01341.

A fully convolutional encoder and decoder. The encoder is a light mobile network (EfficientNet-Lite3); four feature maps
are merged from coarse to fine by fusion blocks, and a small head writes one 256 x 256 map. The exported graph has 97
convolutions and no attention layers, which keeps it fast on the RB5's GPU. The output is relative inverse depth: bigger
means closer, without a unit. The height step above turns it into metres.

### RF-DETR Large

Paper: *RF-DETR: Neural Architecture Search for Real-Time Detection Transformers*, arXiv:2511.09554.
Code: github.com/roboflow/rf-detr.

A detection transformer. A vision transformer (width 384, patches of 16 x 16 pixels, so 56 x 56 patches at 896 x 896)
reads the picture. A decoder with 4 layers of width 256 turns 300 queries into 300 boxes with class scores. It needs no
NMS by design. Its class numbers are COCO's original ones and are mapped to the 80 names in `post.py`.

### Video Depth Anything Small, metric

Paper: *Video Depth Anything: Consistent Depth Estimation for Super-Long Videos*, arXiv:2501.12375.

Depth Anything V2's design (section 5 below) with the small ViT-S encoder (width 384), plus temporal attention layers in
the decoder. Parameters: encoder 22.06 M, decoder 2.73 M, temporal layers 4.30 M. The project runs it on one frame at a
time (`vda1`), so nothing is remembered between frames. The output is in metres. It reads too far on the simulated
flights, which the safety margin covers (`best_accuracy.md`).

## Earlier models

These are used by the single-image tool (`code/main.py`) or were tested first. The video pipeline does not use them by
default.

| Role | Model | Input (this project) | Params | Weight file | Licence |
|---|---|---|---|---|---|
| Detection | YOLOX-Nano | 416 x 416 | 0.91 M | 7.7 MB | Apache-2.0 |
| Segmentation | MobileSAM (TinyViT-5M encoder) | 1024 (long side) + box prompt | 10.13 M (9.81 M used, see note) | 40.7 MB | Apache-2.0 |
| Segmentation, offline only | SAM 2.1 Hiera-Tiny | 1024 | 38.96 M | 156 MB | Apache-2.0 |
| Relative depth | MiDaS v3.1 DPT Swin2-Tiny-256 | 256 x 256 | 43.01 M (42.24 M used, see note) | 172 MB | MIT |
| Metric depth | Depth Anything V2 metric, ViT-B, outdoor (VKITTI 2) | short side 518 | 97.47 M | 390 MB | CC BY-NC 4.0 (non-commercial) |

Note: the MobileSAM and MiDaS v3.1 files still hold an ImageNet classification head from their
backbones (0.32 M and 0.77 M params). It is loaded but never used.

---

## 1. YOLOX-Nano (detector)

Paper: Ge et al., *YOLOX: Exceeding YOLO Series in 2021*, arXiv:2107.08430.
Code: `third_party/YOLOX/yolox/models/` (`darknet.py`, `yolo_pafpn.py`, `yolo_head.py`).

YOLOX is a one-stage, anchor-free detector. "Nano" scales the default model with
depth multiplier 0.33 and width multiplier 0.25, and swaps most 3x3 convolutions for
depthwise-separable ones. Weights are trained on COCO (80 classes).

**Backbone: CSPDarknet** (channels for Nano, sizes for a 416 x 416 input)

| Stage | Layers | Output |
|---|---|---|
| stem | Focus: space-to-depth 2x, then 3x3 conv | 16 ch, 208 x 208 |
| dark2 | stride-2 DW conv + CSP layer (1 block) | 32 ch, 104 x 104 |
| dark3 | stride-2 DW conv + CSP layer (3 blocks) | 64 ch, 52 x 52 (stride 8) |
| dark4 | stride-2 DW conv + CSP layer (3 blocks) | 128 ch, 26 x 26 (stride 16) |
| dark5 | stride-2 DW conv + SPP + CSP layer (1 block) | 256 ch, 13 x 13 (stride 32) |

**Neck: PAFPN.** A top-down path (upsample and concatenate) followed by a bottom-up path
(stride-2 conv and concatenate), with CSP layers after each merge. It outputs three maps at
strides 8, 16 and 32 (64, 128 and 256 channels).

**Head: decoupled.** On each level a 1x1 "stem" conv brings channels to 64, then two separate
branches of two 3x3 DW convs each:

- classification branch -> 80 class scores
- regression branch -> 4 box values (centre x, y, width, height) and 1 objectness score

Every grid cell predicts one box (anchor-free). At 416 x 416 that is
52² + 26² + 13² = 3549 predictions of 85 values each. Score = objectness x class score,
then non-maximum suppression (`conf_threshold` 0.35, `nms_threshold` 0.45 in
`code/configs/default.yaml`). SimOTA label assignment is used only during training.

```mermaid
flowchart TB
    I["416x416x3"] --> S["Focus stem<br/>16ch 208²"] --> D2["dark2<br/>32ch 104²"] --> D3["dark3<br/>64ch 52²"] --> D4["dark4<br/>128ch 26²"] --> D5["dark5 + SPP<br/>256ch 13²"]
    D3 --> P["PAFPN<br/>top-down + bottom-up"]
    D4 --> P
    D5 --> P
    P -->|"P3 52²"| H3["Decoupled head"]
    P -->|"P4 26²"| H4["Decoupled head"]
    P -->|"P5 13²"| H5["Decoupled head"]
    H3 --> O["3549 x (4 box + 1 obj + 80 cls)<br/>-> NMS"]
    H4 --> O
    H5 --> O
```

Parameters by part (from the weight file): backbone CSPDarknet 0.46 M, PAFPN 0.35 M,
head 0.11 M.

---

## 2. Segment Anything: MobileSAM (single-image tool)

Papers: Kirillov et al., *Segment Anything*, arXiv:2304.02643;
Zhang et al., *Faster Segment Anything: Towards Lightweight SAM for Mobile Applications*
(MobileSAM), arXiv:2306.14289; Wu et al., *TinyViT*, arXiv:2207.10666.
Code: `third_party/MobileSAM/mobile_sam/` (`build_sam.py`, `modeling/`).

MobileSAM keeps SAM's prompt encoder and mask decoder and replaces the large ViT image
encoder with TinyViT-5M, distilled from SAM's original encoder. The image is encoded once,
then each box prompt is decoded cheaply.

| Part | Details (this checkpoint) | Params |
|---|---|---|
| Image encoder: TinyViT | input resized so the long side is 1024, padded to 1024 x 1024; 4 stages, dims 64 / 128 / 160 / 320, depths 2 / 2 / 6 / 2, heads 2 / 4 / 5 / 10, window sizes 7 / 7 / 14 / 7; stage 1 uses MBConv blocks, later stages windowed attention plus a 3x3 local conv; a neck maps to a 256 x 64 x 64 image embedding | 6.07 M |
| Prompt encoder | points and boxes -> sparse 256-d tokens (positional encoding + learned type embeddings); optional mask prompt -> dense embedding | 0.006 M |
| Mask decoder | two-way transformer (2 layers, 256-d, 8 heads, MLP 2048) between prompt tokens and image embedding; upsampling to 256 x 256 mask logits; 3 candidate masks + an IoU-prediction head (3-layer MLP) | 4.06 M |

This project passes one box per detection and asks for a single mask
(`multimask_output=False`). The mask is resized back to the original image size.

```mermaid
flowchart LR
    I["Image<br/>long side 1024"] --> E["TinyViT-5M encoder<br/>-> 256 x 64 x 64"]
    B["Box from YOLOX"] --> PE["Prompt encoder<br/>sparse tokens"]
    E --> MD["Mask decoder<br/>2-layer two-way transformer"]
    PE --> MD
    MD --> M["Mask logits 256²<br/>-> upscaled to image size"]
    MD --> Q["IoU score"]
```

## 3. Segment Anything: SAM 2.1 Hiera-Tiny (downloaded, not wired in yet)

Paper: Ravi et al., *SAM 2: Segment Anything in Images and Videos*, arXiv:2408.00714;
Ryali et al., *Hiera*, arXiv:2306.00989.
Settings from `sam2/configs/sam2.1/sam2.1_hiera_t.yaml` in github.com/facebookresearch/sam2.
The SAM 2 code is not cloned in this project yet. These weights are meant for offline
labelling of tree and building masks, where mask quality matters more than speed.

| Part | Details | Params |
|---|---|---|
| Image encoder | Hiera trunk: embed dim 96, 4 stages with 1 / 2 / 7 / 2 blocks, 1 head in the first stage (doubling per stage), global attention in blocks 5, 7 and 9, windowed attention elsewhere; FPN neck to 256 channels, with the two highest-resolution levels also fed to the mask decoder | 27.22 M |
| Memory attention | 4 layers, 256-d, self-attention + cross-attention to memories, rotary position encoding | 5.92 M |
| Memory encoder | fuses the predicted mask with image features into a 64-d memory; up to 7 memories kept | 1.39 M |
| Prompt encoder + mask decoder | same design as SAM | 4.22 M |
| Object pointers | small projections that carry object identity across frames | 0.21 M |

For single images the memory parts are idle, so it behaves like SAM with a Hiera encoder.
Input size 1024.

```mermaid
flowchart TB
    I["Frame 1024²"] --> H["Hiera-Tiny trunk"] --> F["FPN neck 256ch"]
    F --> MA["Memory attention<br/>(4 layers)"]
    MB["Memory bank<br/>past frames + prompts"] --> MA
    MA --> MD["Mask decoder"]
    P["Prompts<br/>points / box / mask"] --> PE["Prompt encoder"] --> MD
    F -->|"high-res features"| MD
    MD --> O["Mask + IoU + object score"]
    MD --> ME["Memory encoder"] --> MB
```

---

## 4. MiDaS v3.1, DPT Swin2-Tiny-256 (relative depth)

Papers: Ranftl et al., *Towards Robust Monocular Depth Estimation* (MiDaS), arXiv:1907.01341;
Ranftl et al., *Vision Transformers for Dense Prediction* (DPT), arXiv:2103.13413;
Birkl et al., *MiDaS v3.1*, arXiv:2307.14460; Liu et al., *Swin Transformer V2*, arXiv:2111.09883.
Code: `third_party/MiDaS/midas/` (`dpt_depth.py`, `backbones/swin2.py`, `blocks.py`).

The MiDaS README lists this model for embedded devices. It is a DPT
encoder-decoder with a Swin Transformer V2 Tiny backbone (timm `swinv2_tiny_window16_256`).
The output is **relative inverse depth**: bigger means closer, and there is no unit or fixed
scale, so it cannot give metres by itself.

**Encoder: SwinV2-Tiny.** Patch size 4, embed dim 96, depths 2 / 2 / 6 / 2, heads
3 / 6 / 12 / 24, window 16. Input is resized to 256 x 256 (aspect ratio not kept) and
normalised with mean 0.5, std 0.5. Features are taken from the last block of each stage:

| Tap | Grid at 256 input | Channels |
|---|---|---|
| stage 1 | 64 x 64 (1/4) | 96 |
| stage 2 | 32 x 32 (1/8) | 192 |
| stage 3 | 16 x 16 (1/16) | 384 |
| stage 4 | 8 x 8 (1/32) | 768 |

**Decoder: DPT.** Each tap goes through a 3x3 conv to 256 channels, then four
RefineNet-style fusion blocks (residual conv units, add the skip, upsample 2x) go from 1/32
back to 1/2 resolution.

**Head:** 3x3 conv 256 -> 128, upsample 2x, 3x3 conv 128 -> 32, ReLU, 1x1 conv 32 -> 1,
ReLU (keeps output non-negative). The pipeline resizes the result back to the image size.

```mermaid
flowchart TB
    I["256x256x3"] --> S1["Swin2 stage 1<br/>96ch 64²"] --> S2["stage 2<br/>192ch 32²"] --> S3["stage 3<br/>384ch 16²"] --> S4["stage 4<br/>768ch 8²"]
    S4 --> R4["conv -> 256"] --> F4["Fusion 4"]
    S3 --> R3["conv -> 256"] --> F3["Fusion 3"]
    S2 --> R2["conv -> 256"] --> F2["Fusion 2"]
    S1 --> R1["conv -> 256"] --> F1["Fusion 1"]
    F4 --> F3 --> F2 --> F1 --> HD["Head<br/>conv, up 2x, conv, ReLU"] --> O["Inverse relative depth 256²"]
```

Parameters by part: SwinV2-Tiny 29.66 M (28.89 M without the unused classifier),
reassemble convs 3.32 M, fusion blocks 9.70 M, head 0.33 M.

---

## 5. Depth Anything V2, metric, ViT-B, outdoor (metric depth)

Papers: Yang et al., *Depth Anything V2*, arXiv:2406.09414;
Oquab et al., *DINOv2*, arXiv:2304.07193.
Code: `third_party/Depth-Anything-V2/metric_depth/depth_anything_v2/` (`dpt.py`, `dinov2.py`).

Same DPT idea as MiDaS, but with a plain (non-hierarchical) DINOv2 ViT-B/14 encoder.
This checkpoint was fine-tuned for metric depth on Virtual KITTI 2, a synthetic outdoor
driving dataset, with a 80 m upper limit (`max_depth`). The output is depth in **metres**.

**Encoder: DINOv2 ViT-B/14.** Patch size 14, 12 transformer blocks, width 768, 12 heads.
The image is resized so the short side is 518 (both sides rounded to a multiple of 14),
ImageNet mean/std normalisation. A 518 x 518 input gives a 37 x 37 token grid. Tokens are
taken after blocks 3, 6, 9 and 12 (indices 2, 5, 8, 11) and reshaped back into maps.

**Decoder: DPT head.** Each tapped map is projected with a 1x1 conv and resized to make a
pyramid:

| Tap | Project to | Resize | Grid (518 input) |
|---|---|---|---|
| block 3 | 96 ch | 4x up (transposed conv) | 148 x 148 |
| block 6 | 192 ch | 2x up (transposed conv) | 74 x 74 |
| block 9 | 384 ch | none | 37 x 37 |
| block 12 | 768 ch | 2x down (stride-2 conv) | 19 x 19 |

Then a 3x3 conv brings each to 128 channels, and four fusion blocks merge them from coarse to
fine.

**Head:** 3x3 conv 128 -> 64, upsample to input size, 3x3 conv 64 -> 32, ReLU, 1x1 conv
32 -> 1, **Sigmoid, times `max_depth` (80)**. So output values are always between 0 and 80 m.
The pipeline resizes the result to the original image size.

```mermaid
flowchart TB
    I["Image<br/>short side 518"] --> PE["Patch embed 14x14"] --> V["ViT-B: 12 blocks, 768-d"]
    V -->|"block 3"| A["1x1 -> 96, up 4x"]
    V -->|"block 6"| B["1x1 -> 192, up 2x"]
    V -->|"block 9"| C["1x1 -> 384"]
    V -->|"block 12"| D["1x1 -> 768, down 2x"]
    A --> FU["Fusion blocks<br/>128ch, coarse to fine"]
    B --> FU
    C --> FU
    D --> FU
    FU --> HD["Head<br/>conv, upsample, conv, ReLU, conv"] --> SG["Sigmoid x 80"] --> O["Depth in metres"]
```

Parameters by part: DINOv2 ViT-B encoder 86.58 M, DPT head 10.89 M. The upstream README
lists the same total (97.5 M). The Small (ViT-S) metric version is listed at 24.8 M params. It was tested later
(`depth_comparison.md`, `rb5_ablation.md`).
