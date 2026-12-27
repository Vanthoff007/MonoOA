# MEMORY

## Setup
- Project name MonoOA; code on github.com/Vanthoff007/MonoOA (branch main). Repo licence is Apache-2.0 since 2026-12-27 (chosen by the person when they created the new repository); it was MIT before, so older notes that say MIT are out of date.
- Only code, docs, notes and checksums are pushed; .gitignore keeps out .venv, data/, outputs/, weights and third_party clones.
- Target: UAV obstacle avoidance, monocular camera, classes trees/buildings/people, 5 m/s max, tight spaces. Target board: Qualcomm RB5 (QRB5165). Other boards were compared on 2026-12-20 and dropped (see FEATURES.md, Decided against).
- Folders: `code/` (pipeline, `code/tools/`), `docs/` (architecture.md/.pdf, datasets.md), `models/` (weights + SHA256SUMS), `third_party/` (upstream repos at pinned commits), `data/diode/` and `data/coco/` (test sets). Only `code/`, `docs/`, notes and `requirements.txt` are meant for git (see .gitignore).
- Python env: `.venv` made with `uv` (system python has no ensurepip). PyTorch is the CPU build. Upstream code is imported via sys.path from paths in `code/configs/default.yaml`.

## Current goal (person, 2026-12-20)
- Whole pipeline at 25 to 30 FPS on the development laptop first. Reached 2026-12-20 (60 FPS at depth 392 x 518); next step is the person's call.
- onnxconverter-common keeps original Cast(to=FLOAT) nodes, which breaks TensorRT 11 parsing; `build_engines.py` switches them to FP16 (1 per depth model).
- Laptop: Intel Core Ultra 7 155H (16 cores / 22 threads, AVX2 + AVX-VNNI, no AVX-512), 30 GiB RAM, NVIDIA RTX A500 Laptop 4 GB (compute 8.6), Ubuntu 24.04. `.venv` torch is CPU-only.

## Decisions
- 2026-12-21: the person says this is a non-commercial hobby project to open source, and they can change the GitHub licence if needed. So non-commercial training data is acceptable. Same day they chose the mixed plan: VisDrone + Semantic Drone Dataset + own labelled frames; code keeps the repo licence, weights published separately under the datasets' terms. Then (same day) they said they would rather avoid training: training and the CUDA PyTorch install are on hold; `code/aerial/` stays as written, uncommitted.
- 2026-12-21: the person moved the focus to a front-view (forward camera) obstacle-avoidance proof of concept; top-down work is on hold. The person specified it: per-frame command for the drone printed top-left, detections and depth side by side, no flight controller yet; find data + camera parameters, or describe a video for them to record in AirSim (CityEnviron or Neighborhood maps). Built in `run_video.py --advise` + `realtime/advisor.py` + `realtime/ground.py` + `realtime/render.py`. Person chose both TartanAir download and their own AirSim recording (2026-12-21). TartanAir via Hugging Face (theairlabcmu/tartanair) because the AirLab server timed out; data in `data/tartanair/` (git-ignored).
- 2026-12-22: the person asked to fix existing front-view issues while they record AirSim; safety margin x1.5 chosen by the assistant (held-out split), trade-off table in ISSUE #30 so the person can pick another value.
- 2026-12-22: the AirSim work happens in a separate project that cannot see this repo, so `docs/airsim_recording.md` must stay self-contained (no repo paths or scripts); the in-repo processing steps for handed-over runs live in README.
- 2026-12-22: the person said yes to the depth comparison; started with Metric3D v2 ViT-S only (150 MB), as the assistant read the "yes". Its export reads the upstream config with a small loader instead of installing mmcv/mmengine (avoids a new library).
- AirSim runs were made with Project AirSim (not classic AirSim) and live in `data/airsim/MonoOA/runs/<run>/` (git-ignored); sky depth = 100000. Their notes.txt heights (2 to 3 m) are wrong: real heights 0.4 to 1.5 m (ISSUE #33). Frame rate 11 to 16 fps; demo videos made at 13 fps (guess, display only).
- Detector: YOLOX-Nano (Apache-2.0). Ultralytics YOLO not used: AGPL-3.0.
- Segmentation in the prototype: MobileSAM or SAM 2.1 Tiny, box-prompted. Ablation 2026-12-17: masks gave no better distances than the inner box and cost 0.85 to 1.4 s more on CPU, so the assistant recommends boxes on the drone and SAM only for offline labelling. Waiting for the person's decision.
- Depth: Depth Anything V2 metric ViT-S (outdoor/VKITTI, metres), picked by the person on 2026-12-20 after the fair check. MiDaS kept only as an evaluation baseline. No OpenVINO (person's choice).
- MiDaS v2.1 Small not used: its code pulls a backbone through torch.hub (downloads and runs remote code at load time).
- timm pinned to 0.6.13 (MiDaS v3.1 Swin2 needs 0.6.x; 0.6.12 breaks on Python 3.12) and torch pinned to 2.15.0 (2.16 removed torch.jit.script, used by timm 0.6.x).
- Object distance = 10th percentile of metric depth inside the mask (inner 60% of the box without a mask): nearest-surface estimate.

- Parameter counts in docs are summed from weight-file float tensors (no running stats); they match upstream where upstream gives a number.

- Docs PDF: Mermaid rendered by the `mmdc` already installed on the dev machine; Markdown via the small `markdown` package. Re-run `code/tools/md_to_pdf.py` after editing the .md.

- Ablation design (2026-12-17): depth = DA-V2 ViT-S / ViT-B / MiDaS (MiDaS aligned to GT per image = upper bound); region = inner box / MobileSAM / SAM 2.1; DIODE outdoor for depth + per-object distance (GT capped at 80 m, the model's max); COCO val2017 for box AP (all 5,000 at conf 0.01) and mask AP (572-image street subset at conf 0.35). Benchmarks: 4 CPU threads, one process per model.
- 2026-12-20: the person chose to run a fair depth check (Depth Anything V2 aligned per image like MiDaS) before picking the depth model. Aligned scores use scale + shift in inverse depth, same as MiDaS. Result: DA V2 ViT-S aligned beats MiDaS aligned (details in ISSUE #11).
- The assistant cannot run the upstream model code here (blocked by its safety mode); the person runs the commands and shares output.

- 2026-12-20: the person first picked Raspberry Pi 5 + AI HAT+ 2 (Hailo-10H), then decided the same day to drop other hardware and stay on RB5. Comparison kept for reference: https://claude.ai/artifact/YWtiac6ce4EjjJwieVnz3X
- 2026-12-20: runtime = TensorRT on the laptop GPU now, SNPE / QNN for RB5 later. One shared ONNX export, kept SNPE-friendly (static shapes, standard opset, no custom ops). FPS target raised to 25 to 30 (was 10 to 15). Person asked for the best model pair and the most optimised runtime.

- 2026-12-20: real-time code lives in `code/realtime/` and avoids torch at run time (TensorRT + cuda-bindings driver API only). Box decoding and NMS in numpy/OpenCV, so the YOLOX ONNX has no decode step (simpler for SNPE). Distance is read from the depth map at model resolution with the box scaled down, instead of upsampling depth to 640 x 480 (cheaper; difference vs upsampled reported by `check_engines.py`).
- onnxconverter-common 1.16.0 (MIT, 90 kB) added for the FP16 ONNX copy, because TensorRT 11 dropped the FP16 flag. Reported to the person after install.

- 2026-12-25: RB5 work started. Qualcomm's current docs list Ubuntu 24.04 + Python 3.12 as an SDK host, so Docker is not needed; the QRB5165 is still a listed target (`aarch64-ubuntu-gcc9.4`, Hexagon v66). The SDK stays outside the repo (closed licence). Operation support was read from current docs; an older SDK may support less.
- 2026-12-25: SDK = SNPE / QAIRT 2.50.0.260828 (person's choice over 2.26), set up outside the repo with its own uv environment (Python 3.12). The board must use the matching 2.50 libraries. The RB5 runs Ubuntu 20.04 and has 8 GB memory. Steps: `docs/rb5_test.md`. Convert with `snpe-onnx-to-dlc -i models/snpe/<name>.onnx -o models/snpe/<yolox|vda1>.dlc`; converted models take NHWC input and `snpe-net-run` writes `Result_<n>/<output>.raw` (both confirmed).

- 2026-12-25: to save disk space the person approved deleting the unpacked downloads and compressing depth files. True depth in `data/` is now `.npz` (key `depth`; read it with `obstacle/depth_file.py`). Only 4,332 TartanAir frames are unpacked; more need the two zips again (Hugging Face `theairlabcmu/tartanair`, `neighborhood/Easy`; SHA-256 depth_left a4076210...efbd1, image_left 01885ffc...1ec56). The TartanAir manifest stores the hash of the `.npy` form, so it is the same for both formats.
- 2026-12-25: the VisDrone zips are no longer in `data/` (the person does not need them); official links are in the VisDrone GitHub repo.

- 2026-12-26: first RB5 test done (`docs/rb5_test.md`). Lessons: SNPE 2.50 runs fully connected layers very slowly on the Adreno 650, so they are written as 1x1 convolutions; `snpe-net-run --duration` with `--keep_num_outputs 1` stopped after about one pass, so speed runs use long repeated input lists. Never store the board's login or address anywhere.

## Guesses
- 2026-12-21 forward demo: camera assumed level, 90 degree FOV (AirSim/TartanAir default); thresholds stop 10 m / slow 20 m / clear 20 m / person 15 m for 5 m/s; test clip built from DIODE outdoor photos only checks plumbing and speed. Ground fit settings (inlier 0.3 m, fit depth under 20 m, max tilt 35 degrees, 30% inliers) picked from a small sweep on 438 TartanAir frames; TartanAir frame rate not stated, videos made at 10 fps.
- 2026-12-21 (top-down detector, `code/configs/aerial.yaml`): images resized to 1333 px longest side; blob min area 0.05% of image; 5 px mask close; 100 epochs, last 15 without augmentation, eval every 5; Semantic Drone 'roof' stands in for 'building'; VisDrone ids 1+2 -> person. Folder layouts assumed: VisDrone zips hold images/ + annotations/; Semantic Drone gives RGB label PNGs + class_dict.csv (colours read from that file, not hard-coded).
- 2026-12-20: Depth Anything V2 engine sizes 392 x 518 and 294 x 392 (H x W, 4:3) instead of upstream's 518 x 686 for 640 x 480; the accuracy cost is measured by `check_engines.py` against the upstream size.
- 2026-12-20: "YOLO" in the hardware brief read as YOLOX-Nano/Tiny (licence, as before); models assumed Depth Anything V2 Small + YOLOX until the best pair is chosen.
- 2026-12-17: "yolo" read as YOLOX-Nano, not Ultralytics, because of licensing.
- 2026-12-17: Picked MiDaS Swin2-Tiny-256 (MiDaS README's embedded pick) over LeViT-224.

## Corrections from the person
- 2026-12-22: use uv to manage the project's Python environments (uv is installed). `requirements-lock.txt` holds the exact working versions; keep it in step when packages change.
- Do not use OpenVINO.
- 2026-12-22: the person agreed to make `vda1` (Video Depth Anything Small, one frame, FP16) the default depth model; DA V2 stays as `--depth-model dav2`. `make_reference.py` / `check_engines.py` still check only YOLOX and DA V2.
- 2026-12-22: the person said "Finish 2 and 3": Metric3D at 616 x 812 and Metric Video Depth Anything Small, scored together. Round-2 AirSim (2.6 to 2.7 m) lives in `data/airsim3m/<run>/` and is the main test set; round 1 stays as the low-height set. Round 3 (2026-12-26, new scenes incl. people, gaps, 5 m/s, low sun, fog) is unpacked in `data/airsim_r3/<run>/` from `data/MonoOA-airsim-round3.zip` (kept); person runs have `person_track.csv` with the true horizontal distance.
- TensorRT 11.5 work-arounds live in `build_engines.py` (cast fixes) and `onnx_rewrite.py` (pin small-head attention outputs). Verify new engines against a CPU run with `onnx.reference` (no onnxruntime installed) before scoring: a NaN engine scores 100% "same command" because all sectors read as empty.
- VDA streaming: the person's export writes `_single.onnx` (first frame, outputs 8 memory tensors) and `_stream.onnx` (31 cached frames in). Memory stays on the GPU (`vda_stream.py`). `run_video.py --depth-precision fp32` is needed for `vda` until ISSUE #35 (b) is fixed.
- einops (MIT, 276 kB) is installed with uv for the VDA export only; easydict is stubbed inside `export_vda.py`.
- YOLOE test (2026-12-22): tested only; the person then chose to keep YOLOX-Nano. Its environment, weights and test scripts are in `outputs/yoloe/` (git-ignored, about 1.7 GB, safe to delete). YOLOE did better at 416 px wide than at 640. The Ultralytics code ran fine from the assistant's session.
- 2026-12-26: RB5 DSP lessons (`docs/rb5_ablation.md`): it accepts 8-bit activations only, 5-D tensors and GELU are refused, and ViT depth is far too slow there (5.35 s). Standard 8-bit conversion spoils YOLOX-Nano; evening out channel sizes first fixes most of it. My reading of the 10 FPS goal: both models running together on a warm board. Never run the RB5 flat out: it overheats and drops off the network. Pace the models and stop at 85 C.
- 2026-12-26: the person said the drone's only altitude source is a barometer (no rangefinder), and agreed to make MiDaS Small + YOLOX-Tiny the default and test the full pipeline on the RB5. This replaces the `vda1` choice of 2026-12-22.
- 2026-12-26: RB5 power setting "balanced" chosen by the assistant: 4 ms slower than "high" but cooler. Compiling on the board heats it above 90 C for a moment; wait before a run.
- 2026-12-26: the project's test folder was deleted from the RB5 as the person asked. Everything needed to set it up again is on the laptop in `outputs/rb5_ablation/` (git-ignored: `kit_full/`, `dlc/`, `board_logs/`); steps in `docs/rb5_test.md` section 6.
- 2026-12-27: the person said to assume the camera is fixed to the drone (no gimbal). So every frame needs pitch from the flight controller as well as barometer height; `pitch_down_deg` = body pitch down + mounting angle (ISSUE 52).
- Guess (2026-12-26): test height 2.7 m for all AirSim frames; camera assumed level.
- 2026-12-27: the person stopped RB5 testing; all work now runs on the laptop. They want a best-accuracy result to show what a good GPU gives (`docs/best_accuracy.md`).
- 2026-12-27: that study ran in a separate environment in `outputs/rfdetr/` (git-ignored: GPU PyTorch, `rfdetr`, scripts, engines). The project's own `.venv` is unchanged.
- Guess (2026-12-27): Depth Anything 3's short distances are a trait of the model, not our mistake.
- The article draft is written in first person singular ("I"), as requested on 2026-12-27. Keep it that way.
- 2026-12-27: optional GPU mode added at the person's request (`--mode gpu`); an explicit `--detector` or `--depth-model` overrides the mode. RF-DETR class numbers are COCO's original ones (1 = person, up to 90), mapped to the 80 names in `post.py`.
- 2026-12-27: the README opens with the description, diagram, mode table and tech stack. When a default model, mode or number changes, update it there and in `docs/architecture.md`, then rebuild the PDF.
