# Which models can reach 10 FPS on the RB5?

Status on 2026-12-26: yes, with MiDaS v2.1 Small on the GPU and 8-bit YOLOX-Tiny on the DSP, if the
flight height is known. This pair is the default since 2026-12-26. The whole pipeline (`code/rb5/`) was then
timed on the board, see "Full pipeline" below.

## Both models together at a fixed rate

A small test program starts each model on a fixed schedule. Times are per frame, at the end of the run. They
leave out camera reading, box decoding, the ground fit and the steering advice. The board had no added
airflow that we know of, and the room temperature was not recorded. Runs stop themselves at 85 C.

| Depth on the GPU | Detector on the DSP | Rate (depth / detector) | Depth time | Detector time | Memory | Result |
|---|---|---|---|---|---|---|
| MiDaS Small 256x256 | YOLOX-Tiny | 10 / 10 FPS | 34 ms | 45 ms | 474 MB | full 15 minutes, 9,000 frames each, about 80 C (peak 83) and still rising slowly |
| MiDaS Small 256x256 | YOLOX-Tiny | 20 / 20 FPS | 34 ms | 31 ms | 474 MB | reached 85 C after 2 minutes |
| VDA 210x280 | YOLOX-Tiny | 5 / 10 FPS | 149 ms | 43 ms | 1,143 MB | reached 85 C after 2.4 minutes |
| DA V2 210x280 | YOLOX-Tiny | 5 / 10 FPS | 120 ms | 43 ms | 664 MB | reached 85 C after 3.5 minutes |

Running flat out without a heat stop, the chip reached 119 C, the GPU fell from 587 to 305 MHz, and the board
dropped off the network. At that clock DA V2 126x168 averaged 201 ms and VDA 210x280 348 ms per frame.

## Detector: YOLOX-Nano, 416x416

Accuracy on 200 COCO val2017 photos (150 with people), and on 141 frames from the two AirSim round 3
person runs. "Found" counts frames where a box overlaps the person's projected position (IoU >= 0.25).

| Version | Time | Person AP50 | Recall at 0.35 | Found 0-10 m | Found 10-20 m | Found 20-45 m |
|---|---|---|---|---|---|---|
| Original (laptop CPU) | - | 62.9 | 53% | 9/12 | 14/23 | 0/60 |
| GPU, 16-bit | about 17 ms | 62.6 | 52% | 10/12 | 13/23 | 1/60 |
| DSP, 8-bit, standard conversion | 15 ms | 47.0 | 37% | 8/12 | 6/23 | 0/60 |
| DSP, 8-bit, rebalanced | 20 ms | 58.8 | 46% | 9/12 | 11/23 | 0/60 |

"Rebalanced" evens out channel sizes (same float result to 0.0001) and clips values below -8 before each
SiLU activation, where the activation is almost zero. The version was picked from seven using this same
test set, so its accuracy may be slightly flattering. 16-bit activations are not accepted by this DSP.

## Depth: input size

Same method as `depth_comparison.md` (safety margin x1.5), but on fewer frames and with every model judged
on a 294x392 grid, so compare rows with each other and not with that document. Round 3 is 480 frames:
every 10th frame, and every 4th in the person runs. Cells show same command / unsafe / over-cautious.

| Model and size | RB5 GPU | airsim3m (276 frames) | Round 3 (480 frames) | Person at 10-20 m reads |
|---|---|---|---|---|
| DA V2 126x168 | 67 ms | 32 / 0.7 / 38.4% | 19 / 0.0 / 46.5% | 1.1x true |
| DA V2 168x224 | 117 ms | 49 / 4.3 / 11.2% | - | - |
| DA V2 210x280 | 105 ms | 64 / 9.1 / 9.4% | 65 / 1.5 / 6.5% | 2.5x true |
| DA V2 252x336 | 341 ms | 64 / 10.5 / 8.0% | - | - |
| DA V2 294x392 | not timed | 67 / 9.1 / 5.8% | 69 / 1.9 / 3.5% | 2.4x true |
| DA V2 392x518 | not timed | 70 / 8.0 / 4.0% | 68 / 1.7 / 2.9% | 2.5x true |
| VDA 126x168 | 107 ms | 38 / 13.4 / 13.4% | - | - |
| VDA 168x224 | 182 ms | 48 / 10.5 / 5.8% | - | - |
| VDA 210x280 | 137 ms | 70 / 7.6 / 5.8% | 67 / 1.7 / 0.6% | 2.1x true |
| VDA 252x336 | 400 ms | 60 / 8.0 / 5.4% | - | - |
| VDA 294x392 | not timed | 75 / 4.3 / 5.8% | 78 / 1.7 / 0.4% | 2.0x true |
| VDA 392x518 (the default until 2026-12-26) | 875 ms | 78 / 1.8 / 5.4% | 80 / 1.2 / 0.6% | 2.0x true |

- The 210x280 times include an exact rewrite of the attention blocks without 5-D tensors (115 -> 105 ms
  and 146 -> 137 ms). The other sizes do not have it yet.
- Person distances use the person's known position, not a detected box (23 frames at 10-20 m).
- 8-bit DA V2 210x280 on the DSP takes 5.35 s per frame, so depth has to stay on the GPU. It needed the
  attention rewrite and an approximate GELU.

## More candidates

Detectors at 416x416, same test as above:

| Model | Licence | Version | Time | Person AP50 | Precision / recall at 0.35 | Found 0-10 m | Found 10-20 m |
|---|---|---|---|---|---|---|---|
| YOLOX-Nano (the default until 2026-12-26) | Apache-2.0 | original | - | 62.9 | 84 / 53% | 9/12 | 14/23 |
| NanoDet-Plus-m 416 | Apache-2.0 | 8-bit DSP, 2.1 MB | 36 ms | 61.6 | 75 / 54% | 8/12 | 13/23 |
| YOLOX-Tiny | Apache-2.0 | 8-bit DSP, 5.9 MB | 33 ms | 68.8 | 87 / 59% | 8/12 | 9/23 |

Depth with metres taken from the ground: a ground plane is fitted to the lower half of the picture and the
depth is scaled so the camera sits 2.7 m above it. MiDaS v2.1 Small (MIT, 256x256, 66 MB) gives only
relative depth, so it needs this step. Cells show same command / unsafe / over-cautious.

| Model | Margin | airsim3m | Round 3 | Person at 10-20 m reads |
|---|---|---|---|---|
| MiDaS Small, ground, run on the RB5 | x1.5 | 75 / 4.7 / 6.5% | 79 / 1.7 / 2.3% | 1.2x true |
| MiDaS Small, ground, run on the laptop | x1.5 | 72 / 6.9 / 4.7% | 71 / 2.7 / 2.5% | 1.3x true |
| DA V2 210x280, ground | x1.0 | 59 / 4.3 / 5.8% | 51 / 1.2 / 3.8% | 1.1x true |
| VDA 210x280, ground | x1.0 | 77 / 3.6 / 4.7% | 65 / 1.2 / 0.6% | 1.1x true |
| VDA 392x518, ground | x1.0 | 78 / 4.0 / 5.4% | 82 / 1.0 / 0.4% | 1.3x true |

These numbers rely on a known flight height over fairly flat ground. The recordings are almost all at about
2.7 m, so this is a favourable test; one airsim3m run was flown at about 4.3 m and is scored with the wrong
height. A real drone would need a height sensor, and slopes or a hidden ground would break it.

- MiDaS output on the RB5 differs from the laptop by about 15% (correlation 0.99 on a typical frame), on the
  board's GPU at both precisions and on its CPU, so it comes from the conversion. The scores are not worse.
- With an assumed height 0.4 m too low or too high (15%), MiDaS on the RB5 keeps 74 to 76% same command and
  1.9 to 2.1% unsafe on round 3. At 0.8 m too low it blocks more often (70% same command).
- Wider height errors (2026-12-26, MiDaS outputs from the RB5, margin x1.5, true height about 2.7 m). Cells
  show same command / unsafe / over-cautious:

  | Height error | airsim3m | Round 3 | Person at 10-20 m reads |
  |---|---|---|---|
  | -1.5 m | 43 / 4.7 / 22.8% | 43 / 1.9 / 20.4% | 0.5x true |
  | -1.0 m | 58 / 6.5 / 12.0% | 62 / 1.9 / 8.3% | 0.8x true |
  | -0.5 m | 66 / 4.7 / 9.4% | 75 / 1.7 / 2.7% | 1.0x true |
  | none | 75 / 4.7 / 6.5% | 79 / 1.7 / 2.3% | 1.2x true |
  | +0.5 m | 75 / 4.3 / 4.7% | 76 / 2.1 / 1.9% | 1.4x true |
  | +1.0 m | 76 / 5.1 / 4.3% | 72 / 2.3 / 1.5% | 1.6x true |
  | +1.5 m | 73 / 7.6 / 4.0% | 72 / 2.5 / 0.6% | 1.9x true |
  | +2.0 m | 71 / 9.1 / 4.0% | 70 / 2.7 / 0.8% | 2.1x true |

  Too low makes the advice block too often; too high makes it less safe. This matters because a barometer
  drifts, and it gives height above take-off, not above the ground below. The drone's own barometer error
  has not been measured.
- In this test the ground fit worked on all 756 frames, but a poor fit read everything as far away, which is
  unsafe. The pipeline is stricter: with too few ground points it reports "no depth" and says STOP. That
  happens on 35 of 276 frames (airsim3m) and 13 of 480 (round 3).
- Camera tilt matters more than height (MiDaS outputs from the RB5, pipeline code, tilt not corrected for).
  Cells show same command / unsafe / over-cautious; the rest are mostly STOP because no ground was found:

  | Tilt error | airsim3m | Round 3 |
  |---|---|---|
  | -5 degrees | 69 / 5.1 / 6.9% | 69 / 2.3 / 1.2% |
  | -3 degrees | 78 / 2.9 / 6.2% | 71 / 1.9 / 2.1% |
  | -1 degree | 79 / 3.3 / 6.9% | 75 / 1.7 / 2.7% |
  | none | 73 / 3.3 / 8.3% | 78 / 1.5 / 2.9% |
  | +1 degree | 66 / 2.9 / 9.4% | 72 / 1.5 / 3.5% |
  | +3 degrees | 45 / 2.5 / 14.9% | 47 / 1.0 / 7.1% |
  | +5 degrees | 33 / 1.8 / 21.4% | 24 / 1.0 / 17.9% |

  In the recordings the drone body pitched by up to 11 to 16 degrees while the camera stayed level. This project
  assumes a camera fixed to the body, so it needs the pitch angle from the flight controller for every frame.
- The 8-bit MiDaS did not start on the DSP (transport error). It was not needed.

## Old and new default, whole flights

Laptop engines, `check_advisor.py` on every 4th frame, height set to 2.7 m, margin x1.5. Same command / unsafe /
over-cautious:

| Default | airsim3m (550 frames) | Round 3 (983 frames) | Laptop speed | Memory (process / GPU) |
|---|---|---|---|---|
| New: MiDaS Small + YOLOX-Tiny | 72 / 5.4 / 6.2% | 72 / 1.9 / 3.6% | 175 FPS | 832 / 102 MB |
| Old: VDA 392x518 + YOLOX-Nano | 79 / 1.6 / 5.5% | 84 / 0.9 / 0.4% | 51 FPS | 915 / 184 MB |

The new default gives worse advice. It was chosen because the old one takes 0.9 s per frame on the RB5.
The weakest flights for MiDaS are `r3_clear_2` (14% same command, against 70%) and `nb_run5b_house_row` (18%
unsafe, against 9%).

## Full pipeline

`code/rb5/` on the board, 2026-12-26: 480 recorded AirSim frames (640x480) repeated at 10 per second, height set to
2.7 m, both models at once. Times cover everything from a frame in memory to the command.

| | "high" power setting | "balanced" (now the default) |
|---|---|---|
| Result | stopped by the heat limit after 12.6 minutes | full 15 minutes |
| Frames per second | 10.0 (7,548 frames, 1 late) | 10.0 (9,000 frames, 1 late) |
| Frame to command, median / slowest 1% / worst | 80 / 87 / 102 ms | 84 / 92 / 103 ms |
| Depth, 16-bit GPU | 34 ms | 53 ms |
| Detector, 8-bit DSP | 50 ms | 48 ms |
| Image preparation (two in parallel) | 24 and 25 ms | 25 and 26 ms |
| Boxes, metres and command | 3.6 ms | 3.6 ms |
| Hottest sensor, start / highest | 55 / 85.7 C | 56 / 83.8 C |
| GPU clock | 525 MHz | 305 MHz |
| CPU load, 8 cores | 10% | 11% |
| Process memory / GPU memory | 248 / 101 MB | 247 / 101 MB |

- Commands against true depth, one pass over the 480 frames: 77 / 0.6 / 5.4%. "No depth" on 13 frames. Both runs gave
  the same command on every frame.
- Heat is the limit. In the last minutes of the balanced run the temperature was still creeping up (about 81 C), so
  longer flights are not proven. No added airflow that we know of; room temperature not recorded.
- "Late" counts frames that took longer than 100 ms.
- Not included: camera capture, a real barometer or flight controller, other heights, real footage, power use.

## Summary

- Chosen: MiDaS Small on the GPU, YOLOX-Tiny in 8-bit on the DSP. The only tested pair with usable commands
  that holds 10 FPS for both models. It needs the flight height above fairly flat ground.
- Without a height source: VDA 210x280 with YOLOX-Tiny, with new depth at most about 5 times a second. It
  needs better cooling, since it reached 85 C in under 3 minutes.
- The old default, full-size VDA, is still the most accurate (80 / 1.2 / 0.6% on round 3), but takes 875 ms.
