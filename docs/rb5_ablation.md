# Which models can reach 10 FPS on the RB5?

Status on 2026-12-26: yes, with MiDaS v2.1 Small on the GPU and 8-bit YOLOX-Tiny on the DSP, if the
flight height is known. No default model has been changed yet.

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
| VDA 392x518 (default) | 875 ms | 78 / 1.8 / 5.4% | 80 / 1.2 / 0.6% | 2.0x true |

- The 210x280 times include an exact rewrite of the attention blocks without 5-D tensors (115 -> 105 ms
  and 146 -> 137 ms). The other sizes do not have it yet.
- Person distances use the person's known position, not a detected box (23 frames at 10-20 m).
- 8-bit DA V2 210x280 on the DSP takes 5.35 s per frame, so depth has to stay on the GPU. It needed the
  attention rewrite and an approximate GELU.

## More candidates

Detectors at 416x416, same test as above:

| Model | Licence | Version | Time | Person AP50 | Precision / recall at 0.35 | Found 0-10 m | Found 10-20 m |
|---|---|---|---|---|---|---|---|
| YOLOX-Nano (current) | Apache-2.0 | original | - | 62.9 | 84 / 53% | 9/12 | 14/23 |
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
- The ground fit worked on all 756 frames. If it fails, the test code reads everything as far away, which is
  unsafe, so real code must treat a failed fit as "no depth".
- The 8-bit MiDaS did not start on the DSP (transport error). It was not needed.

## Summary

- Suggested: MiDaS Small on the GPU, YOLOX-Tiny in 8-bit on the DSP. The only tested pair with usable commands
  that holds 10 FPS for both models. It needs the flight height above fairly flat ground.
- Without a height source: VDA 210x280 with YOLOX-Tiny, with new depth at most about 5 times a second. It
  needs better cooling, since it reached 85 C in under 3 minutes.
- The current full-size VDA is still the most accurate (80 / 1.2 / 0.6% on round 3), but takes 875 ms.
