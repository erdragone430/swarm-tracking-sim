# Perception: from detector boxes to the tracker (T17)

**Goal.** Connect a camera's object detector to the same tracker the simulator uses:
boxes → bearings → measurement noise and detection statistics with confidence
intervals → tracks.

**What is and is not included.** No detector, weights or video are bundled. Detector
licenses matter: Ultralytics YOLO is AGPL-3.0 (excluded); torchvision's code is BSD-3
but the license of its pretrained weights is not clearly stated; RT-DETR via Hugging Face
is Apache-2.0 code with per-model weight licenses. Videos need a license that allows
redistribution. Those choices are left open. The pipeline is built and tested on
**synthetic detections** that look like a detector's output file, so any detector
that writes that file plugs in.

## Pieces (`src/swarmtrack/perception/`)
- `pinhole.py`: an ideal pinhole camera (focal lengths fx, fy, principal point cx, cy, no
  distortion, no roll) looking along a boresight (az, el). `project` maps a world point to
  a pixel; `bearing` maps a pixel back to the world (az, el) of its ray; `box_to_bearing`
  uses the box center. The image center maps exactly to the boresight, and
  point → pixel → bearing equals the tracker's camera model `h(x)` to 1e-12 (tested).
  `sensor(sigma, ...)` builds the tracker's `CameraSensor` with the image's angular field
  of view.
- `detections.py`: the file format, one row per box: `frame, camera, x1, y1, x2, y2, score`
  (synthetic files add `origin`: target id or −1). The synthetic detector projects each
  target, adds Gaussian pixel noise σ_px to the box center, keeps it with probability
  P_d, sizes the box like a 2 m object, and adds Poisson false boxes uniform over the image.
- `calibration.py`: from hand-labelled frames (target centers in pixels), each label takes
  the nearest unused box within 15 px. The bearing residuals give the noise σ, with a
  chi-square 95% interval. Matched / labelled gives P_d, with a Wilson interval. Unmatched
  boxes per frame give the false-positive rate, with a normal interval.
- `pipeline.py`: two cameras' recorded boxes → bearings → `Tracker` (EKF, χ² gates,
  triangulation births from the two cameras, as in [camera_sensor.md](camera_sensor.md)).

## Synthetic study
Two cameras (1920 × 1080 px, f = 1200 px) at (0, 0, 0) and (8000, −2000, 0) m, aimed at
the target area; the baseline scenario's 3 targets. Detector: σ_px = 1.5 px (1.25 mrad
at f = 1200), P_d = 0.9, 1 false box per frame. Every third frame is "hand-labelled"
with the true target centers. The tracker runs once with the calibrated values and once
with the true ones, paired.

Command: `uv run python examples/perception_demo.py 50 23` (31 s; 50 runs, seed 23).
Data: `docs/results/perception.json`; sample detection file of run 0:
`docs/results/perception_detections_run0.csv`.

| quantity | true | estimated (mean over 50 runs ± 95% CI) |
|---|---|---|
| bearing noise σ | 1.25 mrad | 1.240 ± 0.020 mrad |
| P_d | 0.9 | 0.909 ± 0.008 |
| false boxes per frame | 1.0 | 1.037 ± 0.032 |

- Tracking with the calibrated values is as good as with the true ones: OSPA 14.41 ± 0.56 m
  vs. 14.58 ± 0.75 m, paired difference −0.17 ± 0.38 m.
- The false-positive interval just misses the true rate (+3.7%, about 2.2 standard errors).
  A repeat on ten fresh seeds shows this was chance, not a bias (next section).
- In a single run (34 labelled frames per camera) the intervals are wide: run 0's σ for
  camera a is 1.36 mrad, 95% CI [1.15, 1.67]. Label more frames when the noise matters.

### Is the false-positive rate biased? (repeat on fresh seeds)
The calibration step alone (same cameras, detector, labels and random streams; no
tracking) on ten fresh seeds, 50 runs each. The synthetic `origin` column also gives the
number of false boxes actually present in the labelled frames, which splits the error
into the matching (a bias) and the draw of false boxes (chance). On seed 23 the script
reproduces the 1.037 above exactly.

Command: `uv run python examples/perception_fp_seeds.py 50 2 52 53 54 55 56 57 58 59 60 61`
→ `docs/results/perception_fp_seeds.json`.

| quantity (per frame) | mean over 500 runs ± 95% CI |
|---|---|
| estimated false boxes (true rate 1.0) | 0.992 ± 0.010 |
| estimated − actually present | −0.0001 ± 0.0001 |
| actually present − 1.0 | −0.008 ± 0.010 |

- **No bias.** The pooled estimate covers the true rate, and the ten seed means
  (0.955 to 1.019) scatter on both sides of it; 8 of the 10 per-seed intervals contain
  1.0 (the two misses are below it, seed 23's was above).
- **The matching is not the error source.** The estimate equals the number of false
  boxes actually present in nearly every run: with a 15 px gate and 1.5 px noise, a true
  box is never left unmatched, and a false box is taken by a label only when it lands
  within 15 px of a missed target (−0.0001 per frame). The spread of the estimate is the
  Poisson spread of the false boxes themselves: with 68 labelled frames per run (34 per
  camera), one run's estimate has a standard error of √(1/68) ≈ 0.12.
- P_d behaves the same way: 0.898 ± 0.003 pooled (true 0.9), estimate − actual
  detection fraction +0.0001 ± 0.0001.

![Perception demo](../media/perception_demo.gif)

*Camera a, run 0: detector boxes (black: from a target, grey: false) and the confirmed
tracks projected into the image.*

## With a real detector and video
1. Run the detector on both cameras' frames and write the CSV format above.
2. Hand-label the target centers on a sample of frames (e.g. every 10th).
3. Calibrate (`calibration.calibrate`), build the sensors with the estimates
   (`PinholeCamera.sensor`) and run `pipeline.track_detections`.

## Limitations
- The synthetic labels are perfect; real hand labels have their own pixel error, which
  adds to the estimated noise (subtract its variance if it is known).
- Box-center noise is assumed Gaussian, independent between frames and the same over the
  whole image; real detectors have biased, size-dependent and correlated errors.
- The cameras' intrinsics and poses are assumed known exactly (no lens distortion, no roll);
  a real setup needs camera calibration first.
- The field of view handed to the tracker is the angular rectangle of the image's edge
  midpoints, a slight approximation at the corners.
