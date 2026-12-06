# sport-pose-metrics

[![ci](https://github.com/2345-4-jpj/sport-pose-metrics/actions/workflows/ci.yml/badge.svg)](https://github.com/2345-4-jpj/sport-pose-metrics/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![python](https://img.shields.io/badge/python-3.9--3.12-blue.svg)](pyproject.toml)

**Markerless movement-quality assessment from a single video.**

Given a clip of someone squatting or doing push-ups, this tool tracks the body with
MediaPipe, computes joint-angle signals, detects each repetition, scores every rep
against an explicit rubric, and writes a report plus an annotated video.

Created for research on *AI-supported physical education and sports performance*:
the goal is to turn a cheap camera into a measurable assessment instrument, so that
movement quality can be tracked over time without a motion-capture laboratory.

> **涓枃绠€浠?*锛氭湰椤圭洰鐢ㄦ櫘閫氭墜鏈鸿棰戝仛鍔ㄤ綔璐ㄩ噺璇勪及銆侻ediaPipe 鎻愬彇涓夌淮楠ㄩ鍏抽敭鐐?鈫?> 璁＄畻鍏宠妭瑙掑害鏇茬嚎 鈫?璇嗗埆姣忎竴娆￠噸澶嶅姩浣?鈫?鎸夊彲閰嶇疆鐨勮瘎鍒嗙粏鍒欐墦鍒?鈫?杈撳嚭鏍囨敞瑙嗛銆?> 閫愬抚鏁版嵁銆侀€愭閲嶅鏁版嵁鍜屼竴浠芥姤鍛娿€傛墍鏈夐槇鍊奸兘鍐欏湪 YAML 閲岋紝鍙互杩芥函銆佸彲浠ユ敼銆?> 閫傜敤浜庝綋鑲叉暀瀛﹀姩浣滃弽棣堛€佽缁冭礋鑽蜂笌鍔ㄤ綔璐ㄩ噺鐩戞祴銆佸悍澶嶈缁冧緷浠庢€ц褰曠瓑鍦烘櫙銆?
---

## Why this exists

Markerless pose estimation is mature enough to run on a laptop, but turning raw
landmarks into a *decision a teacher or coach can act on* is still non-trivial. The
gap is not the network 鈥?it is the layer above it: which angles mean what, how a
repetition is segmented, how asymmetry is quantified, and how a threshold becomes a
score that someone can trust or argue with.

This project builds that layer, keeps every threshold in one auditable config file,
and reports enough raw data that a reviewer can disagree with the conclusions.

## Features

- **3D landmarks first.** Uses MediaPipe *world* landmarks (metres, hip-centred) for
  angle maths; falls back to aspect-corrected image coordinates when unavailable.
  Normalised image coordinates are deliberately not used for angles, because they
  distort under non-square aspect ratios.
- **Orientation-independent geometry.** Tilt is measured against the vertical axis
  using the absolute vertical component, so it does not matter whether a coordinate
  system has *y* pointing up (world) or down (image).
- **Explicit repetition segmentation.** A two-state hysteresis machine with a gap
  between the up and down thresholds, which stops noise around a single threshold
  from generating phantom reps.
- **Declarative rubric.** Depth, symmetry, tempo and posture are defined as
  target bands with tolerances and weights in `configs/movements.yaml`.
- **Auditable outputs.** Per-frame table, per-rep table, JSON, Markdown report,
  annotated video, signal plot.
- **Angular velocity and kinetic-chain sequencing.** For striking movements the
  angle is not the point — the rate of change and the *order* of joint peaks is.
  `dynamics` in the config adds peak angular velocity per joint plus a
  proximal-to-distal check (pelvis → trunk → arm → forearm).
- **Frame-rate sensitivity study.** `scripts/framerate_study.py` re-runs the whole
  measurement chain at 1/N of the capture rate and reports how much the numbers
  move. On a squat clip, dropping 30 → 7.5 fps changed measured peak knee angular
  velocity by **−34%** while the measured depth changed by **0.2°**.
- **Testable core.** Geometry, segmentation, scoring and dynamics are pure
  NumPy/pandas and unit tested without a camera, a video file, or MediaPipe installed.

## Movements included

| key | camera | what it measures |
|---|---|---|
| `squat` | side | depth, symmetry, tempo, trunk lean (to parallel) |
| `squat_deep` | side | same, full-depth barbell standard (below parallel) |
| `pushup` | side | elbow depth, shoulder–hip–ankle body line, symmetry, tempo |
| `badminton_smash` | side or front 45° | swing range, elbow extension at contact, trunk–pelvis rotation, peak arm angular velocity, sequencing |
| `squat_rear` | front or rear | knee valgus (frontal plane projection angle), pelvic obliquity, lateral lean, depth as normalised hip height |
| `badminton_rear` | front or rear | wrist height above shoulder at contact, elbow extension, lateral trunk lean, swing speed |

**The two camera positions are not interchangeable.** A side view cannot see knee
valgus or pelvic obliquity; a rear view cannot see knee flexion or squat depth.
The faces of the body are disjoint, so each movement declares the view it needs
(`view: sagittal` or `view: frontal`) and the pipeline checks the footage against
it, warning when they disagree:

```
WARNING: this movement expects a front or rear view, but the pelvis line points
64 deg away from the image horizontal — the clip looks side-on, so knee valgus,
pelvic obliquity and lateral lean are not measurable here
```

Without that check a mismatched pair silently scores zero, which looks like a
result rather than a mistake.

Every threshold lives in `configs/movements.yaml` and every one of them is a
placeholder until it has been checked against real data. Several have already
been corrected that way; the history is written in the comments next to them.

## Install

Requires **Python 3.9鈥?.12** (MediaPipe wheels lag behind the newest CPython).

```bash
git clone https://github.com/2345-4-jpj/sport-pose-metrics.git
cd sport-pose-metrics
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Quick start

```bash
# list available movements
spm --list-movements

# analyse a clip
spm --video examples/squat_side.mp4 --movement squat --out results/squat

# same thing without the CLI entry point
python -m spm.cli --video examples/squat_side.mp4 --movement squat --out results/squat
```

Outputs in `results/squat/`:

| file | content |
|---|---|
| `report.md` | human-readable report with per-rep scores |
| `report.json` | the same data, machine-readable |
| `per_frame.csv` | every signal at every frame |
| `per_rep.csv` | one row per repetition |
| `signals.png` | angle curves with detected reps shaded |
| `annotated.mp4` | skeleton overlay with live angles |

## Filming protocol (this matters more than the model)

The numbers are only as good as the footage:

1. **Side view, 3鈥? m away**, camera roughly at hip height, perpendicular to the
   sagittal plane.
2. **Whole body in frame** at every point of the movement, feet included.
3. **Even lighting**, contrasting clothing against the background.
4. **Fixed camera**, no panning or zooming.
5. **One person in frame** 鈥?MediaPipe Pose tracks a single body.

## Configuration

Everything tunable lives in `configs/movements.yaml`. Adding a new movement means
adding a block: a primary signal for segmentation, a set of signals, and a rubric.

```yaml
movements:
  lunge:
    label: "Lunge"
    primary: knee
    reps: { up_threshold: 160, down_threshold: 100, smooth_frames: 5, min_rep_sec: 0.6 }
    signals:
      knee: { type: joint_angle, left: [hip_l, knee_l, ankle_l], right: [hip_r, knee_r, ankle_r] }
      trunk: { type: tilt, axis: vertical, a: shoulder_mid, b: hip_mid }
    rubric:
      depth: { metric: min_primary, target: [75, 110], tolerance: 20, weight: 0.5 }
```

See [`docs/METHOD.md`](docs/METHOD.md) for the rationale behind each threshold and a
list of the method's known limitations.

## Testing

```bash
pytest -q
```

The suite covers angle geometry, tilt orientation independence, scoring band
behaviour, hysteresis segmentation (including shallow-oscillation and too-short
rejection), and the full signal 鈫?rep 鈫?score path on synthetic landmarks.

## Roadmap

- [ ] Frontal-view variant with knee valgus (medio-lateral knee displacement)
- [ ] Temporal normalisation so reps of different tempo can be compared
- [ ] Reliability study: inter-rater agreement against a human coach's ratings
- [ ] Batch mode for a whole session directory
- [ ] Optional 2D fallback and confidence-weighted angles

## Disclaimer

Intended for research and training feedback. Scores are produced by a fixed rubric
and are **not** a clinical or diagnostic assessment.

## License

MIT 鈥?see [`LICENSE`](LICENSE).

## Load path and power flow

Two analyses answer the question "where does the force go", from opposite ends.

**`scripts/load_transfer.py` — lever arms.** For a movement supported at fixed
contacts (push-up, squat, plank), each joint is levered against the support that
loads it: the left arm and left leg against the left hand or foot, the right
against the right, the trunk against the midpoint. The reported quantity is the
horizontal distance from the joint to that support's vertical line, in torso
lengths. Force is a constant in this comparison, so the moment about a joint
changes only because the lever arm changes — which makes the transfer of load
across a joint a purely geometric, exactly measurable event. Outputs a coloured
video, a two-panel chart (lever arms and each joint's share), and a Markdown/HTML
report.

**`scripts/power_flow.py` — angular speed.** For a striking movement
(badminton, throwing, kicking) the levers are the wrong model: the athlete's feet
move constantly, so a changing lever arm means "the player moved", not "the load
moved". What transfers in a strike is rotation. This script colours four limbs,
the pelvis and the trunk by the angular speed of the joint driving each segment,
and reports the order in which those segments peak.

Both set `--contacts` / `--explain` style options and both write their numbers to
a report rather than onto the video, because a clip covered in labels is harder
to read than the movement itself.

### Limits, stated up front

- Lever arms assume the support force is vertical and the movement is
  quasi-static. Fine for a slow push-up, wrong for a fast strike.
- Above the hip in a two-support stance both reactions act and partly cancel, so
  the trunk figure is a distance to one reference line, not a net moment.
- Angular speed is not muscle force, and the racket is not tracked: if the
  `--racket` overlay is enabled it is an extrapolation of the forearm.
- Broadcast footage with a small subject defeats all of this. If the athlete is
  under about a quarter of the frame height, landmark error dominates every
  quantity below and the correct response is to film closer, not to tune
  parameters.

### Pose backend

`extract_pose` uses MediaPipe's legacy 33-landmark front end. The Tasks API
(`PoseLandmarker`) would give better landmarks on crowded frames, but on Windows
it resolves `model_asset_path` against its own package directory and refuses
absolute paths, so it could not be loaded in this environment. RTMPose was
evaluated and its weight host was unreachable. Complexity levels 0, 1 and 2 were
compared on the same clip and agreed within 10 px, so the remaining error is a
property of the footage, not of the checkpoint. If you want the Tasks backend,
download the model and patch `_model_path_for_mediapipe` appropriately:

```
https://storage.googleapis.com/mediapipe-models/pose_landmarker/
pose_landmarker_full/float16/latest/pose_landmarker_full.task
```
