# Method and design decisions

This document explains *why* the pipeline is built the way it is, so that a reader —
or a reviewer — can check the reasoning and disagree with a specific choice instead
of the whole thing.

## 1. Pipeline

```
video
  └─ pose extraction      MediaPipe Pose, 33 landmarks, world coordinates
       └─ signals         joint angles (3 points) and tilts (2 points vs an axis)
            └─ rep segmentation   hysteresis on the primary signal
                 └─ per-rep metrics   ROM, symmetry, tempo, secondary angles
                      └─ scoring       target bands, tolerance decay, weights
                           └─ outputs   CSV / JSON / Markdown / annotated video
```

Each stage is a separate module with its own tests, and each stage's output is
written to disk, so a failure can be localised instead of guessed at.

## 2. Coordinate choice

MediaPipe returns two landmark sets:

| set | units | notes |
|---|---|---|
| `pose_landmarks` | normalised `[0,1]` image coordinates | aspect-ratio distortion |
| `pose_world_landmarks` | metres, origin between the hips | true 3D, scale-free |

Angles are computed from **world landmarks** whenever available. The reason is
concrete: an angle computed from normalised image coordinates changes when the same
pose is filmed at a different aspect ratio, because x and y are scaled differently.
That would make a score depend on the camera rather than on the athlete.

The fallback (when a MediaPipe build does not return world landmarks) multiplies by
frame width and height, which removes the aspect-ratio distortion but keeps the
perspective distortion. Results are then comparable within a session, not across
camera setups.

## 3. Angle definitions

**Joint angle** at vertex *B* for the polyline *A–B–C*:

```
θ = arccos( (BA · BC) / (|BA| |BC|) )
```

Range 0–180°. Degenerate limbs (zero length, which happens when landmarks collapse
during a tracking failure) return `nan` rather than 0 or 180, so they propagate as
missing data instead of as a plausible-looking measurement.

**Tilt** of segment *A–B* against the vertical axis:

```
θ = arccos( |v_y| / |v| )
```

0° = perfectly vertical, 90° = horizontal. The absolute value on `v_y` makes the
statistic independent of whether the coordinate system's y-axis points up or down —
which differs between image coordinates and world coordinates, and would otherwise
silently invert every posture score. Tilt against horizontal is `90° − θ`.

## 4. Repetition segmentation

Segmenting reps by "angle crossed a threshold" fails immediately on real footage:
noise around the threshold produces dozens of phantom reps per second. A hysteresis
machine with a gap between the two thresholds fixes this at the cost of one extra
parameter.

```
state = up
  if angle >= up_threshold   -> remember this as the last top position
  if angle <= down_threshold -> state = down, start tracking the bottom
state = down
  track the minimum (this is the bottom of the rep)
  if angle >= up_threshold   -> close the rep: [last_top, now], bottom = argmin
```

A candidate rep is accepted only if it also passes two guards:

- `min_rep_sec` — rejects twitches and partial movements
- `min_amplitude` — rejects oscillations that never approached the target range

The signal is smoothed with a centred rolling mean (`smooth_frames`) *before*
segmentation. Centred smoothing is used deliberately: a causal filter would shift the
detected bottom frame later than the true bottom, which would bias every tempo
measurement in one direction.

## 5. Per-rep metrics

| metric | definition | why |
|---|---|---|
| `min_primary` | minimum primary angle in the rep | depth of the movement |
| `max_primary` | maximum primary angle in the rep | full extension / lockout |
| `rom` | `max − min` | range of motion |
| `symmetry_diff` | mean of `|left − right|` over the rep | asymmetry; a mean rather than a max so a single bad frame cannot dominate |
| `descent_sec` | `t(bottom) − t(start)` | eccentric control |
| `ascent_sec` | `t(end) − t(bottom)` | concentric phase |
| `rep_sec` | `t(end) − t(start)` | total rep duration |
| `<signal>_min/max/mean` | for every secondary signal | posture, body line, etc. |

Asymmetry is measured on the *primary* signal, where left and right versions are
directly comparable. Comparing a left knee angle to a right trunk angle would be
meaningless, so that combination is not offered.

## 6. Scoring

Each rubric dimension declares a target band `[lo, hi]`, a tolerance, and a weight:

```
if lo <= v <= hi:      score = 100
else:                  score = 100 * max(0, 1 - distance_outside_band / tolerance)
```

Session score is the weighted mean over dimensions, then the mean over reps.
Dimensions whose metric is missing (a joint never became visible, say) are dropped
from both the numerator and the weight total — they do not silently score zero,
which would punish the athlete for a camera problem.

**Why a band and not a target value.** Depth is not "better the deeper"; past a
point, additional depth changes the exercise. A band encodes "acceptable range"
rather than "more is better" and forces the author of the rubric to state what the
range should be.

**Why linear decay.** It is the simplest function that is monotone, bounded, and
auditable: a reader can reconstruct any score from the value and two numbers in the
config. A learned scorer may be better eventually, but it cannot yet be argued with.

## 7. Known limitations

These are stated plainly because they define what the tool may be used to claim.

1. **2D projection loss.** A single camera cannot see knee valgus (medio-lateral
   collapse) from a side view, or sagittal depth from a front view. Each view
   measures a different subset of the movement.
2. **No calibration.** World landmarks are metrically sensible but not calibrated to
   a known scale, so absolute distances are less trustworthy than angles. This is
   why the rubric is built on angles.
3. **Occlusion.** A limb behind the torso is interpolated by MediaPipe and its angle
   is unreliable. Visibility is stored but not yet used to weight the score.
4. **Single subject.** MediaPipe Pose tracks one body; group settings require a
   different (multi-person) model.
5. **Thresholds are not validated.** The bands in `configs/movements.yaml` are
   plausible starting points informed by common coaching cues, not results of a
   reliability study. **Replacing them with values derived from data is the next
   research step**, and the reason the config is separated from the code.
6. **Score is ordinal, not absolute.** It is meaningful for within-subject trends
   over time, and for comparing a subject against their own baseline. It is not a
   percentile against a population.

## 8. Next steps that would make this a study

1. Recruit *n* participants, film each twice (test–retest) to bound measurement error.
2. Have two experienced coaches rate the same clips on the same four dimensions.
3. Report intraclass correlation between the pipeline and the raters, and between
   raters, per dimension.
4. Only then tune the target bands — thresholds derived from inter-rater agreement
   are defensible; thresholds picked by intuition are not.

This ordering (measure reliability first, then tune) is what separates a tool from a
measurement instrument.

## 9. Angular velocity, sequencing, and what frame rate destroys

For a cyclic movement such as a squat the joint angles carry most of the
information. For a striking movement such as an overhead badminton swing they do
not: the interesting quantities are how fast each segment turned and in what
order. `src/spm/dynamics.py` adds both.

**Angular velocity** is a first difference of the angle signal divided by the
sample interval, smoothed with a short centred window. Differences are wrapped to
(−180, 180] so that a circular signal (trunk twist) crossing the wrap point does
not register as a 350° jump.

**Sequencing** takes the timestamp of each joint's peak angular velocity and sorts
them. In a well-executed overhead strike the peaks arrive proximal to distal —
pelvis, trunk, upper arm, forearm. An inverted order, or a set of peaks that land
within one sample of each other, is the signature of the arm doing work the trunk
should have done. The report gives the observed order, the span from first to last
peak, and each joint's lag behind the first.

**Trunk twist** is measured as the change in heading between the pelvis segment
and the shoulder segment in the horizontal plane. This is the one measurement that
genuinely requires 3D landmarks: from 2D image coordinates a rotation about the
vertical axis is almost invisible, which is why a single side-view camera cannot
see trunk rotation at all.

### Measured frame-rate sensitivity

`scripts/framerate_study.py` extracts the pose track once at full rate, then
re-runs the measurement chain on every N-th frame while keeping the real
timestamps. On the 30 fps squat clip in `videos/`:

| effective fps | sample interval | depth (min knee angle) | peak knee angular velocity | sequencing span |
|---|---|---|---|---|
| 30.1 | 33 ms | 58.5° | 266.6 °/s | 111 ms |
| 15.0 | 66 ms | 58.6° | 226.0 °/s (−15.2%) | 89 ms |
| 7.5  | 133 ms | 58.6° | 176.9 °/s (−33.6%) | 489 ms |

Two conclusions follow, and they are the reason this section exists:

1. **Static angles survive low frame rates; rates do not.** Depth moved by 0.2°,
   peak velocity lost a third of its value. Any study that reports angular
   velocity must state its frame rate, and any comparison between two clips must
   use the same one.
2. **Timing is the first thing to break.** The sequencing span went from 111 ms to
   489 ms — a four-fold error in the quantity that describes coordination.

These numbers are a *lower bound* on the error: the simulation resamples an
already-captured track, whereas a camera genuinely recording at 30 fps also
carries more motion blur per frame, which degrades landmark accuracy further.

Practical rule adopted by this project: **angles from 30 fps, velocities and
sequencing from 60–120 fps or not at all.**

## 10. Two camera positions, two disjoint sets of variables

A single camera projects the body onto a plane. Which plane it sees is decided
by where the camera stands, and that decision is not cosmetic: it selects which
measurements exist at all.

| | side view (sagittal) | front / rear view (frontal) |
|---|---|---|
| visible | knee flexion, hip flexion, elbow flexion, trunk forward lean | knee valgus, pelvic obliquity, lateral trunk lean, left-right symmetry |
| invisible | knee valgus, pelvic obliquity | knee flexion, squat depth |
| depth proxy | the joint angle itself | normalised hip height |

Depth is the clearest example. A side view reads depth off the knee angle. A rear
view cannot: the knee bends in a plane perpendicular to the image and the angle
barely changes across a full squat. What a rear view does see is the pelvis
dropping, so `squat_rear` uses the vertical distance from hip to ankle in units
of torso length — a quantity that is invariant to camera direction because the
vertical axis is the same from everywhere.

**Frontal plane projection angle (FPPA).** The knee deviation from the hip-ankle
line, projected onto the frontal plane, is the standard screening measure for
dynamic knee valgus. It is defined only in that plane. Computing it from a side
view does not produce a noisy version of the right answer — it produces a large
number that is entirely an artefact of flexion being projected sideways. Measured
here on a side-view squat clip, the FPPA median came out at 41.7 deg, which is
not a valgus angle; it is the squat itself seen from the wrong side.

**Hence the view check.** The pipeline estimates the camera direction from the
pelvis line: seen from the front or back the hip line lies across the image
(0 deg from horizontal), seen from the side it points into the screen (90 deg).
Each movement declares the view it requires, and a mismatch produces a warning
rather than a score. The check is crude — it assumes the subject is roughly
upright and facing the camera or perpendicular to it — but it catches the exact
failure that matters, because a silently wrong number is worse than no number.

Measured on the same side-view squat clip:

| movement config | primary signal | reps found | notes |
|---|---|---|---|
| `squat` | knee angle | 3 | correct for this view |
| `squat_rear` | normalised hip height | 3 | same count; vertical displacement is view-invariant |
| `squat_rear` frontal metrics | FPPA, pelvic tilt | — | warned as unusable; the score is withheld from interpretation |

That the rep count agrees across both configs while the frontal metrics disagree
is the point: some quantities survive a change of viewpoint and some do not, and
the tool should say which is which instead of averaging over the difference.
