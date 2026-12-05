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
