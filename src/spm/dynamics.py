"""Angular velocity, peak detection and proximal-to-distal sequencing.

A single joint angle describes a pose; the rate at which it changes describes
the movement. For fast, whole-body actions such as an overhead badminton swing
the interesting quantities are not the angles at all but:

* **peak angular velocity** of each segment (how fast it turned), and
* **the order in which those peaks occur** (the kinetic chain).

In a well-executed overhead strike the peaks arrive proximally to distally:
pelvis, then trunk, then upper arm, then forearm. An inverted or compressed
order is the classic signature of a technique problem — "arming the shot",
where the arm does the work the trunk should have done.

Frame rate bounds what can be measured here. A 0.2 s swing sampled at 30 fps
gives six samples, so a peak lasting two frames is under-sampled and its
magnitude is biased low. At 120 fps the same event has twenty-four samples.
This is why :mod:`spm.dynamics` reports the sampling interval alongside every
velocity, and why `scripts/framerate_study.py` exists.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .angles import wrap_deg
from statistics import median


def angular_velocity(df: pd.DataFrame, column: str, smooth_frames: int = 3) -> np.ndarray:
    """Central-difference angular velocity of ``column``, in degrees per second.

    Differences are wrapped to (-180, 180] so circular signals (trunk twist)
    do not produce a spurious 350 deg jump when they cross the wrap point.
    """
    if column not in df.columns:
        raise KeyError(f"no such signal: {column}")
    values = df[column].to_numpy(dtype=float)
    times = df["time"].to_numpy(dtype=float)

    delta = np.diff(values, prepend=values[0])
    delta = wrap_deg(delta)
    dt = np.diff(times, prepend=times[0])
    dt = np.where(dt > 0, dt, np.nan)

    with np.errstate(invalid="ignore", divide="ignore"):
        velocity = delta / dt
    velocity[0] = 0.0

    series = pd.Series(velocity)
    if smooth_frames and smooth_frames > 1:
        series = series.rolling(int(smooth_frames), center=True, min_periods=1).mean()
    return series.to_numpy(dtype=float)


def compute_velocities(df: pd.DataFrame, spec: dict, smooth_frames: int = 3) -> pd.DataFrame:
    """Add ``<signal>_vel`` columns for every joint listed in ``spec['dynamics']``."""
    dynamics = spec.get("dynamics") or {}
    for joint in dynamics.get("joints", []):
        if joint in df.columns:
            df[f"{joint}_vel"] = angular_velocity(df, joint, smooth_frames)
    return df


def peak_velocity(segment: pd.DataFrame, column: str) -> Dict[str, Optional[float]]:
    """Largest-magnitude velocity in a segment, with its timestamp."""
    vel_col = f"{column}_vel"
    if vel_col not in segment.columns or segment.empty:
        return {"value": None, "time": None}
    values = segment[vel_col].to_numpy(dtype=float)
    if not np.isfinite(values).any():
        return {"value": None, "time": None}
    idx = int(np.nanargmax(np.abs(np.nan_to_num(values, nan=0.0))))
    return {
        "value": float(values[idx]),
        "time": float(segment["time"].to_numpy(dtype=float)[idx]),
    }


def sequencing(
    peaks: Dict[str, Optional[float]],
    order: Optional[List[str]] = None,
) -> Dict[str, object]:
    """Summarise the order in which joint velocity peaks occur.

    ``peaks`` maps joint name to peak time. Returns the observed order, the
    span in milliseconds from the first to the last peak, and the delay of each
    joint relative to the first. A positive delay for every joint after the
    first is what proximal-to-distal sequencing looks like.
    """
    available = {k: v for k, v in peaks.items() if v is not None and np.isfinite(v)}
    if len(available) < 2:
        return {"order": [], "span_ms": None, "lags_ms": {}, "note": "not enough peaks"}

    ranked = sorted(available.items(), key=lambda kv: kv[1])
    first_time = ranked[0][1]
    lags = {name: round((t - first_time) * 1000.0, 1) for name, t in ranked}

    expected = list(order) if order else None
    if expected:
        observed_rank = [name for name, _ in ranked]
        expected_present = [j for j in expected if j in observed_rank]
        is_proximal_to_distal = observed_rank[: len(expected_present)] == expected_present
    else:
        is_proximal_to_distal = None

    return {
        "order": [name for name, _ in ranked],
        "span_ms": round((ranked[-1][1] - first_time) * 1000.0, 1),
        "lags_ms": lags,
        "proximal_to_distal": is_proximal_to_distal,
    }


def sampling_note(fps: Optional[float]) -> str:
    """Human-readable warning about what a given frame rate can resolve."""
    if not fps or fps <= 0:
        return "frame rate unknown"
    interval_ms = 1000.0 / fps
    if fps < 45:
        return (
            f"{fps:.0f} fps = {interval_ms:.0f} ms per sample: peak angular velocity "
            "is likely under-estimated; use 60-120 fps for fast striking movements"
        )
    if fps < 100:
        return f"{fps:.0f} fps = {interval_ms:.0f} ms per sample: adequate for most joint angles"
    return f"{fps:.0f} fps = {interval_ms:.0f} ms per sample: good temporal resolution"


def median_abs_heading(frames) -> Optional[float]:
    """Median acute angle between the pelvis line and the image horizontal.

    The pelvis spans left-to-right on the body. Seen from the front or the back
    that line lies across the image (0 deg from horizontal); seen from the side
    it points into the screen (90 deg). Reported as the acute angle so that a
    left-to-right and a right-to-left pelvis line both read as 0 — the body is
    across the image either way.

    This makes the camera's viewing direction recoverable from the data itself,
    which matters because the same clip means entirely different things
    depending on where the camera was.
    """
    from .angles import heading_deg

    values = []
    for pose_frame in frames:
        left = pose_frame.coords.get("hip_l")
        right = pose_frame.coords.get("hip_r")
        if left is None or right is None:
            continue
        value = heading_deg(left, right)
        if np.isfinite(value):
            acute = min(abs(value), 180.0 - abs(value))
            values.append(acute)
    if not values:
        return None
    return float(median(values))


def view_consistency(declared: Optional[str], median_heading: Optional[float]) -> Optional[str]:
    """Warn when the clip was filmed from a view the movement config cannot use.

    ``frontal`` configs measure knee valgus, pelvic obliquity and lateral lean,
    all of which collapse to noise on a side view. ``sagittal`` configs measure
    flexion angles, which collapse to noise on a front or rear view. A config
    silently scoring zero because the camera was in the wrong place is the most
    expensive kind of mistake: it looks like a result.

    The tolerance is 30 deg, not 45. A segment filmed at angle theta to the image
    plane is foreshortened by cos(theta): at 30 deg that is 13%, at 41 deg it is
    25%, and 25% of a limb length turns into a systematically short limb and an
    arm angle that never reaches its true range. Measured on a clip shot at
    40.9 deg, the thigh came out at 0.73 of torso against an expected 0.8-1.0 —
    which is cos(40.9) = 0.756 to within measurement error. The threshold exists
    to catch exactly that, so it has to be tight enough to fire before the
    foreshortening becomes the dominant error.
    """
    if not declared or median_heading is None:
        return None
    heading = median_heading
    if declared == "frontal" and heading > 30.0:
        return (
            "this movement expects a front or rear view, but the pelvis line points "
            f"{heading:.0f} deg away from the image horizontal — the clip looks side-on, "
            "so knee valgus, pelvic obliquity and lateral lean are not measurable here"
        )
    if declared == "sagittal" and heading < 60.0:
        return (
            "this movement expects a side view, but the pelvis line lies only "
            f"{heading:.0f} deg from the image horizontal — the clip is oblique, so every "
            f"limb is foreshortened by about {100 * (1 - np.cos(np.radians(heading))):.0f}% "
            "and flexion angles read short; film within 30 deg of a true side view"
        )
    return None
