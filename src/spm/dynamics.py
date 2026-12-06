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
