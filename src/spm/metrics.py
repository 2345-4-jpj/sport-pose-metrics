"""Signal construction, repetition detection and per-repetition metrics."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .angles import (
    angle_at,
    circular_range,
    heading_deg,
    frontal_angle_from_horizontal,
    frontal_deviation_deg,
    relative_height,
    tilt_from_horizontal,
    tilt_from_vertical,
    twist_deg,
    unstable_wrap_frames,
)


def compute_signals(frames, spec: dict) -> pd.DataFrame:
    """Build a per-frame angle table from extracted poses.

    Column layout: ``frame``, ``time``, then for every signal declared in
    ``spec["signals"]`` either ``<name>`` (single-valued, for tilts) or
    ``<name>_l`` / ``<name>_r`` / ``<name>`` (joint angles, where the bare name
    is the mean of the available sides). A ``primary`` column mirrors the signal
    named by ``spec["primary"]`` and is what repetition detection runs on.
    """
    rows: List[dict] = []
    for f in frames:
        row = {"frame": f.frame, "time": f.time}
        for sig_name, sig in spec.get("signals", {}).items():
            kind = sig.get("type", "joint_angle")
            if kind == "joint_angle":
                for side, suffix in (("left", "_l"), ("right", "_r")):
                    triple = sig.get(side)
                    if not triple:
                        continue
                    pts = [f.coords.get(j) for j in triple]
                    row[sig_name + suffix] = (
                        float("nan")
                        if any(p is None for p in pts)
                        else angle_at(*pts)
                    )
            elif kind == "tilt":
                a = f.coords.get(sig["a"])
                b = f.coords.get(sig["b"])
                if a is None or b is None:
                    row[sig_name] = float("nan")
                else:
                    axis = sig.get("axis", "vertical")
                    row[sig_name] = (
                        tilt_from_vertical(a, b)
                        if axis == "vertical"
                        else tilt_from_horizontal(a, b)
                    )
            elif kind == "heading":
                a_l, a_r = (f.coords.get(j) for j in sig["a"])
                if a_l is None or a_r is None:
                    row[sig_name] = float("nan")
                else:
                    row[sig_name] = heading_deg(a_l, a_r)
            elif kind == "twist":
                a_l, a_r = (f.coords.get(j) for j in sig["a"])
                b_l, b_r = (f.coords.get(j) for j in sig["b"])
                if any(p is None for p in (a_l, a_r, b_l, b_r)):
                    row[sig_name] = float("nan")
                else:
                    row[sig_name] = twist_deg(a_l, a_r, b_l, b_r)
            elif kind == "frontal_tilt":
                a = f.coords.get(sig["a"])
                b = f.coords.get(sig["b"])
                row[sig_name] = (
                    float("nan")
                    if a is None or b is None
                    else frontal_angle_from_horizontal(a, b)
                )
            elif kind == "fppa":
                for side, suffix in (("left", "_l"), ("right", "_r")):
                    triple = sig.get(side)
                    if not triple:
                        continue
                    pts = [f.coords.get(j) for j in triple]
                    row[sig_name + suffix] = (
                        float("nan")
                        if any(p is None for p in pts)
                        else frontal_deviation_deg(*pts)
                    )
            elif kind == "height_ratio":
                upper = f.coords.get(sig["upper"])
                lower = f.coords.get(sig["lower"])
                ref_a, ref_b = (f.coords.get(j) for j in sig["ref"])
                if any(p is None for p in (upper, lower, ref_a, ref_b)):
                    row[sig_name] = float("nan")
                else:
                    row[sig_name] = relative_height(upper, lower, ref_a, ref_b)
            else:
                raise ValueError(f"unknown signal type: {kind!r}")
        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    for sig_name in spec.get("signals", {}):
        sides = [c for c in (f"{sig_name}_l", f"{sig_name}_r") if c in df.columns]
        if sides and sig_name not in df.columns:
            df[sig_name] = df[sides].mean(axis=1, skipna=True)

    primary = spec["primary"]
    if primary not in df.columns:
        raise KeyError(f"primary signal {primary!r} was not produced by the spec")
    df["primary"] = df[primary]
    return df


def detect_reps(
    df: pd.DataFrame,
    up_threshold: float,
    down_threshold: float,
    smooth_frames: int = 5,
    min_rep_sec: float = 0.6,
    min_amplitude: float = 25.0,
    max_rep_sec: float | None = None,
    primary: str = "primary",
) -> List[Dict[str, float]]:
    """Detect repetitions with a two-state hysteresis machine.

    The primary angle must fall below ``down_threshold`` (bottom position) and
    rise back above ``up_threshold`` (top position) for a repetition to count.
    The gap between the two thresholds is the hysteresis band: it stops noise
    around a single threshold from producing phantom reps.

    ``max_rep_sec`` rejects segments that are too long to be one repetition.
    It exists because a real clip produced a 16.7 s "repetition": the arm went
    down and only came back up 17 seconds later, and without an upper bound the
    whole idle stretch was reported as one movement.
    """
    if primary not in df.columns or df.empty:
        return []

    series = df[primary].astype(float)
    series = series.interpolate(limit_direction="both")
    fill = float(series.mean()) if series.notna().any() else 0.0
    series = series.fillna(fill)
    window = max(1, int(smooth_frames))
    series = series.rolling(window, center=True, min_periods=1).mean()

    values = series.to_numpy(dtype=float)
    times = df["time"].to_numpy(dtype=float)
    frame_ids = df["frame"].to_numpy()

    reps: List[Dict[str, float]] = []
    state = "up"
    last_top = 0
    bottom_i: Optional[int] = None
    bottom_v = float("nan")

    for i, v in enumerate(values):
        if not np.isfinite(v):
            continue

        if state == "up":
            if v >= up_threshold:
                last_top = i
            elif v <= down_threshold:
                state = "down"
                bottom_i, bottom_v = i, float(v)
        else:
            if bottom_i is not None and v < bottom_v:
                bottom_i, bottom_v = i, float(v)
            if v >= up_threshold:
                state = "up"
                start = last_top
                duration = float(times[i] - times[start])
                peak = float(np.nanmax(values[start : i + 1]))
                long_enough = duration <= max_rep_sec if max_rep_sec else True
                if (
                    duration >= min_rep_sec
                    and long_enough
                    and (peak - bottom_v) >= min_amplitude
                ):
                    reps.append(
                        {
                            "rep": len(reps) + 1,
                            "start_frame": int(frame_ids[start]),
                            "bottom_frame": int(frame_ids[bottom_i]),
                            "end_frame": int(frame_ids[i]),
                            "start_time": float(times[start]),
                            "bottom_time": float(times[bottom_i]),
                            "end_time": float(times[i]),
                            "depth": float(bottom_v),
                        }
                    )
                last_top = i
                bottom_i, bottom_v = None, float("nan")

    return reps


def rep_metrics(df: pd.DataFrame, rep: dict, spec: dict) -> Dict[str, float]:
    """Compute every scalar the scoring rubric may reference for one rep."""
    mask = (df["frame"] >= rep["start_frame"]) & (df["frame"] <= rep["end_frame"])
    seg = df.loc[mask]
    out: Dict[str, float] = {}
    if seg.empty:
        return out

    primary_vals = seg["primary"].astype(float)
    out["min_primary"] = float(primary_vals.min())
    out["max_primary"] = float(primary_vals.max())
    out["rom"] = out["max_primary"] - out["min_primary"]
    out["depth"] = float(rep["depth"])

    primary_name = spec["primary"]
    for sig_name in spec.get("signals", {}):
        left, right = f"{sig_name}_l", f"{sig_name}_r"
        if sig_name == primary_name and left in seg.columns and right in seg.columns:
            out["symmetry_diff"] = float((seg[left] - seg[right]).abs().mean())
        if sig_name in seg.columns:
            vals = seg[sig_name].astype(float)
            sig_type = (spec["signals"].get(sig_name) or {}).get("type", "joint_angle")
            out[f"{sig_name}_min"] = float(vals.min())
            out[f"{sig_name}_max"] = float(vals.max())
            out[f"{sig_name}_mean"] = float(vals.mean())
            if sig_type == "twist":
                # max - min is undefined on a circle; use the circular range and
                # report how often the heading estimate flipped
                out[f"{sig_name}_rom"] = circular_range(vals.dropna())
                wraps = unstable_wrap_frames(vals.dropna())
                out[f"{sig_name}_unstable_frames"] = float(wraps)
                out[f"{sig_name}_reliable"] = (
                    1.0 if wraps <= max(2, 0.02 * len(vals)) else 0.0
                )
            else:
                out[f"{sig_name}_rom"] = float(vals.max() - vals.min())

    out["descent_sec"] = float(rep["bottom_time"] - rep["start_time"])
    out["ascent_sec"] = float(rep["end_time"] - rep["bottom_time"])
    out["rep_sec"] = float(rep["end_time"] - rep["start_time"])

    # --- dynamics: peak angular velocity and kinetic-chain sequencing ------
    dynamics = spec.get("dynamics") or {}
    joints = dynamics.get("joints") or []
    if joints:
        from .dynamics import peak_velocity, sequencing

        peaks = {}
        for joint in joints:
            peak = peak_velocity(seg, joint)
            if peak["value"] is not None:
                # speed is direction-free: a left-handed swing is not a bad one.
                # The signed value is kept separately for anyone who wants the
                # direction, but the rubric compares magnitudes.
                out[f"{joint}_peak_vel"] = abs(peak["value"])
                out[f"{joint}_peak_vel_signed"] = peak["value"]
                out[f"{joint}_peak_vel_t"] = peak["time"]
                peaks[joint] = peak["time"]
        if len(peaks) >= 2:
            seq = sequencing(peaks, dynamics.get("order"))
            out["seq_span_ms"] = seq["span_ms"]
            out["seq_order"] = ">".join(seq["order"])
            out["seq_proximal_to_distal"] = (
                1.0 if seq["proximal_to_distal"] else 0.0
            ) if seq["proximal_to_distal"] is not None else float("nan")
            for joint, lag in seq["lags_ms"].items():
                out[f"{joint}_lag_ms"] = lag

    return out
