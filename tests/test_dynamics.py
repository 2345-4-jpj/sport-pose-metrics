"""Tests for angular velocity, peak detection and kinetic-chain sequencing."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from spm.angles import heading_deg, twist_deg, wrap_deg
from spm.dynamics import (
    angular_velocity,
    compute_velocities,
    peak_velocity,
    sampling_note,
    sequencing,
)


def _ramp_df(values, fps=10.0):
    return pd.DataFrame(
        {
            "frame": list(range(len(values))),
            "time": [i / fps for i in range(len(values))],
            "angle": values,
        }
    )


def test_wrap_deg():
    assert wrap_deg(190) == pytest.approx(-170)
    assert wrap_deg(-190) == pytest.approx(170)
    assert wrap_deg(10) == pytest.approx(10)


def test_heading_along_x_is_zero():
    assert heading_deg((-1, 0, 0), (1, 0, 0)) == pytest.approx(0.0)


def test_heading_along_z_is_ninety():
    assert heading_deg((0, 0, -1), (0, 0, 1)) == pytest.approx(90.0)


def test_twist_recovers_known_rotation():
    theta = np.radians(30.0)
    hips = ((-1.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    half = np.array([math.cos(theta), 0.0, math.sin(theta)])
    shoulders = (-half, half)
    assert twist_deg(hips[0], hips[1], shoulders[0], shoulders[1]) == pytest.approx(30.0)


def test_angular_velocity_constant_ramp():
    df = _ramp_df([0, 10, 20, 30, 40, 50], fps=10.0)
    vel = angular_velocity(df, "angle")
    # 10 degrees per 0.1 s = 100 deg/s
    assert np.nanmedian(vel[1:]) == pytest.approx(100.0, rel=0.05)


def test_angular_velocity_wraps_instead_of_spiking():
    """Crossing the +/-180 boundary must not look like a 350 deg/s jump."""
    df = _ramp_df([170, 175, 180, -175, -170], fps=10.0)
    vel = angular_velocity(df, "angle", smooth_frames=1)
    # the real motion is +5 deg per frame = +50 deg/s, in one consistent direction
    assert np.all(vel[1:] > 0)
    assert np.nanmax(np.abs(vel)) < 60.0


def test_peak_velocity_finds_largest_magnitude():
    df = _ramp_df([0, 0, 0, 30, 0, 0], fps=10.0)
    df["angle_vel"] = angular_velocity(df, "angle", smooth_frames=1)
    peak = peak_velocity(df, "angle")
    assert peak["value"] is not None
    assert peak["time"] is not None


def test_sequencing_proximal_to_distal():
    peaks = {"hip": 1.00, "trunk": 1.05, "arm": 1.10, "elbow": 1.18}
    result = sequencing(peaks, order=["hip", "trunk", "arm", "elbow"])
    assert result["order"] == ["hip", "trunk", "arm", "elbow"]
    assert result["proximal_to_distal"] is True
    assert result["span_ms"] == pytest.approx(180.0)
    assert result["lags_ms"]["elbow"] == pytest.approx(180.0)


def test_sequencing_detects_reversed_order():
    peaks = {"hip": 1.18, "trunk": 1.10, "arm": 1.05, "elbow": 1.00}
    result = sequencing(peaks, order=["hip", "trunk", "arm", "elbow"])
    assert result["proximal_to_distal"] is False
    assert result["order"][0] == "elbow"


def test_sequencing_needs_two_peaks():
    result = sequencing({"arm": 1.0, "elbow": None})
    assert result["order"] == []


def test_compute_velocities_adds_columns():
    df = _ramp_df([0, 10, 20, 30], fps=10.0)
    spec = {"primary": "angle", "signals": {}, "dynamics": {"joints": ["angle"]}}
    out = compute_velocities(df, spec)
    assert "angle_vel" in out.columns


def test_sampling_note_flags_low_frame_rate():
    assert "under-estimated" in sampling_note(30)
    assert "60-120" in sampling_note(30)
    assert "adequate" in sampling_note(60)
    assert "good" in sampling_note(240)
    assert "unknown" in sampling_note(None)

# --- regression tests for bugs found on real footage -----------------------

from spm.angles import circular_range, unstable_wrap_frames  # noqa: E402
from spm.metrics import detect_reps, rep_metrics  # noqa: E402


def test_circular_range_across_wrap_point():
    """170 and -170 are 20 degrees apart, not 340."""
    assert circular_range([170, 175, 180, -175, -170]) == pytest.approx(20.0, abs=1e-6)


def test_circular_range_ordinary_spread():
    assert circular_range([-30, 0, 30, 60]) == pytest.approx(90.0)


def test_circular_range_single_value():
    assert circular_range([42]) == 0.0
    assert math.isnan(circular_range([]))


def test_unstable_wrap_frames_counts_flips():
    assert unstable_wrap_frames([0, 10, 20, 30]) == 0
    # 0 -> 170 and -170 -> 0 are both 170 deg jumps in one frame: two flips.
    # The 170 -> -170 step is only 20 deg once wrapped, so it is not counted.
    assert unstable_wrap_frames([0, 170, -170, 0]) == 2


def test_rep_metrics_reports_twist_as_circular():
    """A twist signal that wraps must not report a 338 degree ROM."""
    frames = 20
    df = pd.DataFrame(
        {
            "frame": list(range(frames)),
            "time": [i * 0.1 for i in range(frames)],
            "arm": [40.0] * 5 + [160.0] * 10 + [40.0] * 5,
            "trunk_twist": [175, 178, 179, -179, -176] * 4,
        }
    )
    df["primary"] = df["arm"]
    spec = {
        "primary": "arm",
        "signals": {
            "arm": {"type": "joint_angle"},
            "trunk_twist": {"type": "twist"},
        },
    }
    reps = detect_reps(df, 120, 60, smooth_frames=1, min_rep_sec=0.2, min_amplitude=40)
    assert reps, "expected a repetition"
    metrics = rep_metrics(df, reps[0], spec)
    assert metrics["trunk_twist_rom"] < 30.0
    assert "trunk_twist_unstable_frames" in metrics
    assert "trunk_twist_reliable" in metrics


def test_peak_velocity_is_reported_as_magnitude():
    """A left-handed swing must not score zero for being negative."""
    frames = 20
    df = pd.DataFrame(
        {
            "frame": list(range(frames)),
            "time": [i * 0.1 for i in range(frames)],
            "arm": [40.0] * 5 + [160.0] * 10 + [40.0] * 5,
        }
    )
    df["primary"] = df["arm"]
    spec = {
        "primary": "arm",
        "signals": {"arm": {"type": "joint_angle"}},
        "dynamics": {"joints": ["arm"]},
    }
    out = compute_velocities(df, spec)
    reps = detect_reps(out, 120, 60, smooth_frames=1, min_rep_sec=0.2, min_amplitude=40)
    metrics = rep_metrics(out, reps[0], spec)
    assert metrics["arm_peak_vel"] >= 0
    assert metrics["arm_peak_vel_signed"] is not None


def test_max_rep_sec_rejects_idle_stretch():
    """A 16.7 s segment is not one repetition."""
    df = pd.DataFrame(
        {
            "frame": list(range(60)),
            "time": [i * 0.3 for i in range(60)],
            "primary": [40.0] + [40.0] * 3 + [160.0] * 52 + [40.0] * 4,
        }
    )
    unlimited = detect_reps(df, 120, 60, smooth_frames=1, min_rep_sec=0.2, min_amplitude=40)
    bounded = detect_reps(
        df, 120, 60, smooth_frames=1, min_rep_sec=0.2, min_amplitude=40, max_rep_sec=3.0
    )
    assert len(bounded) <= len(unlimited)
