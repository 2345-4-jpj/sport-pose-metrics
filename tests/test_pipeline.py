"""End-to-end tests of the signal -> reps -> metrics -> score pipeline.

These run on synthetic landmarks, so they need neither a video nor MediaPipe.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from spm.metrics import compute_signals, detect_reps, rep_metrics
from spm.pose import PoseFrame
from spm.scoring import score_rep

SPEC = {
    "primary": "knee",
    "signals": {
        "knee": {
            "type": "joint_angle",
            "left": ["hip_l", "knee_l", "ankle_l"],
            "right": ["hip_r", "knee_r", "ankle_r"],
        },
        "trunk": {"type": "tilt", "axis": "vertical", "a": "hip_mid", "b": "shoulder_mid"},
    },
}


def _pose_frame(idx: int, knee_angle_deg: float) -> PoseFrame:
    """Build a synthetic frame whose *left* knee sits at ``knee_angle_deg``."""
    theta = np.radians(knee_angle_deg)
    hip = np.array([0.0, 1.0, 0.0])
    knee = np.array([0.0, 0.0, 0.0])
    ankle = np.array([np.sin(theta), np.cos(theta), 0.0])
    coords = {
        "hip_l": hip,
        "knee_l": knee,
        "ankle_l": ankle,
        "hip_r": hip,
        "knee_r": knee,
        "ankle_r": ankle,
        "shoulder_l": np.array([0.0, 1.6, 0.0]),
        "shoulder_r": np.array([0.0, 1.6, 0.0]),
    }
    coords["hip_mid"] = (coords["hip_l"] + coords["hip_r"]) / 2.0
    coords["shoulder_mid"] = (coords["shoulder_l"] + coords["shoulder_r"]) / 2.0
    vis = {k: 1.0 for k in coords}
    return PoseFrame(frame=idx, time=idx * 0.5, coords=coords, visibility=vis)


def test_compute_signals_recovers_known_angle():
    frames = [_pose_frame(0, 90.0), _pose_frame(1, 180.0)]
    df = compute_signals(frames, SPEC)
    assert set(["knee", "knee_l", "knee_r", "trunk", "primary"]).issubset(df.columns)
    assert df["knee"].iloc[0] == pytest.approx(90.0, abs=1e-6)
    assert df["knee"].iloc[1] == pytest.approx(180.0, abs=1e-6)
    assert df["primary"].tolist() == pytest.approx(df["knee"].tolist())
    # trunk is vertical here: hip_mid (0,1,0) -> shoulder_mid (0,1.6,0)
    assert df["trunk"].iloc[0] == pytest.approx(0.0, abs=1e-6)


def test_compute_signals_marks_missing_landmarks_as_nan():
    frame = _pose_frame(0, 90.0)
    del frame.coords["ankle_l"]
    df = compute_signals([frame], SPEC)
    assert np.isnan(df["knee_l"].iloc[0])
    assert df["knee"].iloc[0] == pytest.approx(90.0, abs=1e-6)  # falls back to the right side


def _synthetic_df() -> pd.DataFrame:
    """A perfectly symmetric two-rep squat series, with left/right traces."""
    values = [175.0, 90.0, 175.0, 90.0, 175.0]
    return pd.DataFrame(
        {
            "frame": list(range(len(values))),
            "time": [i * 0.5 for i in range(len(values))],
            "knee": values,
            "knee_l": values,
            "knee_r": values,
            "primary": values,
        }
    )


def test_detect_reps_counts_two_squats():
    reps = detect_reps(_synthetic_df(), 160, 100, smooth_frames=1)
    assert len(reps) == 2
    assert reps[0]["start_frame"] == 0
    assert reps[0]["end_frame"] == 2
    assert reps[1]["start_frame"] == 2
    assert reps[1]["end_frame"] == 4
    assert reps[0]["depth"] == pytest.approx(90.0)


def test_detect_reps_rejects_shallow_oscillation():
    shallow = pd.DataFrame(
        {
            "frame": list(range(5)),
            "time": [i * 0.5 for i in range(5)],
            "primary": [175.0, 150.0, 175.0, 150.0, 175.0],
        }
    )
    assert detect_reps(shallow, 160, 100, smooth_frames=1) == []


def test_detect_reps_rejects_too_short_rep():
    fast = pd.DataFrame(
        {
            "frame": [0, 1, 2],
            "time": [0.0, 0.05, 0.1],
            "primary": [175.0, 90.0, 175.0],
        }
    )
    assert detect_reps(fast, 160, 100, smooth_frames=1, min_rep_sec=0.6) == []


def test_rep_metrics_and_scoring_end_to_end():
    df = _synthetic_df()
    reps = detect_reps(df, 160, 100, smooth_frames=1)
    metrics = rep_metrics(df, reps[0], SPEC)
    assert metrics["min_primary"] == pytest.approx(90.0)
    assert metrics["max_primary"] == pytest.approx(175.0)
    assert metrics["rom"] == pytest.approx(85.0)
    assert metrics["symmetry_diff"] == pytest.approx(0.0)
    assert metrics["descent_sec"] == pytest.approx(0.5)
    assert metrics["ascent_sec"] == pytest.approx(0.5)

    rubric = {"depth": {"metric": "min_primary", "target": [70, 105], "tolerance": 20, "weight": 1.0}}
    assert score_rep(metrics, rubric)["score"] == pytest.approx(100.0)


def test_unknown_signal_type_raises():
    bad = {"primary": "knee", "signals": {"knee": {"type": "magic"}}}
    with pytest.raises(ValueError):
        compute_signals([_pose_frame(0, 90.0)], bad)


def test_missing_primary_signal_raises():
    bad = {"primary": "elbow", "signals": SPEC["signals"]}
    with pytest.raises(KeyError):
        compute_signals([_pose_frame(0, 90.0)], bad)
