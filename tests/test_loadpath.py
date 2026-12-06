"""Tests for the load-path geometry, the per-side chains, and the share."""

from __future__ import annotations

import math

import numpy as np
import pytest

from spm.loadpath import (
    SIDES,
    horizontal_offset,
    load_arms,
    load_share,
    mean_chain,
    peaks,
    share_summary,
    summarise,
)
from spm.pose import PoseFrame


def _frame(idx, **coords) -> PoseFrame:
    return PoseFrame(
        frame=idx,
        time=idx * 0.1,
        coords={k: np.array(v, dtype=float) for k, v in coords.items()},
        visibility={},
    )


def test_horizontal_offset_ignores_vertical_distance():
    """A joint directly above the contact has zero lever arm."""
    assert horizontal_offset((0.0, 5.0, 0.0), (0.0, 0.0, 0.0)) == pytest.approx(0.0)


def test_horizontal_offset_uses_both_ground_axes():
    """Distance to a vertical line spans x and z, so any camera angle works."""
    assert horizontal_offset((0.3, 0.0, 0.4), (0.0, 0.0, 0.0)) == pytest.approx(0.5)


def test_horizontal_offset_degenerate():
    assert math.isnan(horizontal_offset((0.0, 0.0), (0.0, 0.0)))


# Torso length is kept identical in every fixture frame by placing the hip at a
# fixed offset from the shoulder, so the normaliser does not change between rows.
HIP_OFFSET = (0.2, 1.0, 0.0)
TORSO = math.hypot(HIP_OFFSET[0], HIP_OFFSET[1])


def _pushup_frames():
    """Three frames: both shoulders far from the hands, then close, then far."""

    def frame(idx, shoulder_x, elbow_x):
        coords = {"shoulder_mid": (shoulder_x, 0.0, 0.0),
                  "hip_mid": (shoulder_x + HIP_OFFSET[0], HIP_OFFSET[1], 0.0)}
        for side in SIDES:
            coords[f"wrist_{side}"] = (0.0, 0.0, 0.0)
            coords[f"elbow_{side}"] = (elbow_x, 0.0, 0.0)
            coords[f"shoulder_{side}"] = (shoulder_x, 0.0, 0.0)
        return _frame(idx, **coords)

    return [frame(0, 0.5, 0.2), frame(1, 0.1, 0.1), frame(2, 0.5, 0.2)]


def test_load_arms_are_per_side():
    rows = load_arms(_pushup_frames(), smooth_frames=0)
    assert len(rows) == 3
    for side in SIDES:
        assert f"shoulder_{side}" in rows[0]
        assert f"elbow_{side}" in rows[0]
    # midline columns must not exist: they were the source of the drawing bug
    assert "shoulder_mid" not in rows[0]
    assert "shoulder" not in rows[0]


def test_load_arms_are_normalised_by_torso():
    rows = load_arms(_pushup_frames(), smooth_frames=0)
    assert rows[0]["shoulder_l"] == pytest.approx(0.5 / TORSO, rel=1e-6)
    assert rows[1]["shoulder_l"] == pytest.approx(0.1 / TORSO, rel=1e-6)


def test_load_arms_skip_frames_missing_one_side():
    frames = _pushup_frames()
    del frames[0].coords["wrist_r"]
    rows = load_arms(frames, smooth_frames=0)
    assert len(rows) == 2


def test_mean_chain_averages_the_sides():
    rows = load_arms(_pushup_frames(), smooth_frames=0)
    data = mean_chain(rows)
    for row in data:
        expected = (row["shoulder_l"] + row["shoulder_r"]) / 2.0
        assert row["shoulder"] == pytest.approx(expected)


def test_load_share_sums_to_one():
    data = mean_chain(load_arms(_pushup_frames(), smooth_frames=0))
    for row in load_share(data, ("elbow", "shoulder")):
        assert row["elbow_share"] + row["shoulder_share"] == pytest.approx(1.0)


def test_share_is_one_half_when_the_lever_arms_match():
    rows = [{"frame": 0.0, "time": 0.0, "elbow": 0.3, "shoulder": 0.3}]
    shares = load_share(rows, ("elbow", "shoulder"))
    assert shares[0]["elbow_share"] == pytest.approx(0.5)
    assert shares[0]["shoulder_share"] == pytest.approx(0.5)


def test_share_summary_reports_the_range():
    data = mean_chain(load_arms(_pushup_frames(), smooth_frames=0))
    summary = share_summary(data, ("elbow", "shoulder"))
    assert summary["shoulder"]["max"] > summary["shoulder"]["min"]
    assert 0.0 <= summary["elbow"]["min"] <= 1.0


def test_peaks_per_column():
    rows = [
        {"frame": 0.0, "time": 0.0, "elbow_l": 0.1, "elbow_r": 0.3},
        {"frame": 1.0, "time": 0.1, "elbow_l": 0.4, "elbow_r": 0.2},
    ]
    result = peaks(rows, ("elbow_l", "elbow_r"))
    assert result["elbow_l"] == pytest.approx(0.4)
    assert result["elbow_r"] == pytest.approx(0.3)


def test_summarise_peak_and_time():
    data = mean_chain(load_arms(_pushup_frames(), smooth_frames=0))
    stats = summarise(data, ("elbow", "shoulder"))
    assert stats["shoulder"]["peak"] == pytest.approx(0.5 / TORSO, rel=1e-6)
    assert stats["shoulder"]["peak_time"] == pytest.approx(0.0)


def test_smoothing_keeps_the_series_length():
    rows = load_arms(_pushup_frames(), smooth_frames=5)
    assert len(rows) == 3
