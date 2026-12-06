"""Tests for camera-view detection and the mismatched-view warning."""

from __future__ import annotations

import numpy as np
import pytest

from spm.dynamics import median_abs_heading, view_consistency
from spm.pose import PoseFrame


def _frame(hip_l, hip_r) -> PoseFrame:
    coords = {
        "hip_l": np.array(hip_l, dtype=float),
        "hip_r": np.array(hip_r, dtype=float),
    }
    return PoseFrame(frame=0, time=0.0, coords=coords, visibility={})


def test_pelvis_across_the_image_reads_zero():
    """Front or rear view, either landmark order: the line lies across."""
    for left, right in (
        ((0.1, 0.0, 0.0), (-0.1, 0.0, 0.0)),
        ((-0.1, 0.0, 0.0), (0.1, 0.0, 0.0)),
    ):
        frames = [_frame(left, right)]
        assert median_abs_heading(frames) == pytest.approx(0.0, abs=1.0)


def test_pelvis_pointing_into_the_screen_reads_ninety():
    frames = [_frame((0.0, 0.0, 0.1), (0.0, 0.0, -0.1))]
    assert median_abs_heading(frames) == pytest.approx(90.0, abs=1.0)


def test_median_heading_ignores_missing_frames():
    good = _frame((0.0, 0.0, 0.1), (0.0, 0.0, -0.1))
    empty = PoseFrame(frame=1, time=0.1, coords={}, visibility={})
    assert median_abs_heading([empty, good, empty]) == pytest.approx(90.0, abs=1.0)


def test_median_heading_of_nothing_is_none():
    assert median_abs_heading([]) is None


def test_frontal_config_warns_on_a_side_on_clip():
    warning = view_consistency("frontal", 90.0)
    assert warning is not None
    assert "side-on" in warning


def test_frontal_config_accepts_a_frontal_clip():
    assert view_consistency("frontal", 5.0) is None
    assert view_consistency("frontal", 25.0) is None


def test_sagittal_config_warns_on_a_frontal_clip():
    warning = view_consistency("sagittal", 10.0)
    assert warning is not None
    assert "foreshortened" in warning


def test_sagittal_config_accepts_a_side_on_clip():
    assert view_consistency("sagittal", 90.0) is None
    assert view_consistency("sagittal", 65.0) is None


def test_sagittal_config_rejects_oblique_clips():
    """At 41 deg limbs are foreshortened about 25%; that is not a side view.

    Measured on a real clip shot at 40.9 deg, the thigh came out at 0.73 of
    torso length against 0.8-1.0 expected, matching cos(40.9) = 0.756.
    """
    warning = view_consistency("sagittal", 41.0)
    assert warning is not None
    assert "25%" in warning


def test_no_declared_view_means_no_warning():
    assert view_consistency(None, 90.0) is None
    assert view_consistency("frontal", None) is None
