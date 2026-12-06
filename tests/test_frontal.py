"""Tests for frontal-plane geometry: FPPA, lateral tilt, normalised height."""

from __future__ import annotations

import math

import pytest

from spm.angles import (
    frontal_angle_from_horizontal,
    frontal_deviation_deg,
    relative_height,
)


def test_frontal_angle_of_horizontal_segment_is_zero():
    assert frontal_angle_from_horizontal((0, 0, 0), (1, 0, 0)) == pytest.approx(0.0)


def test_frontal_angle_of_vertical_segment_is_ninety():
    assert frontal_angle_from_horizontal((0, 0, 0), (0, 1, 0)) == pytest.approx(90.0)


def test_frontal_angle_ignores_depth():
    """Depth is the least reliable axis; it must not influence a frontal angle."""
    flat = frontal_angle_from_horizontal((0, 0, 0), (1, 0, 0))
    deep = frontal_angle_from_horizontal((0, 0, 0), (1, 0, 5))
    assert flat == pytest.approx(deep)


def test_fppa_is_zero_for_a_straight_leg():
    hip = (0.0, -1.0, 0.0)
    knee = (0.0, 0.0, 0.0)
    ankle = (0.0, 1.0, 0.0)
    assert frontal_deviation_deg(hip, knee, ankle) == pytest.approx(0.0, abs=1e-6)


def test_fppa_grows_when_the_knee_drifts_inward():
    hip = (0.0, -1.0, 0.0)
    knee = (0.1, 0.0, 0.0)  # 0.1 m medial drift
    ankle = (0.0, 1.0, 0.0)
    value = frontal_deviation_deg(hip, knee, ankle)
    assert 10.0 < value < 13.0


def test_fppa_is_mirror_symmetric():
    """Left and right legs must give the same magnitude for the same shape."""
    hip_l, knee_l, ankle_l = (0.0, -1.0, 0.0), (0.1, 0.0, 0.0), (0.0, 1.0, 0.0)
    hip_r, knee_r, ankle_r = (0.0, -1.0, 0.0), (-0.1, 0.0, 0.0), (0.0, 1.0, 0.0)
    assert frontal_deviation_deg(hip_l, knee_l, ankle_l) == pytest.approx(
        frontal_deviation_deg(hip_r, knee_r, ankle_r)
    )


def test_fppa_degenerate_returns_nan():
    assert math.isnan(frontal_deviation_deg((0, 0, 0), (0, 0, 0), (0, 1, 0)))


def test_relative_height_in_torso_units():
    upper = (0.0, 0.0, 0.0)
    lower = (0.0, 1.0, 0.0)
    ref_a = (0.0, 0.0, 0.0)
    ref_b = (0.0, 0.5, 0.0)  # half-metre reference segment
    # one metre of drop over a half-metre reference = 200 units
    assert relative_height(upper, lower, ref_a, ref_b) == pytest.approx(200.0)


def test_relative_height_sign():
    ref_a, ref_b = (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)
    # upper above lower -> positive
    assert relative_height((0, 0, 0), (0, 1, 0), ref_a, ref_b) > 0
    # upper below lower -> negative
    assert relative_height((0, 1, 0), (0, 0, 0), ref_a, ref_b) < 0


def test_relative_height_degenerate_reference():
    assert math.isnan(relative_height((0, 0, 0), (0, 1, 0), (0, 0, 0), (0, 0, 0)))
