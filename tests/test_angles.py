"""Unit tests for the geometry and scoring core (no MediaPipe required)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from spm.angles import angle_at, midpoint, tilt_from_horizontal, tilt_from_vertical
from spm.scoring import score_rep, score_session, score_value


def test_angle_right():
    assert angle_at((0, 1, 0), (0, 0, 0), (1, 0, 0)) == pytest.approx(90.0)


def test_angle_straight():
    assert angle_at((0, 1, 0), (0, 0, 0), (0, -1, 0)) == pytest.approx(180.0)


def test_angle_folded():
    assert angle_at((0, 1, 0), (0, 0, 0), (0, 1, 0)) == pytest.approx(0.0, abs=1e-6)


def test_angle_degenerate_is_nan():
    assert math.isnan(angle_at((0, 0, 0), (0, 0, 0), (1, 0, 0)))


def test_tilt_vertical():
    assert tilt_from_vertical((0, 0, 0), (0, 1, 0)) == pytest.approx(0.0, abs=1e-6)
    assert tilt_from_vertical((0, 0, 0), (0, -1, 0)) == pytest.approx(0.0, abs=1e-6)


def test_tilt_horizontal():
    assert tilt_from_vertical((0, 0, 0), (1, 0, 0)) == pytest.approx(90.0)
    assert tilt_from_horizontal((0, 0, 0), (1, 0, 0)) == pytest.approx(0.0, abs=1e-6)


def test_tilt_forty_five():
    assert tilt_from_vertical((0, 0, 0), (1, 1, 0)) == pytest.approx(45.0)


def test_tilt_is_orientation_independent():
    """A vertical segment leans the same amount whether y points up or down."""
    up = tilt_from_vertical((0, 0, 0), (0, -2, 0))
    down = tilt_from_vertical((0, 0, 0), (0, 2, 0))
    assert up == pytest.approx(down)


def test_midpoint():
    np.testing.assert_allclose(midpoint([0, 0, 0], [2, 4, 6]), [1.0, 2.0, 3.0])


def test_score_inside_band_is_full():
    assert score_value(90, [70, 105], 20) == pytest.approx(100.0)


def test_score_decays_linearly_outside_band():
    # 15 degrees below the band edge 70, with tolerance 30 -> half credit
    assert score_value(55, [70, 105], 30) == pytest.approx(50.0)


def test_score_clamped_at_zero():
    assert score_value(10, [70, 105], 20) == pytest.approx(0.0)


def test_score_handles_missing_and_nan():
    assert score_value(None, [0, 1], 1) is None
    assert score_value(float("nan"), [0, 1], 1) is None
    assert score_value("bad", [0, 1], 1) is None


def test_score_rep_weights_and_skips_missing():
    rubric = {
        "a": {"metric": "x", "target": [0, 10], "tolerance": 10, "weight": 1.0},
        "b": {"metric": "y", "target": [0, 10], "tolerance": 10, "weight": 3.0},
        "c": {"metric": "missing", "target": [0, 10], "tolerance": 10, "weight": 5.0},
    }
    result = score_rep({"x": 5.0, "y": 20.0}, rubric)
    # x -> 100, y -> 0 over tolerance 10; the missing dimension is dropped
    assert result["score"] == pytest.approx((100.0 * 1.0 + 0.0 * 3.0) / 4.0)
    assert result["dimensions"]["c"]["score"] is None


def test_score_session_averages_available_reps():
    assert score_session([{"score": 100.0}, {"score": 50.0}, {"score": None}]) == pytest.approx(75.0)
    assert score_session([{"score": None}]) is None
