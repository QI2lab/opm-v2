"""Check the independent fluorescent specimen's optical calibration."""

from dataclasses import replace

import numpy as np
import pytest
from tests._hardware_mocks import CameraExposure
from tests._simulated_opm import FrameState
from tests._specimen import FluorescentBeads, ObliqueCamera


@pytest.fixture
def exposure():
    return FrameState(
        clock=CameraExposure(
            np.array([0, 1, 0, 0, 0]), np.zeros(5), np.zeros((1, 2)), np.zeros(2)
        ),
        clocked=True,
        xyz_um=(0, 0, 0),
        focus_um=0,
        exposure_ms=10,
        roi=(0, 0, 32, 32),
        powers=np.array([0, 100, 0, 0, 0]),
        coefficients=np.zeros(32),
        voltage=np.zeros(52),
        alignment_open=False,
    )


def test_fixed_oblique_bead_has_calibrated_peak_and_fluorescence(exposure):
    camera = ObliqueCamera(0.5, 30, (16, 16), 0)
    sample = FluorescentBeads(
        np.array([[-np.sqrt(3), 2, 1]]), np.array([[0, 100, 0, 0, 0]])
    )
    neutral = np.zeros((1, 2))
    image = camera.image(sample, exposure, neutral, 0)
    assert np.unravel_index(image.argmax(), image.shape) == (20, 20)
    assert image.max() == 1100
    moved = camera.image(sample, replace(exposure, xyz_um=(0, 0.5, 0)), neutral, 0)
    assert np.unravel_index(moved.argmax(), moved.shape) == (20, 19)
    doubled = camera.image(sample, replace(exposure, exposure_ms=20), neutral, 0)
    assert doubled.max() == 2100
    dark = camera.image(sample, replace(exposure, powers=np.zeros(5)), neutral, 0)
    assert np.all(dark == 100)
    assert camera.image(sample, exposure, neutral, 1).max() < image.max()


def test_projection_descanning_preserves_sample_position(exposure):
    camera = ObliqueCamera(0.5, 30, (16, 16), 0)
    sample = FluorescentBeads(np.array([[-4, 0, 0]]), np.array([[0, 100, 0, 0, 0]]))
    compensated = camera.image(sample, exposure, np.array([[4, -4]]), 0)
    uncompensated = camera.image(sample, exposure, np.array([[4, 0]]), 0)
    assert np.unravel_index(compensated.argmax(), compensated.shape) == (23, 16)
    assert np.unravel_index(uncompensated.argmax(), uncompensated.shape) == (16, 16)
    # One finite exposure integrates the illuminated bead across the motion.
    moving = camera.image(sample, replace(exposure, travel_um=-8), np.zeros((1, 2)), 0)
    assert 100 < moving.max() < uncompensated.max()
