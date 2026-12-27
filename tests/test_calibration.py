import numpy as np
import pytest

from src.evaluation.calibration import calibration_error, fit_temperature, sigmoid


def test_recovers_known_overconfidence():
    """Scores made 3x too confident should give a temperature near 3."""
    rng = np.random.default_rng(0)
    honest = rng.normal(0, 2, 40000)
    labels = (rng.random(40000) < sigmoid(honest)).astype(int)
    t = fit_temperature(honest * 3, labels)
    assert t == pytest.approx(3, abs=0.15)
    assert calibration_error(sigmoid(honest * 3 / t), labels) < 0.02 < calibration_error(sigmoid(honest * 3), labels)
