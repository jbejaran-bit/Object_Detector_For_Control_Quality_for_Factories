import numpy as np
import pytest

from models.thresholding import EVTCalibrator


def _distances(n=5000, seed=0):
    rng = np.random.RandomState(seed)
    return np.abs(rng.randn(n)) * 0.1


def test_threshold_increases_as_target_fpr_decreases():
    distances = _distances()
    taus = [
        EVTCalibrator(tail_fraction=0.10, target_fpr=fpr).fit(distances)
        for fpr in (0.05, 0.01, 0.001)
    ]
    assert taus[0] < taus[1] < taus[2]


def test_empirical_exceedance_is_close_to_target_fpr():
    distances = _distances()
    calibrator = EVTCalibrator(tail_fraction=0.10, target_fpr=0.01)
    tau = calibrator.fit(distances)
    # On the calibration sample itself the fitted GPD boundary should
    # exceed roughly the target fraction (observed ~1.1% for seed 0).
    assert (distances > tau).mean() == pytest.approx(0.01, abs=0.01)
    assert tau > calibrator.threshold


def test_zero_variance_tail_falls_back_to_scaled_threshold():
    calibrator = EVTCalibrator()
    assert calibrator.fit(np.ones(1000)) == pytest.approx(1.05)


def test_fit_records_gpd_parameters():
    calibrator = EVTCalibrator(tail_fraction=0.10, target_fpr=0.01)
    calibrator.fit(_distances())
    assert calibrator.gpd_scale > 0
    assert calibrator.calibrated_decision_boundary is not None
