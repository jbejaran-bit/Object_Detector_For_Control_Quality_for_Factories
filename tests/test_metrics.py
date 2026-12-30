import numpy as np
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("torch")

from utils.metricis import AdvancedMetrics


def test_auroc_perfect_and_reversed():
    labels = np.array([0, 0, 1, 1])
    assert AdvancedMetrics.compute_auroc(np.array([0.1, 0.2, 0.8, 0.9]), labels) == 1.0
    assert AdvancedMetrics.compute_auroc(np.array([0.9, 0.8, 0.2, 0.1]), labels) == 0.0


def test_iou_and_dice_known_masks():
    pred = np.array([[0.9, 0.1], [0.9, 0.1]])
    gt = np.array([[1, 0], [0, 0]])
    # pred_binary = [[1,0],[1,0]], gt = [[1,0],[0,0]]
    assert AdvancedMetrics.compute_iou(pred, gt) == pytest.approx(0.5)
    assert AdvancedMetrics.compute_dice_score(pred, gt) == pytest.approx(2 / 3)


def test_iou_dice_empty_masks():
    zeros = np.zeros((2, 2))
    assert AdvancedMetrics.compute_iou(zeros, zeros) == 0.0
    assert AdvancedMetrics.compute_dice_score(zeros, zeros) == 0.0
