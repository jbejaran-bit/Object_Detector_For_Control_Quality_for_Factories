import numpy as np
import pytest

pytest.importorskip("faiss")
pytest.importorskip("torch")
pytest.importorskip("sklearn")

from models.memory_bank import MemoryBank


def test_rejects_non_positive_dimension():
    with pytest.raises(ValueError):
        MemoryBank(dimension=0)


def test_subquantizer_count_divides_dimension():
    for dimension, expected in [(1536, 64), (768, 64), (100, 4), (7, 1)]:
        bank = MemoryBank(dimension=dimension, use_gpu=False)
        m = bank._choose_subquantizers()
        assert dimension % m == 0
        assert m == expected


def test_build_rejects_bad_inputs():
    bank = MemoryBank(dimension=16, use_gpu=False, use_pq=False)
    with pytest.raises(ValueError):
        bank.build([])
    with pytest.raises(ValueError):
        bank.build([np.zeros((10, 8), dtype=np.float32)])  # wrong dimension
    with pytest.raises(ValueError):
        bank.build([np.full((10, 16), np.nan, dtype=np.float32)])
    with pytest.raises(ValueError):
        bank.build([np.zeros((10, 16), dtype=np.float32)], coreset_percentage=0)


def test_query_before_build_raises():
    bank = MemoryBank(dimension=16, use_gpu=False, use_pq=False)
    with pytest.raises(ValueError):
        bank.query(np.zeros((1, 16), dtype=np.float32))


def test_build_and_query_exact_index():
    rng = np.random.RandomState(42)
    features = rng.randn(500, 16).astype(np.float32)
    bank = MemoryBank(dimension=16, use_gpu=False, use_pq=False)
    bank.build([features], coreset_percentage=0.2)
    assert bank.is_trained
    distances, indices = bank.query(features[:5], k=1)
    assert distances.shape == (5, 1)
    assert indices.shape == (5, 1)
    assert np.all(distances >= 0)
    # Querying a stored coreset vector against itself gives ~0 distance.
    distances, _ = bank.query(bank.features[:3], k=1)
    assert np.allclose(distances, 0.0, atol=1e-5)


def test_margin_pressure_known_values():
    bank = MemoryBank(dimension=16, use_gpu=False, use_pq=False)
    exact = np.array([0.1, 0.2, 0.3, 1.0, 1.1, 1.2])
    quant = exact + 0.05
    labels = np.array([0, 0, 0, 1, 1, 1])
    r, epsilon_q, delta_sep = bank.get_margin_pressure(exact, quant, labels)
    assert epsilon_q == pytest.approx(0.05)
    assert delta_sep > 0
    assert r == pytest.approx(epsilon_q / delta_sep)
    # Single-class input is reported, not crashed on.
    assert bank.get_margin_pressure(exact, quant, np.zeros(6, dtype=int))[0] == 0
