import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "systolic_array"))
from simulator import simulate_systolic_matmul


def test_systolic_weight_and_output_stationary_match_numpy() -> None:
    rng = np.random.default_rng(7)
    a = rng.integers(-3, 5, size=(4, 4))
    w = rng.integers(-3, 5, size=(4, 4))
    expected = a @ w

    ws = simulate_systolic_matmul(a, w, mode="weight-stationary", zero_skip=False)
    os_mode = simulate_systolic_matmul(a, w, mode="output-stationary", zero_skip=False)

    assert np.array_equal(ws.output, expected)
    assert np.array_equal(os_mode.output, expected)
    assert ws.total_cycles == 10
    assert ws.executed_macs == 64
    assert os_mode.executed_macs == 64


def test_systolic_zero_skip_preserves_result() -> None:
    a = np.array([[2, 0, 1], [0, 3, 0], [4, 0, 2]])
    w = np.array([[0, 1, 0], [2, 0, 3], [0, 4, 1]])
    stats = simulate_systolic_matmul(a, w, mode="output-stationary", zero_skip=True)
    assert np.array_equal(stats.output, a @ w)
    assert stats.skipped_macs > 0
    assert stats.executed_macs + stats.skipped_macs == 27
