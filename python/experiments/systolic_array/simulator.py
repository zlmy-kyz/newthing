"""Cycle-accurate NumPy reference simulator for Weight-Stationary (TPU) and Output-Stationary (NPU) systolic arrays."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

DataflowMode = Literal["weight-stationary", "output-stationary"]


@dataclass
class SystolicStats:
    output: np.ndarray
    total_cycles: int
    executed_macs: int
    skipped_macs: int
    avg_utilization: float


def simulate_systolic_matmul(
    matrix_a: np.ndarray,
    matrix_w: np.ndarray,
    mode: DataflowMode = "weight-stationary",
    zero_skip: bool = False,
) -> SystolicStats:
    """Simulate an N x N systolic array computing C = A @ W cycle by cycle."""
    a = np.asarray(matrix_a, dtype=np.int64)
    w = np.asarray(matrix_w, dtype=np.int64)
    if a.ndim != 2 or w.ndim != 2 or a.shape[0] != a.shape[1] or a.shape != w.shape:
        raise ValueError("Expected square N x N matrices of equal shape")

    n = a.shape[0]
    total_cycles = 3 * n - 2
    output = np.zeros((n, n), dtype=np.int64)

    executed_macs = 0
    skipped_macs = 0
    busy_pe_cycles = 0

    if mode == "weight-stationary":
        prev_psum = np.zeros((n, n), dtype=np.int64)
        for t in range(total_cycles):
            next_psum = np.zeros((n, n), dtype=np.int64)
            for r in range(n):
                for c in range(n):
                    m = t - r - c
                    if 0 <= m < n:
                        a_val = int(a[m, r])
                        w_val = int(w[r, c])
                        p_in = 0 if r == 0 else int(prev_psum[r - 1, c])
                        p_out = p_in + a_val * w_val
                        next_psum[r, c] = p_out
                        busy_pe_cycles += 1
                        if zero_skip and (a_val == 0 or w_val == 0):
                            skipped_macs += 1
                        else:
                            executed_macs += 1
                        if r == n - 1:
                            output[m, c] = p_out
            prev_psum = next_psum
    else:
        acc = np.zeros((n, n), dtype=np.int64)
        for t in range(total_cycles):
            for r in range(n):
                for c in range(n):
                    k = t - r - c
                    if 0 <= k < n:
                        a_val = int(a[r, k])
                        w_val = int(w[k, c])
                        acc[r, c] += a_val * w_val
                        busy_pe_cycles += 1
                        if zero_skip and (a_val == 0 or w_val == 0):
                            skipped_macs += 1
                        else:
                            executed_macs += 1
                        if k == n - 1:
                            output[r, c] = acc[r, c]

    avg_utilization = busy_pe_cycles / (total_cycles * n * n)
    return SystolicStats(
        output=output,
        total_cycles=total_cycles,
        executed_macs=executed_macs,
        skipped_macs=skipped_macs,
        avg_utilization=avg_utilization,
    )


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    a_demo = rng.integers(0, 5, size=(4, 4))
    w_demo = rng.integers(-2, 4, size=(4, 4))
    for flow in ("weight-stationary", "output-stationary"):
        stats = simulate_systolic_matmul(a_demo, w_demo, mode=flow, zero_skip=True)
        assert np.array_equal(stats.output, a_demo @ w_demo)
        print(
            f"[{flow}] cycles={stats.total_cycles} | macs={stats.executed_macs} "
            f"| skipped={stats.skipped_macs} | util={stats.avg_utilization * 100:.1f}%"
        )
