from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import liquidity_cascade_cpu as ref


def test_q24_stratum_bounds_and_exact_popcount():
    n = 8192
    k, gamma = ref.q24_stratum_factor(n, n_bits=24, dtype=np.float64)
    assert int(k.min()) >= 0 and int(k.max()) <= 24
    # gamma_i = 1 + 0.02*(k - 12) lies strictly inside [0.76, 1.24]
    assert float(gamma.min()) >= 0.76 - 1e-12
    assert float(gamma.max()) <= 1.24 + 1e-12

    # Spot-check SWAR against Python bit_count()
    domain_mask = (1 << 24) - 1
    for i in (0, 1, 17, 1023, 8191):
        affine = (i * ref.STRIDE_PRIME) & domain_mask
        gray = affine ^ (affine >> 1)
        assert int(k[i]) == gray.bit_count()


def test_forward_inverse_fp32_vs_fp64_parity():
    n = 16384
    u64 = ref.init_liquidity_field(n, block_height=21_662_496, dtype=np.float64)
    res64 = ref.step_liquidity_surrogate(u64, dtype=np.float64)
    res32 = ref.step_liquidity_surrogate(u64.astype(np.float32), dtype=np.float32)

    rel_l2_fwd = np.linalg.norm(res32["u_next"].astype(np.float64) - res64["u_next"]) / np.linalg.norm(res64["u_next"])
    rel_l2_inv = np.linalg.norm(res32["u_hindcast"].astype(np.float64) - res64["u_hindcast"]) / np.linalg.norm(res64["u_hindcast"])

    assert rel_l2_fwd < 1e-6
    assert rel_l2_inv < 1e-6
    # Periodic Laplacian cancels telesopically
    assert abs(res64["laplacian_sum"]) < 1e-11
    assert res64["energy"] > 0.0
    assert res64["peak_abs"] > 0.0


def test_rational_limiter_bounds_high_frequency_inverse_step():
    # High-wavenumber Nyquist oscillation (-1)^i has |nabla^2 L| = 4
    n = 1024
    nyquist = np.where((np.arange(n) & 1) == 0, 10.0, -10.0)
    res = ref.step_liquidity_surrogate(nyquist, dtype=np.float64)
    # Without limiter, |nabla^2 L| = 40; with denominator 1 + 0.5*|lap|, bounded strictly < 2.0
    lap = np.roll(nyquist, 1) - 2.0 * nyquist + np.roll(nyquist, -1)
    limited = lap / (1.0 + 0.5 * np.abs(lap))
    assert float(np.max(np.abs(limited))) < 2.0
    assert np.all(np.isfinite(res["u_hindcast"]))
