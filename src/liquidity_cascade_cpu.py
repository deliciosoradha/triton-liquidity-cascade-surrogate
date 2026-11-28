"""
CPU/NumPy IEEE-754 reference implementation of the 1D Gray-code stratified
financial liquidity cascade surrogate and quasi-reversible inverse step.
"""

from __future__ import annotations

import numpy as np

HYPERCUBE_BITS = 24
STRIDE_PRIME = 104_729
D_LIQ = 0.12
LAMBDA_ADV = 0.08
S_LOAD = 1.0e-4


def swar_popcount_u32(x: np.ndarray) -> np.ndarray:
    v = np.asarray(x, dtype=np.uint32)
    v = v - ((v >> np.uint32(1)) & np.uint32(0x55555555))
    v = (v & np.uint32(0x33333333)) + ((v >> np.uint32(2)) & np.uint32(0x33333333))
    return (((v + (v >> np.uint32(4))) & np.uint32(0x0F0F0F0F)) * np.uint32(0x01010101)) >> np.uint32(24)


def q24_stratum_factor(n: int, n_bits: int = HYPERCUBE_BITS, dtype=np.float64) -> tuple[np.ndarray, np.ndarray]:
    """Compute Hamming strata k(i) in [0, n_bits] and modulation gamma_i = 1 + 0.02*(k(i) - n_bits/2)."""
    domain_mask = np.uint64((1 << n_bits) - 1)
    idx = np.arange(n, dtype=np.uint64)
    affine = (idx * np.uint64(STRIDE_PRIME)) & domain_mask
    gray = affine ^ (affine >> np.uint64(1))
    k = swar_popcount_u32(gray.astype(np.uint32))
    gamma = dtype(1.0) + dtype(0.02) * (k.astype(dtype) - dtype(n_bits * 0.5))
    return k, gamma


def init_liquidity_field(n: int, block_height: int = 21_662_496, dtype=np.float64) -> np.ndarray:
    """L_i(0) = sin(theta_i * (B mod 97)) + 0.15 * cos(512 * theta_i)."""
    theta = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False, dtype=dtype)
    freq = dtype(block_height % 97)
    return np.sin(theta * freq) + dtype(0.15) * np.cos(theta * dtype(512.0))


def step_liquidity_surrogate(
    u: np.ndarray,
    n_bits: int = HYPERCUBE_BITS,
    d_liq: float = D_LIQ,
    lam: float = LAMBDA_ADV,
    s_load: float = S_LOAD,
    dtype=np.float64,
) -> dict[str, np.ndarray | float]:
    """Execute one coupled forward + quasi-reversible inverse surrogate step."""
    u_c = np.asarray(u, dtype=dtype)
    n = u_c.shape[0]
    _, gamma = q24_stratum_factor(n, n_bits=n_bits, dtype=dtype)

    u_l = np.roll(u_c, 1)
    u_r = np.roll(u_c, -1)
    laplacian = (u_l - dtype(2.0) * u_c) + u_r
    grad_u = dtype(0.5) * (u_r - u_l)

    nonlinear_adv = -dtype(lam) * u_c * grad_u
    u_next = u_c + (dtype(d_liq) * gamma * laplacian) + nonlinear_adv + dtype(s_load)

    stabilized_lap = laplacian / (dtype(1.0) + dtype(0.5) * np.abs(laplacian))
    u_hindcast = u_c - (dtype(d_liq) * stabilized_lap) + nonlinear_adv

    local_energy = dtype(0.5) * (u_next * u_next + grad_u * grad_u)
    return {
        "u_next": u_next,
        "u_hindcast": u_hindcast,
        "peak_abs": float(np.max(np.abs(u_next))),
        "energy": float(np.sum(local_energy.astype(np.float64))),
        "laplacian_sum": float(np.sum(laplacian.astype(np.float64))),
        "forward_hindcast_mae": float(np.mean(np.abs(u_next - u_hindcast).astype(np.float64))),
    }
