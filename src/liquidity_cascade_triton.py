"""
Sub-Millisecond 1D Financial Liquidity Cascade Surrogate Kernel in OpenAI Triton.

Accompanies:
  A. D. Padilla Arriaga, "Sub-Millisecond Financial Liquidity Cascade Surrogate
  Modeling: Register-Fused Forward-Inverse Stencil Kernels on NVIDIA Blackwell",
  Zenodo DOI: 10.5281/zenodo.23871051 (2026).

Note: The kernel benchmarks a 1D periodic continuum surrogate parameterized by
Ethereum block height rather than deserialized on-chain DEX reserve tuples.
GPU benchmarking requires CUDA + PyTorch + OpenAI Triton. For offline CPU
verification, see `src/liquidity_cascade_cpu.py` and `tests/test_liquidity_cascade.py`.
"""

from __future__ import annotations

import json
import urllib.request

try:
    import torch
except ImportError:  # pragma: no cover - optional on CPU-only hosts
    torch = None

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - optional on CPU-only hosts
    triton = None
    tl = None


DEFAULT_N = 10_800_000
HYPERCUBE_BITS = 24
STRIDE_PRIME = 104_729
D_LIQ = 0.12
LAMBDA_ADV = 0.08
S_LOAD = 1.0e-4
FALLBACK_BLOCK_HEIGHT = 21_662_496


if triton is not None:
    @triton.jit
    def liquidity_cascade_surrogate_kernel(
        u_in_ptr,           # Normalized scalar liquidity field L_i
        u_out_ptr,          # Forward step L_i(t + dt)
        u_hindcast_ptr,     # Stabilized quasi-reversible inverse L_i^hindcast
        obs_max_ptr,        # Per-block max |L_i(t + dt)|
        obs_energy_ptr,     # Per-block quadratic variation sum
        N,
        n_bits,
        diffusivity,
        shock_coupling,
        forcing_load,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < N

        # 1. Q_24 Gray-code Hamming stratification (branchless 32-bit SWAR popcount)
        idx64 = offsets.to(tl.int64)
        domain_mask = (1 << n_bits) - 1
        affine = (idx64 * 104729) & domain_mask
        gray_coord = affine ^ (affine >> 1)
        x = gray_coord.to(tl.int32)
        x = x - ((x >> 1) & 0x55555555)
        x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
        stratum_k = (((x + (x >> 4)) & 0x0F0F0F0F) * 0x01010101) >> 24
        gamma_i = 1.0 + 0.02 * (stratum_k.to(tl.float32) - (n_bits * 0.5))

        # 2. Periodic 3-point central finite differences
        left_off = tl.where(offsets == 0, N - 1, offsets - 1)
        right_off = tl.where(offsets == N - 1, 0, offsets + 1)

        u_c = tl.load(u_in_ptr + offsets, mask=mask, other=0.0)
        u_l = tl.load(u_in_ptr + left_off, mask=mask, other=0.0)
        u_r = tl.load(u_in_ptr + right_off, mask=mask, other=0.0)

        laplacian = (u_l - 2.0 * u_c) + u_r
        grad_u = 0.5 * (u_r - u_l)

        # 3. Forward advection-diffusion update
        nonlinear_adv = -shock_coupling * u_c * grad_u
        u_next = u_c + (diffusivity * gamma_i * laplacian) + nonlinear_adv + forcing_load

        # 4. Quasi-reversible inverse update with algebraic Laplacian limiter
        stabilized_lap = laplacian / (1.0 + 0.5 * tl.abs(laplacian))
        u_prev = u_c - (diffusivity * stabilized_lap) + nonlinear_adv

        tl.store(u_out_ptr + offsets, u_next, mask=mask)
        tl.store(u_hindcast_ptr + offsets, u_prev, mask=mask)

        # 5. In-register block observable reductions
        local_energy = 0.5 * (u_next * u_next + grad_u * grad_u)
        tl.store(obs_max_ptr + pid, tl.max(tl.where(mask, tl.abs(u_next), 0.0), axis=0))
        tl.store(obs_energy_ptr + pid, tl.sum(tl.where(mask, local_energy, 0.0), axis=0))


def fetch_block_seed(allow_network: bool = True) -> tuple[int, str]:
    """Fetch public Ethereum block height (or deterministic offline snapshot)."""
    if not allow_network:
        return FALLBACK_BLOCK_HEIGHT, "DETERMINISTIC_SNAPSHOT"
    try:
        req = urllib.request.Request(
            "https://cloudflare-eth.com",
            data=json.dumps({"jsonrpc": "2.0", "method": "eth_blockNumber", "params": [], "id": 1}).encode(),
            headers={"Content-Type": "application/json", "User-Agent": "LiquiditySurrogate-Repro/1.0"},
        )
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            block_hex = json.loads(resp.read().decode()).get("result", hex(FALLBACK_BLOCK_HEIGHT))
            return int(block_hex, 16), "PUBLIC_ETHEREUM_RPC"
    except Exception:
        return FALLBACK_BLOCK_HEIGHT, "DETERMINISTIC_SNAPSHOT_FALLBACK"


def run_gpu_benchmark(n: int = DEFAULT_N, allow_network: bool = True) -> dict:
    """Benchmark the 1D liquidity cascade surrogate kernel on CUDA."""
    if torch is None or triton is None or not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU with PyTorch and OpenAI Triton is required for GPU benchmarking. "
            "Use src/liquidity_cascade_cpu.py and pytest for CPU verification."
        )

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    block_size = 1024
    num_blocks = triton.cdiv(n, block_size)

    block_num, feed_source = fetch_block_seed(allow_network=allow_network)
    theta = torch.linspace(0.0, 6.283185, n, device=device, dtype=torch.float32)
    u_in = torch.sin(theta * (block_num % 97)) + 0.15 * torch.cos(theta * 512.0)
    u_out = torch.empty_like(u_in)
    u_hind = torch.empty_like(u_in)
    obs_max = torch.empty(num_blocks, device=device, dtype=torch.float32)
    obs_energy = torch.empty(num_blocks, device=device, dtype=torch.float32)

    # Warmup
    liquidity_cascade_surrogate_kernel[(num_blocks,)](
        u_in, u_out, u_hind, obs_max, obs_energy,
        n, HYPERCUBE_BITS, D_LIQ, LAMBDA_ADV, S_LOAD, BLOCK_SIZE=block_size,
    )
    torch.cuda.synchronize()

    s_ev = torch.cuda.Event(enable_timing=True)
    e_ev = torch.cuda.Event(enable_timing=True)
    s_ev.record()
    liquidity_cascade_surrogate_kernel[(num_blocks,)](
        u_in, u_out, u_hind, obs_max, obs_energy,
        n, HYPERCUBE_BITS, D_LIQ, LAMBDA_ADV, S_LOAD, BLOCK_SIZE=block_size,
    )
    e_ev.record()
    torch.cuda.synchronize()

    ms = s_ev.elapsed_time(e_ev)
    alg_bw_gbs = (n * 12 / (ms / 1000.0)) / 1e9
    report = {
        "gpu": props.name,
        "block_height": block_num,
        "seed_source": feed_source,
        "nodes_evaluated": n,
        "kernel_latency_ms": round(ms, 4),
        "algorithmic_bw_gb_s_12B_elem": round(alg_bw_gbs, 2),
        "peak_abs_state": round(float(torch.max(obs_max).item()), 4),
        "quadratic_variation_energy": round(float(torch.sum(obs_energy).item()), 2),
        "forward_hindcast_mae": round(float(torch.mean(torch.abs(u_out - u_hind)).item()), 6),
    }
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_gpu_benchmark()
