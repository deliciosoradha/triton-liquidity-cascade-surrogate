# Sub-Millisecond Financial Liquidity Cascade Surrogate Kernel (OpenAI Triton)

[![Zenodo DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.23871051-blue)](https://doi.org/10.5281/zenodo.23871051)
[![License](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)

Public reproducibility repository for:

> **Axel Domingo Padilla Arriaga**, *"Sub-Millisecond Financial Liquidity Cascade Surrogate Modeling: Register-Fused Forward–Inverse Stencil Kernels on NVIDIA Blackwell"* (Zenodo DOI: `10.5281/zenodo.23871051`).

## Mathematical Formulation

On a 1D periodic lattice $i \in \{0,\dots,N-1\}$ ($N = 10,800,000$) stratified over $Q_{24}$ with prime stride $\sigma = 104729$:
$$g(i) = ((i \cdot \sigma) \bmod 2^{24}) \oplus (((i \cdot \sigma) \bmod 2^{24}) \gg 1), \qquad \gamma_i = 1.0 + 0.02\,(W_H(g(i)) - 12).$$
The register-fused kernel evaluates forward propagation, rational-damped inverse estimation, and block reductions in a single pass:
$$L_i(t+\Delta t) = L_i + D_{\text{liq}} \gamma_i \nabla^2 L_i - \lambda L_i (\nabla L_i) + s_{\text{load}},$$
$$L_i^{\text{hindcast}} = L_i - D_{\text{liq}} \frac{\nabla^2 L_i}{1 + 0.5|\nabla^2 L_i|} - \lambda L_i (\nabla L_i),$$
with $D_{\text{liq}} = 0.12$, $\lambda = 0.08$, $s_{\text{load}} = 10^{-4}$, and harmonic initial condition parameterized by Ethereum block height $B$:
$$L_i(0) = \sin(\theta_i (B \bmod 97)) + 0.15\cos(512\,\theta_i).$$

## Blackwell `sm_120` Measured Performance

| Parameter | Value |
|---|---|
| Target Hardware | NVIDIA RTX PRO 6000 Blackwell (`sm_120`, 94.97 GB GDDR7) |
| State Elements ($N$) | `10,800,000` (43.2 MB FP32 tensor) |
| Single-Step CUDA Event Latency | `0.0838 ms` (`83.8 us`) |
| Algorithmic Bandwidth (`12 B/elem`) | `1,546.39 GB/s` |

*Scope note:* Measured latency isolates GPU surrogate kernel execution on a synthetic continuum state field (`83.8 us`), strictly distinct from external RPC/mempool ingestion latency (`500–2000 ms`).

## Offline Verification

```bash
pytest -v tests/test_liquidity_cascade.py
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
