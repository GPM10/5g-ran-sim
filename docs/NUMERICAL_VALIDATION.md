# Independent numerical validation

The [validation runner](../ai_5g_load_balancing/cell_free/numerical_validation.py) computes reference values with scalar covariance and fourth-moment formulas for the legacy benchmark. It also builds a dense observation matrix to check the correlated and optical solvers. These references use the same test geometry and physical assumptions as the simulator and implement the reference algebra separately.

## Legacy channel and pilot model

For distance `d_lk ≥ 1 m`, the gain to UE k from AP l is

```text
β_lk = (c / (4π f))² d_lk^(-α).
y_lp = √q ∑[i sharing p] h_li + n_lp.
q = τ_p P_p,  P_p [W] = 10^(P_p [dBm] / 10) / 1000.
```

Here c is the speed of light, f the carrier frequency, α the path-loss exponent, and τ_p the pilot length in symbols. The reference recomputes distance including AP and UE height, forms gain in decibels, and converts back to linear power. The real and imaginary channel components each have variance `β_lk/2`. The receiver noise has complex variance `σ²`. Pilot matching uses a unit-norm sequence so the noise variance is unchanged, and the same pilot adds the co-pilot channels.

For an estimator of the form `w y_lp`, write `ψ_lp = q ∑[i sharing p] β_li + σ²`. Its variance is `γ_l = w²ψ_lp`, and its cross-covariance with link i is `c_li = w√q β_li` for co-pilot users and zero otherwise. LS uses `w = 1/√q`. Minimizing expected squared error gives `w = √q β_lk/ψ_lp` for LMMSE. The squared error is `β_lk + γ_l − 2c_lk`. The sum of the actual channel variances over the selected links gives the NMSE denominator.

With M antennas, the exact independent-Rayleigh, use-and-then-forget spectral efficiency follows from fourth moments of jointly proper Gaussian variables. For MR combining for UE k, its coherent term for user i is `|M ∑_l c_li|²` on the serving APs. Its residual second moment is `M ∑_l γ_l β_li`. The SINR denominator adds the residual moments for all users, coherent interference for users other than k, and receiver noise `M (σ²/P_data) ∑_l γ_l`. The desired coherent term is the numerator. The resulting `log₂(1 + SINR)` is multiplied by `1 − τ_p/τ_c`. Under perfect CSI the same formula applies with `γ_l = β_lk` and cross-covariance only for user k. [Cell-free reference](https://arxiv.org/abs/2108.02541)

## Spatial covariance and optical projection

Stack coefficients by UE, AP, and antenna. Let R denote the block-diagonal prior covariance, C the pilot and observation operator, and μ the channel mean. For observations `z = C h + n` with noise covariance N, the estimator is

```text
W = R Cᴴ (C R Cᴴ + N)⁻¹
ĥ = μ + W (z − C μ)
P_error = R − W C R
```

The dense reference constructs each user block of R and writes that UE’s matrix into the row block of its assigned pilot. For a field mapping A, the wireless receiver noise becomes `σ² A Aᴴ` and independent added receiver noise contributes `σ²_rx I`. The production joint solver rotates into antenna eigenmodes, and the optical solver processes pilot groups separately. The dense implementation instead solves across the full observation vector, which exposes indexing, phase, covariance, and scaling errors. For temporal prediction the corresponding first-order model multiplies within-observation cross-covariances by `ρ^|a_i − a_j|`, and target cross-covariances by `ρ^a_i`, for observation ages a_i. See the [full system model](SYSTEM_MODEL.md) for time, transport, energy, and optimization assumptions.

## Reproduced results

With 8,192 coherence blocks, seed 42, five APs and eight UEs, the maximum difference between the two analytical NMSE calculations was **2.22 × 10⁻¹⁶**. The largest empirical relative NMSE difference across the nonzero cases was **0.199%**, and the largest per-UE spectral-efficiency difference was **0.0142 bit/s/Hz**. The dense estimator agreed with the specialized implementations to relative estimate error below **2 × 10⁻¹⁶** for the selected four-AP Rician scenario. These tests establish numerical consistency under the stated models.

From the repository root, reproduce this validation and the accompanying experiments:

```sh
python -m ai_5g_load_balancing.cell_free.research_validation
```

The command runs the validation, scalability sweep, and optical sensitivity sweep. It writes JSON to `artifacts/research_validation.json` and figures to `artifacts/research_figures/`.
