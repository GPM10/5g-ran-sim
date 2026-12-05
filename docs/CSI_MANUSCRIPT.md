# When does neighboring pilot exchange pay off for cell-free CSI?

## Abstract

We study the estimation benefit of exchanging pilot observations between neighboring access points (APs) when channel coefficients have shared spatial structure. Using a quantized multi-hop exchange and a local Gaussian estimator, we charge pilot transmissions, estimate receipt traffic, and amortize covariance provisioning separately. With eight APs and distance-decaying cross-AP correlation, one round at 1 Gbit/s lowers normalized mean-square error (NMSE) by 0.00734 and captures 85% of the measured three-round reduction at about 27% of the modeled incremental bit cost. With 64 APs under the same density rule and fixed user count, the paired confidence interval includes zero and three rounds cost over 13,700 added bits per AP per coherence block with a 16-block refresh. The results identify where a shallow exchange is supported by this model and show how deeper neighborhoods change the communication cost.

## 1. Research question

When pilots are reused, observations at neighboring APs can help estimate a target AP’s channel if those channels are correlated. Local LMMSE is an appropriate baseline with known local statistics. The gain from joint processing depends on spatial structure and the cost of making both the observations and their covariance available. We evaluate that gain as a function of graph depth, AP count, and provisioning interval. The study contribution is the paired accounting and sensitivity analysis for this neighborhood estimator. The Gaussian estimator itself is standard.

Dynamic cooperation clusters motivate bounded neighborhoods. Sequential radio-stripe methods evaluate optimal uplink processing on a different architecture, and limited-fronthaul work studies the consequences of splitting estimation and quantization. These papers provide context; this work compares peer exchange with local estimation and an ideal raw-pilot centralized oracle. [Dynamic cooperation](https://arxiv.org/abs/1906.10853) · [Sequential radio-stripe processing](https://arxiv.org/abs/2012.13928) · [Fronthaul quantization](https://eprints.whiterose.ac.uk/id/eprint/171842/)

## 2. Model and estimator

There are eight UEs, two antennas per AP, four reused pilots, and three serving APs per UE selected by channel gain. The grid contains 8, 16, 32, or 64 APs. Its area expands with AP count to hold AP density approximately constant. Each UE sends a pilot and each AP receives a noisy sum of the channels using that pilot. The normalized array correlation decays exponentially with antenna separation. For AP positions x and x′, the off-diagonal AP correlation is `ρ_AP exp(−‖x−x′‖ / 65 m)`. We compare `ρ_AP = 0` and `ρ_AP = 0.75`. The latter is a phenomenological model of spatial structure.

The graph is the union of each AP’s two nearest-neighbor links. Each directed link has a 0.5 km modeled fiber path and a capacity of 3 Mbit/s or 1 Gbit/s. A frame allocates three equal exchange intervals within a 1 ms coherence block. Each AP sends quantized pilot observations with eight bits per real component, adaptive scale metadata, and a header and origin ID. Relays forward the original representation. At each round, the estimator conditions its own channels on its local observation and the received set. Only deliveries before the end of the round enter that round’s estimate. The Gaussian filter uses the known unquantized covariance with dequantized observations. This decoder treats quantization as a perturbation rather than explicitly fitting its noise distribution.

We compute the raw-pilot centralized oracle from the Gaussian posterior analytically. It indicates the best expected error under the specified model and ideal access to pilots. The primary metric is the **within-seed difference between empirical local and empirical distributed NMSE**, normalized by selected-link channel power. Each condition uses five independent UE deployments and 160 paired coherence blocks per deployment. The intervals are two-sided 95% Student intervals over the five paired differences. [Independent validation and equations](NUMERICAL_VALIDATION.md)

### Communication and covariance accounting

Let a destination have s APs in its planned neighborhood, including itself, and let K be the number of UEs. For dense provisioning the destination gets `K(s−1)` remote gain values and `s(s−1)/2` independent real AP covariance coefficients. An alternative representation delivers those gains, two coordinates per remote AP, and two shared kernel parameters. At 32 bits per value and 128 bits for the per-destination message header, their respective costs are

```text
dense = 128 + 32 [K(s−1) + s(s−1)/2]
parametric = 128 + 32 [K(s−1) + 2(s−1) + 2]
```

For `s=1` there is no remote provisioning message. Sum over destinations to count duplicated delivery. Local gains and known antenna parameters require no remote transfer in this setup. Both representations assume a controller already has the correct prior. The figures charge one 160-bit receipt per delivered hop as a bookkeeping estimate and amortize provisioning over 1, 16, or 128 blocks. Neither receipts nor provisioning compete for pilot service in the simulated links. These estimates price distribution of known statistics and exclude learning the model from data. The processor-facing combined-data load is reported separately and is common to the local and distributed alternatives.

## 3. Results

The table gives the 1 Gbit/s condition with distance-decaying correlation and a 16-block dense refresh. Added bits include the estimated receipts and covariance provisioning.

| APs | One-round mean NMSE gain | One-round added bit/AP/block | Three-round mean NMSE gain (95% interval) | Three-round added bit/AP/block |
|---:|---:|---:|---:|---:|
| 8 | 0.00734 | 1,337 | 0.00862 [0.00390, 0.01334] | 5,032 |
| 16 | 0.00385 | 1,604 | 0.00435 [0.00049, 0.00821] | 8,777 |
| 32 | 0.00191 | 1,738 | 0.00241 [−0.00052, 0.00533] | 11,292 |
| 64 | 0.00076 | 1,872 | 0.00090 [−0.00025, 0.00204] | 13,742 |

With independent AP channels, the differences were below 5 × 10⁻¹⁸ even though pilot exchange still consumed bits. At eight APs in the correlated case, the first round carries most of the measured three-round gain. At 64 APs, refreshing dense provisioning every block raises the three-round cost from 13,742 to **23,064 bit/AP/block**. The parametric encoding reduces the every-block figure to **18,852 bit/AP/block**. At a 128-block refresh the difference between the two representations is much smaller, because live exchange and receipt traffic dominate.

![Paired NMSE improvement by AP count, with independent-channel controls and confidence intervals](figures/distributed-scaling.png)

![Added bits per AP and paired NMSE improvement at 64 APs under multiple refresh intervals](figures/covariance-cost.png)

## 4. Discussion and limitations

Shallow cooperation earns most of the observed gain in the smaller settings. At 32 and 64 APs the intervals include zero, so this sample does not establish a positive gain there. Holding the UE count fixed while expanding area changes UE density and the distribution of strongest gains. The observed change with AP count is therefore specific to the stated scaling rule. A per-deployment confidence interval also captures Monte Carlo variation at the chosen 160 blocks. More deployments, an independently measured covariance profile, and a fixed-user-density sweep would give a stronger scale comparison.

The current relay schedule suppresses duplicate deliveries using known receipt state. Receipt accounting is a cost estimate, and the confirmatory model would schedule those messages on the same links and age the priors between refreshes. The estimator also uses exact covariance values while pricing hypothetical 32-bit distribution. Therefore the study supports a conditional trade-off under a shared prior. A claim about deployment savings would require a calibrated estimate of acquiring and transporting that prior, and comparisons under equivalent transport budgets and latency. Optical mesh hardware is a [companion sensitivity study](OPTICAL_REALISM.md), outside this paper’s contribution.

## Reproducibility

Run `python -m ai_5g_load_balancing.cell_free.research_validation` from the repository root with NumPy and Matplotlib installed. The [experiment configuration](../configs/research_validation.json) records the seeds, geometry, payload assumptions, and capacity settings. The command writes per-seed records, paired intervals, and figures.
