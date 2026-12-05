# Distributed CSI estimation under optical fronthaul constraints

The follow-up [manuscript](CSI_MANUSCRIPT.md) narrows the question to the
cost of neighboring pilot exchange. It reports updated scalability
measurements, including a covariance provisioning cost. The companion
[validation note](NUMERICAL_VALIDATION.md) and [optical mesh assessment](OPTICAL_REALISM.md)
document the independent reference equations and photonic assumptions.

## Abstract

This simulation study compares local, centralized, distributed, and
learning-assisted CSI acquisition for user-centric cell-free massive MIMO.
It models packetized fibre transport and, in a separate observation model,
coherent passive optical projection. In a six-AP correlated scenario,
limited cooperative processing reduced mean selected-link NMSE from 0.1162
for local LMMSE to 0.0819 after one round and 0.0676 after three, with
20,352 and 61,056 neighbor bits per coherence block, respectively. Age-aware
conditioning reduced error on delayed traces, and a rank limit reduced
downstream optical pilot output at an accuracy cost. The learned residual
did not improve on the nominal model-based estimator in the reported
20 dBm test condition. The energy comparison uses an illustrative
component model.

## Research problem and related work

Cell-free arrays create a choice between processing at the AP and
transporting observations or estimates to another processing site.
The best split depends on access to spatial priors, number of pilots
relative to served users, fronthaul timing and available energy.
The reference wireless estimator follows the cell-free monograph.
Radio-stripe work motivates bounded information
exchange and studies a different sequential uplink processing topology.
Coherent interferometer meshes motivate the separate optical-field
projection. [Verified sources](REFERENCES.md)

## System and methods

Each user transmits a pilot observed by geographically distributed
multi-antenna APs. A Gaussian model supports independent channels,
Rician means, and separate antenna and AP covariance. Pilot reuse
creates a shared observation across co-pilot users. The experiment
uses maximum-ratio uplink reception and the use-and-then-forget bound.

The digital fibre model accounts for payload, adaptive quantizer scale,
protocol bits, queueing, loss and deadlines. Cooperative conditioning
uses only pilots from permitted neighbors, with de-duplication across
relays. The asynchronous version derives a covariance for samples of
different ages. The optical split folds a passive projection into the
Gaussian measurement matrix, including colored receiver noise. The
learning comparison adds a local MLP and a GraphSAGE-style residual
estimator under imperfect large-scale statistics. The energy study
evaluates a grid of powers, pilot lengths, cluster sizes, and resolutions.
[Derivations and units](SYSTEM_MODEL.md)

## Experimental methodology

The smoke suite uses five seeds per scenario. Each algorithm comparison
shares geometry, pilot and data powers, and wireless trace wherever the
experiment allows. The learning study trains each model on 12 topologies
per seed, chooses its checkpoint with four different topologies, and
evaluates on independent test topologies. Results are five-seed means
unless a single seed is specified. The JSON files preserve per-seed
values, 95% t intervals, and within-seed differences. The numbers below
come from the configuration files linked in the experiment guide.
[Reproduction commands](EXPERIMENTS.md)

The original benchmark was reproduced byte-for-byte after the numerical
edge-case fixes. The 2,280-row baseline sweep's largest empirical-to-theory
NMSE discrepancy among nonzero-error rows was 3.06 estimated block-level
Monte Carlo standard errors.

## Results

| Comparison | Measured result |
|---|---|
| Legacy baseline, reused pilots, three APs/UE, seed 42 | LS empirical/theoretical NMSE 0.6679/0.6717. LMMSE 0.1707/0.1736. Perfect CSI error was zero. |
| Central-pilot fronthaul at 1 Gbit/s per AP | Increasing resolution from 2 to 8 bits per component reduced NMSE from 0.3062 to 0.1418. Mean traffic including raw data rose from 96,000 to 96,960 bits per block. |
| Local CSI fronthaul at the same capacity | At 2 bits the local-CSI split gave NMSE 0.5467. At 8 bits both central-pilot and local-CSI estimates gave approximately 0.1418. Local combining required 113,536 bits per block at the chosen data width. |
| Correlated distributed CSI, six APs, three pilots | Local LMMSE gave 0.1162. One, two and three rounds gave 0.0819, 0.0695 and 0.0676 at 20,352, 40,704 and 61,056 neighbor bits per block. Three rounds matched central LMMSE, and the fourth round sent no additional packets. The separate processor-facing links committed 85,872 bits per block for combined outputs. |
| Asynchronous CSI at 25 m/s and 50 km | Stale joint NMSE was 1.2471 at mean neighbor age 1.49 ms. Age-aware prediction gave 0.8324, the fresh local reference gave 0.1451, and ideal synchronous neighbors gave 0.1023. |
| Hybrid optical ADC rank, five APs and 8 bits per component | Rank 1, 3 and 5 gave NMSE 0.4702, 0.1631 and 0.1006 with 320, 832 and 1,344 downstream pilot bits per block. The quantized raw-pilot reference gave 0.1006 and 1,600 bits. |
| Learned residual under shadowing, 20 dBm | Approximate local LMMSE gave 0.0898, the local MLP 0.0899, GraphSAGE 0.0947, and the ideal joint oracle 0.0417. The one-hop model-based filter gave 0.0437 while using about twice the graph model's neighbor bits. |
| Energy search under the example coefficients | Among 54 resource configurations the highest mean efficiency was 18.97 Mbit/J at 20 dBm, four pilots, five APs per UE, and 12-bit CSI. This point used 10.00 mJ per block at network NMSE 0.1565. |
| Adaptive orchestration at 19.5 Mbit/s per AP | Mean SE was 0.000 for the fixed policy, 0.398 for the threshold heuristic, and 1.017 bit/s/Hz for the greedy nominal-score policy. This is one advertised-capacity condition in the five-window trace. |

Across the five paired seeds, the three-round distributed-minus-local
NMSE difference had a 95% interval of **−0.0732 to −0.0240**. At 20 dBm,
the GraphSAGE-minus-approximate-local difference had a 95% interval of
**+0.00184 to +0.00785**. These intervals describe variation over the
simulated topologies and traces in the corresponding experiment.

## Discussion and limitations

Central and local LMMSE agree when AP observations are independent and
local statistics are correct. In the correlated case, neighborhood
expansion allows the distributed estimator to recover part or all of the
central improvement. The price is extra data movement and prior
provisioning. Rank-1 optical aggregation loses information about
individual AP channels. In the full-rank, calibrated, noiseless limit,
unitary projection preserves that information. The digital bit comparison
excludes analog modulation bandwidth and hardware complexity.

At 25 m/s, older observations can be poorly correlated with the current
channel, and treating them as current can be worse than zero reconstruction.
Prediction reduces that error but leaves a large gap to fresh pilots.
The tested graph model's test error at 20 dBm was higher than the nominal
estimator's. This result is consistent with the sensitivity to training
distribution, available features, and scale normalization.

The LOS, temporal, fibre reliability and optical processing models are
abstract. Whole-block data reservations gate SE and exclude waveform
distortion, modulation, coding, and BER. The simulations make no hardware,
standards or novelty claim. Energy coefficients are illustrative rather
than measured on a testbed. The optional adaptive experiment is an
offline policy comparison. It has no RIC or reinforcement-learning
integration.

## Future work

Calibrate AP covariance and optical noise from measurements, impose a
uniform end-to-end budget across every processing split, test pilots on
longer and field-derived trajectories, and extend the learning experiments
to temporal inputs and alternate aggregators. Verify energy parameters
on the intended hardware before interpreting Mbit/J as deployment evidence.
[References](REFERENCES.md)
