# Mathematical system model

## Geometry, channels, and pilots

There are \(L\) APs, each with \(M\) antennas, and \(K\) single-antenna UEs.
The `(L, M, K)` tensor stores one coefficient per AP antenna and UE.
The large-scale power gain \(\beta_{lk}\) equals
`(c / (4π f_c))² max(d_lk, 1 m)^(-α) 10^(X_lk/10)`, using numerical
distances in metres relative to a 1 m reference. Here \(c\) is the
speed of light, \(f_c\) is carrier frequency in Hz, \(d_{lk}\) includes
AP antenna height, \(\alpha\) is the LOS or NLOS exponent, and \(X_{lk}\)
is Gaussian shadowing in dB. The LOS flag is drawn independently at
the configured probability. AP placements use a square area, and users
can be uniform or hotspot-distributed. The legacy geometry is also available.

Let \(h_k\) be the AP-major vector channel to UE \(k\). It has a circular
Gaussian scattered component and a fixed mean \(\mu_k\) with independent phase
at each coefficient. For Rician factor \(\kappa\) on a LOS link, the
scattered power is \(s_{lk}=\beta_{lk}/(1+\kappa)\), and the mean has
squared modulus \(\beta_{lk}-s_{lk}\). NLOS and Rayleigh links use
\(\kappa=0\). For a real spatial coefficient \(r_a\), the array
correlation matrix is \(T_{mn}=r_a^{|m-n|}\). The AP matrix
\(S=(1-r_l)I+r_l\mathbf 1\mathbf 1^T\) has an independent parameter
\(r_l\). With \(D_k=\operatorname{diag}(\sqrt{s_{lk}})\), the covariance
is \(R_k=(D_k S D_k)\otimes T\). Each UE draws an independent Gaussian
channel, using real and imaginary components of variance one-half before
covariance shaping. The resulting total coefficient power is \(\beta_{lk}\).
The implementation checks Hermitian symmetry and positive semidefiniteness.

With \(\tau_p\) pilot symbols, transmit power \(p_p\) in watts, and
\(q=\tau_p p_p\), matched filtering with a unit-norm pilot gives

```text
y_lp = sqrt(q) Σ_{i ∈ P_p} h_li + n_lp,  n_lp ~ CN(0, σ² I_M)
```

\(P_p\) contains the UEs assigned pilot \(p\) and \(\sigma^2\) is the
receiver noise power per complex projected sample. Pilot power in dBm
converts to watts as \(10^{(P_{dBm}-30)/10}\). The received SNR sweep
uses the median of \(q\beta_{lk}/\sigma^2\) across all links before
co-pilot interference. This differs across deployments and pilot lengths.
Greedy assignment penalizes pairs with overlapping normalized AP power profiles.
Clustering compares long-term gains using single AP, strongest N, a dB
margin relative to the strongest AP, or full cooperation.

## Estimation and uplink

LS uses \(y_{lp}/\sqrt{q}\). Under the independent Rayleigh baseline,
its MSE per coefficient equals \(\sum_{i\in P_p\setminus k}\beta_{li}
+\sigma^2/q\). Write this as \(e_{LS}\). Oracle scalar LMMSE uses
\(\sqrt{q}\beta_{lk} y_{lp}/(q\sum_{i\in P_p}\beta_{li}+\sigma^2)\).
Its MSE is \(\beta_{lk} e_{LS}/(\sum_i\beta_{li}+\sigma^2/q)\).
When the channels have known nonzero means, the solver centers the
observations and restores the target channel mean. General filters solve
\(\hat h=\mu_h+R_h C^H(CR_hC^H+R_n)^{-1}(z-C\mu_h)\), where \(C\)
is the pilot and observation transform and \(R_n\) is the effective
measurement noise covariance. The implementation uses linear solves.

For cluster mask \(D_{lk}\), maximum-ratio combining multiplies the received
data by \(\hat h_{lk}^H D_{lk}\). If \(g_{ki}\) is the resulting effective
gain for UE \(i\) at the combiner for UE \(k\), and \(v_k\) stacks the
combiner weights, the equal-power uplink use-and-then-forget bound is

```text
SE_k = (1 - τ_p / τ_c) log₂(1 + |E g_kk|² /
         (Σ_i E |g_ki|² - |E g_kk|² + (σ²/p_data) E ||v_k||²))
```

\(\tau_c\) is coherence-block length and \(p_{data}\) is transmit power
per UE data symbol. Sample averages estimate each expectation. NMSE divides
mean squared error summed across active coefficients by their expected
power. Network NMSE charges unserved coefficients the error of zero
reconstruction and uses all-link expected power, enabling comparisons across
cluster sizes. Perfect CSI is a simulation oracle scored on the same bound.
[Cell-free reference model](https://arxiv.org/abs/2108.02541)

## Digital optical fronthaul

A directed link with capacity \(C_b\) bit/s and fibre length \(d_f\) metres
serializes a \(B\)-bit packet in \(B/C_b\) seconds. Its propagation delay
is \(d_f/(2\times10^8)\). The arrival time adds computation and fixed
processing delay, waiting behind prior serialized packets, serialization,
propagation, and bounded nonnegative uniform jitter. Capacity admission can
reject a packet before serialization. Lost packets consume link service.
Packet and AP outages, deadlines, and timestamped out-of-order arrival are
explicit. The reported bits count committed service and can include a
backlog extending beyond the evaluation window. Utilization clips actual
serialization intervals to that window. Link reliability uses configured
probabilities independent of wireless SNR.

For \(b\) bits per component, each selected complex coefficient costs
\(2b\) bits, plus a configurable header and 64 bits for an adaptive
quantizer range. The midrise quantizer independently rounds real and
imaginary parts within a shared symmetric range. Fixed range uses agreed
values. An all-zero adaptive range signals an all-zero payload. Saturation
counts components outside a fixed range. Full CSI payload is \(2LMKb\)
bits per snapshot. CSI transport uses one packet per active AP with
selected UEs, while raw-pilot transport uses \(2M\tau_pb\) bits per active
AP. Raw antenna data use \(2M b_d(\tau_c-\tau_p)\) bits per AP for
\(b_d\) bits per real data component. Local combining changes \(M\)
to the number of served UEs at that AP. Bit attribution per UE shares an
AP's service budget among its associated users. Whole-block data reservations
gate which AP contributions reach the processor. Data sample distortion
is outside the CSI model.

## Distributed and asynchronous estimation

APs exchange pilot packets over an undirected nearest-neighbor graph
implemented with directed links. Each receiver conditions its own channels on its
own observation and the de-duplicated set of received origins. Relays retain
packet contents and identifiers. Per round, messages use disjoint graph
links and must arrive before that round's deadline. Phase 4 conditions on
the known subset covariance from the Gaussian model. The exact guarantee
applies to unquantized pilots under the assumed model. Quantized messages
use the same decoder as an approximation. Model covariance matrices are
provisioned from prior information. Estimating or communicating that prior
is outside the per-update bit budget. Distinct AP channel coefficients are
retained throughout. Output combining uses additional CPU-facing links and
one independent block reservation.

For \(s\) available APs, rotation into the common array covariance
eigenbasis gives one \(s\)-by-\(s\) system per pilot and antenna eigenmode.
A cold solve scales as \(O(\tau_p M s^3)\) per target AP, excluding right-hand
sides for multiple co-pilot UEs. Linear filter application scales as
\(O(MsK+M^2(s\tau_p+K))\) per AP. Cached filters amortize solves when
source subsets and ages repeat. With independent AP channels and correct
statistics, central conditioning reduces to local LMMSE. Shared spatial
structure supplies the additional information needed for cooperation.
[Sequential cell-free processing reference](https://arxiv.org/abs/2012.13928)

With block spacing \(\Delta t\), the centered channel follows
\(h_t-\mu=\rho(h_{t-1}-\mu)+\sqrt{1-\rho^2}\,w_t\), where each
innovation uses the specified spatial covariance. The default positive
correlation is \(\exp(-\Delta t/T_c)\), with the configurable time
constant \(T_c=0.423/f_D\), \(f_D=v f_c/c\), and speed \(v\) in m/s.
An explicit stationary \(\rho\) is also supported. This exponential
model approximates temporal correlation over successive blocks.

A packet contains source, destination, generation and arrival timing,
version, payload and bits. A local node updates its buffer only after
the corresponding computation or receive event. At evaluation block \(t\),
the age of observation \(i\) is \(a_i=t-t_i\) blocks. The predictor scales
target cross-covariance by \(\rho^{a_i}\) and observation cross-covariance
by \(\rho^{|a_i-a_j|}\), preserving a causal Gaussian conditioning
interpretation. An age-rejection baseline applies a user-selected limit.
The stale baseline assumes all buffered observations are current.
[Channel-aging reference](https://arxiv.org/abs/1305.6151)

## Optical computation

Each AP's complex baseband pilot component is represented by the optical
field's in-phase and quadrature envelope. An ideal coherent passive mesh
mixes the AP inputs for one antenna/pilot index at a time. The simulator
keeps the first \(r\) rows of a real orthonormal DCT basis across APs.
The remaining ports are unobserved, which limits the number of downstream
pilot streams. The field relation is \(z=A_{opt}y+n_{opt}\). Insertion
loss \(\ell\) dB scales amplitudes by \(10^{-\ell/20}\). Coefficient
rounding is followed by rescaling to operator norm at most one. Optional
input phase error is constant within a topology. With calibrated operation,
the decoder knows the actual transfer matrix.

For observation vectors stacked by AP and antenna, use
\(A=A_{opt}\otimes I_M\) and \(C=\sqrt q[A,\ldots,A]\) over
the co-pilot channels. Effective noise covariance is
\(R_n=\sigma^2 AA^H+\sigma_{opt}^2 I\), with independent circular
processing noise of variance \(\sigma_{opt}^2\) in baseband units.
The hybrid split quantizes \(z\) with a digital ADC and applies the
linear Gaussian filter as an approximation. Bits correspond to
digitized pilot outputs. The upstream analog channels require coherent,
phase-referenced modulation and demodulation, and their optical
bandwidth and component budgets are outside these bit counts. A passive
mesh is a physical motivation for this field-projection abstraction.
[Coherent photonics](https://doi.org/10.1038/nphoton.2017.93) · [Multiport mesh](https://arxiv.org/abs/1603.08788)

## Learning and energy

Learning inputs are scaled real and imaginary LS and nominal LMMSE
estimates, nominal received SNR and pilot reuse counts. Nominal power
comes from geometry and the configured path-loss exponent. Simulated
true CSI enters the MSE label only. Feature statistics and weights
come from training topologies. Validation chooses the minimum-loss
checkpoint, and test topologies and traces use an independent seed stream.
The residual MLP uses local features. The graph estimator uses a
GraphSAGE-style concatenation of local states and the mean of received
neighbor messages. Fixed-range messages quantize values in [-1, 1] and are
admitted only if each edge can carry its payload in one round. The main
loss is MSE in the nominal-scale complex component representation.
[GraphSAGE](https://arxiv.org/abs/1706.02216)

For symbol time \(T_s\), UE pilots use \(Kp_p\tau_pT_s\) joules and UE
data uses \(Kp_{data}(\tau_c-\tau_p)T_s\). Static infrastructure,
receivers, transceivers and an optional optical processor are configured
in watts and integrated over one block. Fronthaul adds committed bits
times joules per bit, and computation adds complex multiply-accumulates
times joules per operation. Configured static transceiver power excludes
the dynamic energy already charged per bit. Energy efficiency divides
\(B_w\tau_cT_s\sum_k SE_k\) by total energy, where \(B_w\) is bandwidth
in Hz. This gives an achievable-information proxy in bit/J, based on the
SE bound rather than decoded traffic. Coefficients are illustrative.
[Energy-efficiency reference](https://arxiv.org/abs/1702.07601)
