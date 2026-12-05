# Optical projection realism

## What the photonic hardware can implement

The simulator’s ideal matrix is the first r rows of an L-port orthonormal discrete cosine transform. An L-port interferometer can implement the full real orthogonal transform as a unitary field operation. Reading r output ports realizes the projection; the number of coherent input channels stays L. The reference code reduces the DCT to adjacent two-mode rotations and diagonal signs, then reconstructs it in reverse order. For eight inputs this uses 28 rotations. A physical implementation can use phase-shifter and beam-splitter stages, such as a Mach–Zehnder interferometer (MZI) mesh. The numerical decomposition demonstrates ideal realizability. Device layout, footprint, and insertion loss require a photonic design. [Clements et al., universal multiport interferometers](https://arxiv.org/abs/1603.08788)

A candidate bench setup would modulate one optical field per AP with the complex baseband pilot sample, align the corresponding samples in time, combine only channels that share a coherent optical carrier, and use coherent I/Q receivers on the selected outputs. A common laser or equivalent phase reference and active tracking are needed for a predictable field transfer. Intensity-only detection yields squared field magnitude and would change the estimator. Fiber delay compensation, modulator bias, linear dynamic range, detector noise, and the control budget for calibration need to be measured separately.

## Sensitivity experiment

The [mesh simulation](../ai_5g_load_balancing/cell_free/optical_mesh.py) applies independent static Gaussian angle offsets to adjacent rotations. The perturbed full mesh stays unitary before attenuation. The study adds 3 dB of uniform insertion loss and post-mesh complex Gaussian receiver noise with variance half that of a wireless receiver sample. These values are sensitivity settings. Actual MZI errors can be structured, and a real mesh can have port-dependent loss, coherent leakage, bandwidth limits, and time-dependent phase drift. The nominal decoder assumes the intended mesh, while the calibrated decoder receives the exact perturbed transfer as an ideal reference. [Hamerly et al., self-configuration in the presence of fabrication errors](https://arxiv.org/abs/2106.03249)

With eight APs, five seeds, and 0.20 rad standard deviation per rotation, the full-rank nominal decoder gave **0.1851 NMSE**, versus **0.0832** with calibration. For rank 4, the corresponding means were **0.3109** and **0.1913**. At full rank and zero offset, both gave **0.0832**. In the full-rank case, the ideal decoder can compensate for the changed unitary field rotation. Rank reduction changes which subspace is observable. Even with perfect calibration, information in discarded modes cannot be recovered from those outputs.

![Simulated CSI NMSE across mesh-angle offsets for calibrated and nominal decoders](figures/optical-mesh.png)

## What still needs experimental validation

Measure the complex transfer matrix across the pilot bandwidth, over temperature, and over the intended calibration interval. Compare intended and measured singular values and output noise covariance. Replace the simulated matrix and noise in the estimator with those measurements, then record input alignment accuracy, calibration time, analog bandwidth, and receiver power along with CSI error. A reduction in downstream ADC streams alone provides no accounting of source modulators, optical paths, phase tracking, or mesh power.
