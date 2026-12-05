# Doctoral interview notes

- **What changes in cell-free massive MIMO?** A UE can be served coherently
  by several spatially distributed APs. A user-centric cluster chooses
  only the APs that contribute to that UE and limits transport and
  computation. Macro/micro tier labels remain available in the legacy scenario.
- **How is CSI acquired?** A UE transmits a known pilot. Projecting each
  antenna's samples onto the pilot gives a noisy channel observation.
  Reuse adds other UEs on the same sequence, so raising pilot transmit power
  leaves co-pilot interference in the observation.
- **Why does LMMSE improve on LS?** LS divides out the pilot amplitude.
  LMMSE uses the prior variance to shrink the observation according to the
  relative desired, co-pilot and noise powers. The independent Rayleigh
  model gives an exact, testable expected error for each estimator.
- **When can cooperation improve CSI?** When AP observations contain
  information about the target AP's channel. Distinct AP links share
  a correlated scattering component in this experiment. Each AP uses
  its own pilots, a provisioned propagation model, and the identified
  messages that reached it. Independence removes the joint gain under
  the correctly specified Gaussian model.
- **What travels on fibre?** The experiment compares raw projected pilots
  and raw antenna data, local CSI and raw data, and locally combined samples.
  The distributed path adds graph messages and separate combined-data
  packets. An AP may observe fewer pilot sequences than it serves UEs,
  making the raw-pilot payload smaller than the local CSI payload.
- **What makes CSI stale?** Observation generation, processing, queueing,
  serialization and propagation can occur in different blocks.
  The age-aware estimator uses lag-dependent covariance and conditions
  only on observations available by the evaluation time. It cannot
  recover channel innovations after the last observation.
- **Where does optical processing enter?** Phase-aligned optical fields
  carry complex pilot envelopes through a passive mixing mesh. The
  digital estimator accounts for the projected pilot matrix and colored
  receiver noise. Rank truncation discards information and reduces
  downstream pilot dimensions. Testing actual hardware would require
  measuring transfer matrices, loss, noise and phase drift.
- **When is learning useful?** The learned residual has access to a
  nominal geometric prior. It can adapt to deviations such as shadowing
  while oracle filters use a richer known simulation prior. Training,
  validation and test topologies are independent. Compare the test
  results against the nominal and oracle baselines and discuss losses
  as well as improvements.
- **How is energy efficiency evaluated?** The rate bound and configured
  bandwidth give achievable bits per block. The denominator accounts for
  UE transmission, receiver electronics, digital operations, fronthaul
  and static infrastructure. The coefficients illustrate trade-offs.
  Hardware measurements would be necessary to attach physical energy claims.
- **What would you validate next?** Estimate covariance from past pilots
  under a defined communication budget. Test the first-order fading
  assumption against measured or standardized channel traces. Compare
  optical rank selection and analog distortion using measured devices.
  Extend the learning ablation to temporal features under matched
  transport budgets.
