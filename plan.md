## **1. Complete experiment roadmap**

Notation: \\(D\\) = ambient dimension, \\(d\\) = intrinsic dimension, \\(r\\) = clean-data linear rank, \\(h\\) = network width.

| Experiment                    | Variable changed     | Variables fixed         | What it should convey                                                                                 |
| ----------------------------- | -------------------- | ----------------------- | ----------------------------------------------------------------------------------------------------- |
| **E0 — JiT reproduction**     | \\(D\\)              | \\(d=1,r=2,h=256\\)     | Does increasing ambient dimension disproportionately hurt v/ε-prediction?                             |
| **E1 — Fourier rank**         | \\(r=2K\\)           | \\(d=1,D=512,h=256\\)   | Is low intrinsic dimension sufficient for successful x-prediction, even when linear rank is high?     |
| **E2 — Intrinsic dimension**  | \\(d\\)              | \\(r=128,D=512,h=256\\) | Does intrinsic dimension independently explain the prediction gap when covariance rank is controlled? |
| **E3A — Width scaling**       | \\(h\\)              | \\(D,d,r\\)             | Can increasing network capacity selectively rescue v-prediction?                                      |
| **E3B — Capacity ratio**      | \\(D,h\\)            | \\(d,r\\)               | Does performance track \\(D/h\\) across different ambient dimensions?                                 |
| **E4 — Bottleneck bypass**    | Noise bypass pathway | \\(D,d,r,h\\)           | Is the inability to preserve orthogonal noise information responsible for v-prediction's failure?     |
| **E5 — Theoretical analysis** | Rank constraints     | Known data covariance   | Can architectural approximation bounds explain the observed errors?                                   |

## **2. Evaluation metrics**

Use the same metrics across all experiments wherever applicable.

| Metric                                 | What it conveys                                            | Priority   |
| -------------------------------------- | ---------------------------------------------------------- | ---------- |
| Held-out velocity MSE                  | Fair comparison under a common objective                   | Essential  |
| Converted x-space NMSE                 | Actual clean-data reconstruction quality                   | Essential  |
| Normalized orthogonal residual energy  | Failure to remove noise outside the data subspace          | Essential  |
| Normalized sliced Wasserstein distance | Quality of the generated distribution                      | Essential  |
| In-subspace MSE                        | Ability to reconstruct clean-data structure                | Essential  |
| Effective output weight rank           | How many output directions the model effectively utilizes  | Diagnostic |
| In-subspace weight energy fraction     | Whether the model specializes in clean-data directions     | Diagnostic |
| Output singular value spectrum         | Distribution of representational capacity                  | Diagnostic |
| Per-timestep MSE                       | Whether failure is concentrated at particular noise levels | Diagnostic |
| Theoretical rank-based lower bound     | Unavoidable architectural approximation error              | Diagnostic |
| Convergence curves                     | Whether insufficient training explains the gap             | Control    |

## **3. Main figures for each experiment**

| Experiment | X-axis                           | Y-axis / metrics                                      |
| ---------- | -------------------------------- | ----------------------------------------------------- |
| E0         | Ambient dimension \\(D\\)        | Velocity MSE, orthogonal energy, generated samples    |
| E1         | Linear rank \\(r\\) or \\(r/h\\) | Velocity MSE, x-NMSE, effective rank                  |
| E2         | Intrinsic dimension \\(d\\)      | Velocity MSE gap, x-NMSE gap                          |
| E3A        | Network width \\(h\\)            | Velocity MSE, orthogonal energy                       |
| E3B        | Capacity ratio \\(D/h\\)         | Prediction performance gap                            |
| E4         | Standard vs. bypass architecture | Velocity MSE, orthogonal energy, Wasserstein distance |
| E5         | Capacity ratio \\(D/h\\)         | Empirical error vs. theoretical bound                 |

Report mean ± standard deviation across five seeds, with paired confidence intervals for the main performance gaps.

## **4. How everything connects**

**E0**

**Establish the phenomenon**

Noise-containing targets struggle in high dimensions.

**E1**

**Challenge the original explanation**

Low intrinsic dimension might not guarantee easy x-prediction.

**E2**

**Isolate intrinsic dimension**

Determine whether intrinsic dimension independently matters.

**E3**

**Test our alternative hypothesis**

Determine whether relative architectural capacity explains failure.

**E4**

**Verify the mechanism**

Test whether bypassing the noise bottleneck rescues velocity prediction.

**E5**

**Explain mathematically**

Connect the observations to rank and approximation theory.

## **5. Central hypothesis to test**

The most important result is the prediction gap:

\\[ \Delta=\mathcal L_v-\mathcal L_x \\]

Investigate whether this gap is better explained by:

\\[ \underbrace{D/d}\_{\text{Intrinsic geometry}} \quad\text{or}\quad \underbrace{D/h,\\;r/h}\_{\text{Representational capacity}} \\]

**E1, E2 and E3 are the core discriminating experiments.** E0 establishes the baseline, while E4 and E5 strengthen the mechanistic explanation. Together, they should establish whether intrinsic dimension alone is sufficient, or whether architectural capacity provides a better explanation—without assuming either conclusion beforehand.