# Unified Experiment Plan: Information-Theoretic Dissection of World Model Training (v3)

## 0. Reference Specifications

### LeWM Architecture (Maes et al., Appendix D)
- **Encoder**: ViT-Tiny, ~5M params, patch 14, 12 layers, 3 heads, hidden dim 192. Output: CLS token → 1-layer MLP projector with BatchNorm → z_t ∈ R^192
- **Predictor**: ViT-Small, ~10M params, 6 layers, 16 heads, 10% dropout. AdaLN (zero-initialized). Causal masking. History N=3 (PushT, Cube) or N=1 (TwoRoom). Output: 1-layer MLP projector → ẑ_{t+1} ∈ R^192
- **Training**: batch 128, sub-trajectories of 4 frames, frame-skip 5, 224×224 pixels, 10 epochs. Optimizer: AdamW (verify exact LR schedule from published config and pin here before Phase 1 begins).
- **Planning**: CEM, 300 candidates, 30 iterations (PushT) / 10 (others), top 30, horizon H=5 (25 env steps)
- **SIGReg**: M=1024 projections, λ=0.1
- **Codebase**: https://github.com/lucas-maes/le-wm (jepa.py, module.py, eval.py, config/)

**Note on frame-skip**: All "one-step" transitions in this plan span 5 simulator steps. Bipartite MI trajectories of length T correspond to 5T simulator steps. Report this clearly in the paper.

### PLDM (Maes et al., Appendix C.2)
- Same encoder/predictor architecture
- Loss: L_pred + 18·L_var + 12·L_cov + 0.2·L_{time-sim} + 0.7·L_{time-var}
- Implementation included in LeWM codebase

### Datasets (Maes et al., Appendix E)

| Environment | Episodes | Avg Length | Policy | State Dim | Action Dim | Transitions (frame-skip 5) |
|---|---|---|---|---|---|---|
| TwoRoom | 10,000 | 92 | Noisy heuristic | 2 | 2 | ~184K |
| PushT | 20,000 | 196 | Expert | 5 | 2 | ~784K |
| OGBench-Cube | 10,000 | 200 | Heuristic | ~10 | ~4 | ~400K |

### Published Performance Targets

| Model | Environment | Success Rate | Source |
|---|---|---|---|
| LeWM | PushT | 96.0 ± 2.83% | Maes et al., Table 5 |
| LeWM | TwoRoom | (reported, check paper) | Maes et al., Table in main text |
| PLDM | PushT | 78.0 ± 5.0% | Maes et al., Table 5 |
| DINO-WM | PushT | 92.0 ± 1.63% | Maes et al., Table 5 |

---

## 1. Phase 1: Reproduction and Validation

No measurement experiments begin until the base infrastructure is validated. Each step has explicit pass criteria.

### 1.1. LeWM Reproduction

**Implementation**: Fork https://github.com/lucas-maes/le-wm. Install dependencies from the stable-worldmodel and stable-pretraining libraries referenced in the codebase. Verify the config/ directory contains configs for all three environments.

**Training**: Train LeWM on PushT using the published config (batch 128, 10 epochs, λ=0.1).

**Pass criteria**:
- Prediction loss curve matches the shape in Maes et al. Figure 18 (rapid descent, converges by ~100K steps)
- SIGReg loss curve matches Figure 18 (decreases then stabilizes)
- Planning success rate on PushT: **≥ 93%** over **200 test trajectories** (within one std of published 96.0 ± 2.83%; 200 trajectories give a 95% CI width of ~±4% at 96% SR, sufficient to distinguish from chance)
- S_straight on PushT: **≥ 0.5** (published: ~0.6, Figure 17)

**If pass criteria fail**: Debug training (check learning rate, batch size, data loading, SIGReg implementation). Do NOT proceed to Phase 2.

### 1.2. PLDM Reproduction

**Implementation**: Use the PLDM loss from Appendix C.2 (Eq. 8) with the coefficients in Table 2 (α=18, β=12, γ=0.2, ζ=0.7, ν=0, μ=0). Same encoder/predictor architecture as LeWM.

**Training**: Train PLDM on PushT using the same data and training schedule as LeWM (10 epochs).

**Pass criteria**:
- Planning success rate on PushT: **≥ 73%** over **200 test trajectories** (within one std of published 78.0 ± 5.0%)
- S_straight on PushT: **≤ 0.45** (published: ~0.4, Figure 17; must be lower than LeWM's)

**If pass criteria fail**: Check that all 6 loss coefficients are correctly applied, especially the VICReg variance/covariance terms. The PLDM loss is known to be hyperparameter-sensitive.

### 1.3. Autoencoder Implementation and Validation

**Implementation**: Use the same ViT-Tiny encoder as LeWM. Build a 6-layer ViT decoder (~5M params) with cross-attention from 196 learnable queries to the CLS token, outputting 224×224 images. The encoder outputs a mean and learned log-variance; the latent is sampled via reparameterization.

```
L_AE = L_recon(MSE pixel) + β_KL · KL(q(z|o) || N(0,I))
```

Grid search β_KL ∈ {**0, 0.001, 0.01, 0.1**} on PushT. The **β_KL = 0 case is a deterministic autoencoder** (no KL bottleneck) and serves as a clean test of the reconstruction objective without the confound of information suppression from the KL term. Select the β_KL that produces latent statistics closest to N(0,I) for the primary autoencoder entry in the grid. Report the β_KL = 0 variant separately if its I_total differs meaningfully (> 5%) from the selected β_KL — this disambiguates "reconstruction wastes capacity on noise" (Van Assel et al.) from "KL bottleneck suppresses information."

**Pass criteria**:
- Decoder reconstruction MSE (normalized by pixel range) on PushT training set: **< 0.01**. If this fails, the decoder is too weak; increase decoder capacity (add layers or width) and retrain.
- Latent statistics after standardization: per-dimension mean within ±0.1 of 0, std within ±0.2 of 1.

### 1.4. Random and Ground-Truth Encoders

**Random encoder**: Initialize ViT-Tiny with Xavier init. No training. Forward-pass PushT training set, compute per-dimension mean and std. Verify that standardized outputs have mean ≈ 0, std ≈ 1. Additionally verify: compute the condition number of the covariance matrix of the raw (pre-standardization) CLS+projector outputs across 10K frames. If condition number > 1000, the representation is near-degenerate and the random encoder may be unreliable; consider using a simpler random projection (random matrix applied to flattened patches) as a fallback.

**Ground-truth state**: Extract ground-truth state vectors from the simulator for each frame in the dataset. For PushT: (agent_x, agent_y, block_x, block_y, block_angle) ∈ R^5. Implement two projection variants:

- **R5_linear**: Learned linear projection W ∈ R^{5 × 192} (with bias), trained jointly with the measurement predictor (see Section 3).
- **R5_MLP**: Learned 3-layer MLP (5 → 128 → 128 → 192, ReLU, ~50K params), trained jointly with the measurement predictor. This gives the ground-truth its best possible nonlinear 192-dim embedding, making the comparison with learned encoders (which use nonlinear ViT encoders) fair.

**Pass criteria**: Verify ground-truth states are correctly extracted by checking that agent positions match rendered pixel locations (spot-check 10 frames manually).

### 1.5. Measurement Predictor Implementation

**Architecture**: 3-layer transformer, 4 heads, hidden dim 128, ~1.5M params. Two output heads:
- Mean head: Linear(128, 192) → μ̂_{t+1}
- Variance head: Linear(128, 192) → log σ̂²_{t+1}

**NLL loss**:

$$\mathcal{L}_{\text{NLL}}(z_{t+1}; \hat{\mu}_{t+1}, \hat{\sigma}^2_{t+1}) = \frac{1}{2} \sum_{j=1}^{192} \left[ \frac{(z_{t+1,j} - \hat{\mu}_{t+1,j})^2}{\hat{\sigma}^2_{t+1,j}} + \log \hat{\sigma}^2_{t+1,j} \right] + \frac{192}{2} \log(2\pi)$$

**Validation test**: Train the measurement predictor (Mode A: full conditioning) on the LeWM encoder's PushT latents for one prequential pass (M=150K). Verify:
- NLL decreases over the pass (the predictor is learning)
- Converged NLL L_final^(A) is finite and not NaN
- Predicted σ̂² values are positive and in a reasonable range (check: mean σ̂² across dimensions should be between 0.01 and 10 after standardization)

**Gaussian calibration check (variance)**: After training, compute the empirical residual variance per dimension: Var_j = mean_i[(z_{t+1,j} - μ̂_{t+1,j})²]. Compare to the predicted σ̂²_j. Report mean absolute ratio |Var_j / σ̂²_j - 1| across dimensions. **Pass criterion**: mean ratio < 0.3 (predicted variance within 30% of empirical).

**Gaussian calibration check (distributional — PIT histograms)**: For each dimension j, compute the probability integral transform (PIT): u_{i,j} = Φ((z_{t+1,j}^{(i)} − μ̂_j^{(i)}) / σ̂_j^{(i)}), where Φ is the standard normal CDF. Under a correct Gaussian model, u_{i,j} ~ Uniform(0,1). For each dimension j, run a Kolmogorov-Smirnov test of u_{:,j} against Uniform(0,1). Report:
- Fraction of dimensions where KS-test rejects at p < 0.01 (the "non-Gaussian fraction")
- Aggregate PIT histogram across all dimensions (average histogram of u values; should be flat)

**Pass criterion**: Non-Gaussian fraction < 20%. If > 20%, this cell requires MDN escalation (see Section 1.7 and Section 3.6).

### 1.6. Checkpoint Tracking MLP

**Architecture**: 2-layer MLP, hidden dim 256, ~200K params, same NLL output heads as the transformer predictor.

**Validation test**: Train on 50K LeWM-encoded PushT transitions (Mode A). Verify convergence within 500 gradient steps. Record L_final^(A) and compare to the transformer measurement predictor's L_final^(A). The MLP's L_final should be higher (less capacity) but within 2× of the transformer's value. If the MLP's L_final is wildly different, it's too weak to be a useful proxy; increase hidden dim.

**Cross-validation against transformer**: Run both the MLP and the transformer measurement predictor on 2 LeWM encoder checkpoints (early: step 5000, late: step 50000). Verify that both models agree on the direction of change in I_total between the two checkpoints. If they disagree, the MLP is not a valid proxy for Phase 6 and the full transformer must be used instead (at higher compute cost).

### 1.7. MDN (Mixture Density Network) Implementation

**Purpose**: Fallback predictor for cells where the Gaussian assumption is violated (PIT non-Gaussian fraction > 20%).

**Architecture**: Same 3-layer transformer backbone as Section 1.5. Replace the single-Gaussian output heads with a Mixture Density Network output:
- K = 5 mixture components
- Per-component: mean μ_k ∈ R^192, log-variance log σ²_k ∈ R^192
- Mixture logits: π_k ∈ R^K (softmax-normalized)
- Total additional parameters: K × (192 + 192 + 1) ≈ 1925

**NLL loss**:

$$\mathcal{L}_{\text{MDN}}(z_{t+1}) = -\sum_{j=1}^{192} \log \left[ \sum_{k=1}^{K} \pi_k \cdot \mathcal{N}(z_{t+1,j}; \mu_{k,j}, \sigma^2_{k,j}) \right]$$

Note: this assumes per-dimension independence within each component (diagonal covariance per component), which is the same assumption as the Gaussian predictor but with mixture flexibility.

**Validation test**: Train MDN on LeWM PushT Mode A for one prequential pass. Verify:
- NLL is lower than or equal to the single-Gaussian predictor (it must be, since K=1 is a special case)
- No component collapse (all 5 components have π_k > 0.01 on average)
- PIT histograms under the MDN are closer to uniform than under the Gaussian (compute PIT using the MDN CDF, which is a mixture of Gaussian CDFs)

**When to use**: Only for cells flagged by the PIT diagnostic in Section 3.6. The Gaussian predictor remains the primary model for all other cells. See Section 3.6 for the escalation protocol.

---

## 2. Phase 2: Data Preparation

### 2.1. Encode All Datasets

For each of the **6 encoder variants** (R1: LeWM, R2: PLDM, R3: Autoencoder, R4: Random, R5_linear: Ground-truth linear, R5_MLP: Ground-truth MLP) × 3 environments, encode the full trajectory dataset:

1. Forward-pass all frames through the frozen encoder
2. Standardize: compute per-dimension mean and std on the training set, apply z̃ = (z − μ)/σ
3. Store: {z̃_t, a_t, z̃_{t+1}} triples for all transitions
4. For each environment, hold out 20% of episodes as the **test set** (never used during prequential coding). The remaining 80% is the **training set** for prequential coding.

For ground-truth state (R5_linear and R5_MLP): store {s_t, a_t, s_{t+1}} triples. The projections are NOT applied yet — they will be learned during the measurement phase.

### 2.2. Subsample to Fixed M

From each encoder × environment training set, randomly subsample to **M = 150K transition pairs** (or use all transitions if fewer than 150K). This ensures prequential estimates are comparable across environments.

### 2.3. Random-Policy PushT Dataset

Collect 20,000 episodes of PushT with uniform random actions. Encode with the LeWM encoder trained on expert data (from Section 1.1). Store alongside the expert-policy encodings.

**Note**: The LeWM encoder was trained on expert data, so applying it to random-policy data tests whether the encoder's learned representation generalizes to out-of-distribution action patterns.

---

## 3. Phase 3: Core Measurement Grid

### 3.1. Prequential Protocol (Modes A and B)

For each (encoder, mode) pair, on each environment:

1. Initialize a fresh measurement predictor (random weights)
2. Shuffle the M=150K training transitions into random order
3. Process in batches of 64:
   - **Log the average NLL of the batch BEFORE the gradient update** (this is the prequential code cost)
   - Perform one AdamW step (lr=1e-4, constant)
4. After all M samples:
   - Evaluate the converged model on the **training set** → L_final_train
   - Evaluate the converged model on the held-out **test set** → L_final_test
   - Run PIT diagnostic (Section 1.5) on the test set → non-Gaussian fraction

**Mode A** (full conditioning): predictor receives (z̃_t, a_t), predicts z̃_{t+1}

**Mode B** (action-permuted): predictor receives (z̃_t, **a_t_permuted**), predicts z̃_{t+1}. Within each batch of 64, the actions are randomly permuted across transitions (i.e., transition i receives action from transition σ(i), where σ is a random permutation of {1,...,64}). The predictor architecture is identical to Mode A — same AdaLN, same parameter count. The permuted actions preserve the marginal distribution of actions exactly but destroy the statistical dependence between action and (z_t, z_{t+1}). This is strictly preferred over zeroing out actions, because it avoids architectural artifacts from feeding out-of-distribution inputs to AdaLN.

**Rationale for action-permutation over action-removal**: The measurement predictor uses AdaLN (Adaptive Layer Normalization) to condition on actions. Simply removing actions or feeding zeros creates an input distribution the architecture was never designed for, potentially introducing artifacts. Action permutation preserves the exact input statistics while eliminating only the information content, providing a clean measurement of I_{action|state}.

**For ground-truth state (R5_linear and R5_MLP)**: The measurement predictor receives the projected state. The projection (linear W or MLP) is trained jointly — it receives gradients from the NLL loss during the prequential pass. This gives the ground-truth its best possible 192-dim embedding. Note: this means R5's S_learn (see below) includes the cost of learning the projection, while R1–R4's encoders are frozen. The converged NLL (L_final) comparison is unaffected. Flag this asymmetry when reporting S_learn.

**Outputs per run**:
- Sequence of per-batch NLLs: {L_1, L_2, ..., L_B} where B = M/64 ≈ 2344
- L_final_train (evaluated on training set after convergence)
- L_final_test (evaluated on held-out test set after convergence)
- Generalization gap: Δ = L_final_test − L_final_train (reported per cell)
- **Transition learnability**: S_learn = Σ_b (64 · L_b) − M · L_final_train
- Gaussian calibration (variance): mean |Var_j / σ̂²_j − 1|
- Gaussian calibration (distributional): PIT non-Gaussian fraction

**Terminology note (v3 change)**: We use the term "transition learnability" (S_learn) rather than "prequential code length" for this quantity. Because transitions are shuffled (i.i.d. order), S_learn measures the sample complexity of learning the one-step transition kernel p(z_{t+1}|z_t,a_t) — not the temporal structure of trajectories. The connection to the prequential/epiplexity coding literature (Dawid 1984; Finzi et al. 2026) is established through the sequential bipartite MI measurement in Phase 7, which preserves temporal order.

### 3.2. Mode C (Marginal Entropy)

For each encoder × environment:

1. Train a marginal predictor (receives only a learned [START] token, predicts z̃_{t+1}) until convergence on the training set
2. Evaluate on the training set → L_final_train^(C)
3. Evaluate on the held-out test set → L_final_test^(C)

No prequential coding needed. Mode C provides only L_final values.

**Analytical sanity check**: Since z̃_{t+1} is standardized to approximately N(0,I), the optimal marginal predictor should converge to μ=0, σ²=1 per dimension, giving L_final_test^(C) ≈ (192/2)·(1 + log(2π)) ≈ 272 nats. If the converged Mode C NLL deviates from this by more than 5%, either (a) standardization is imperfect (check), or (b) the marginal distribution is non-Gaussian (the PIT diagnostic from Phase 1.5 should catch this). Report the deviation.

### 3.3. Derived Quantities

From the three converged NLLs (**all using L_final_test** for MI estimates):

$$I_{\text{total}} = L_{\text{final\_test}}^{(C)} - L_{\text{final\_test}}^{(A)} \quad \text{(total predictive information from state + action)}$$

$$I_{\text{state}} = L_{\text{final\_test}}^{(C)} - L_{\text{final\_test}}^{(B)} \quad \text{(predictive information from state alone)}$$

$$I_{\text{action}|\text{state}} = L_{\text{final\_test}}^{(B)} - L_{\text{final\_test}}^{(A)} \quad \text{(additional information from action, given state)}$$

$$\rho = \frac{I_{\text{action}|\text{state}}}{I_{\text{total}}} \quad \text{(action information fraction)}$$

**Note on algebraic identity (v3 change)**: I_total = I_state + I_{action|state} holds by construction (it's an algebraic identity: (C−A) = (C−B) + (B−A)). This is NOT a validation check. Do not report this as a consistency check in the paper — it would signal to reviewers that the derivation was not understood.

Interpretation of ρ:
- ρ ≈ 0: state alone predicts the future; actions are predictable from state or dynamics are action-independent
- ρ ≈ 1: actions carry most predictive information; dynamics are heavily action-dependent and policy is stochastic

From the prequential pass (Modes A and B only), using **L_final_train**:

$$S_{\text{learn}}^{(X)} = \sum_{b=1}^{B} 64 \cdot L_b^{(X)} - M \cdot L_{\text{final\_train}}^{(X)} \quad \text{for } X \in \{A, B\}$$

This measures the total excess NLL incurred during learning relative to the converged model, entirely within the training distribution. No train/test mixing.

**Generalization gap** (reported separately):

$$\Delta^{(X)} = L_{\text{final\_test}}^{(X)} - L_{\text{final\_train}}^{(X)} \quad \text{for } X \in \{A, B, C\}$$

Large Δ for a specific encoder indicates the measurement predictor is overfitting to encoder-specific artifacts. If Δ > 0.1 · |L_final_test| for any cell, flag it.

### 3.4. Planning and Probing Evaluation

For encoders R1 (LeWM), R2 (PLDM), R3 (Autoencoder):
- Run CEM planning on **200 test trajectories** per environment using the encoder's co-trained predictor (not the measurement predictor)
- Record planning success rate with **exact binomial 95% confidence intervals**

For all encoders R1–R4:
- Train linear probes on frozen embeddings for physical quantities (agent position, block position, block angle for PushT)
- Record probe MSE and Pearson correlation

For all encoders R1–R4:
- Compute S_straight (cosine similarity of consecutive latent velocities, Eq. 9 from Maes et al.)

For R5 (ground-truth): S_straight is computed on the linearly-projected (R5_linear) and MLP-projected (R5_MLP) trajectories and reported separately as references, not in the main S_straight column.

### 3.5. Core Grid Dimensions

| | Mode A (prequential) | Mode B (prequential) | Mode C (convergence) | Planning | Probing | S_straight |
|---|---|---|---|---|---|---|
| LeWM | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| PLDM | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Autoencoder | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Random | ✓ | ✓ | ✓ | — | ✓ | ✓ |
| Ground-truth (linear) | ✓ | ✓ | ✓ | — | — | separate |
| **Ground-truth (MLP)** | ✓ | ✓ | ✓ | — | — | separate |

× 3 environments. Total prequential runs: 6 × 2 × 3 = **36**. Mode C runs: 6 × 3 = **18**.

### 3.6. Validation Requirements for the Core Grid

Before interpreting results, the following must hold:

**Gaussian calibration (variance)**: For every cell in the grid, the mean calibration ratio |Var_j / σ̂²_j − 1| (see Section 1.5) must be < 0.3.

**Gaussian calibration (distributional — PIT escalation protocol)**: For every cell, compute the PIT non-Gaussian fraction (Section 1.5). Apply the following pre-committed escalation rule:

1. **Non-Gaussian fraction < 20%**: Gaussian predictor is adequate. Use results as-is.
2. **Non-Gaussian fraction 20–50%**: Re-run this cell with the MDN predictor (K=5, Section 1.7). Report both Gaussian and MDN results. If the encoder ranking on I_total changes between Gaussian and MDN, **use the MDN result as primary** and flag the cell.
3. **Non-Gaussian fraction > 50%**: The Gaussian is severely misspecified. Use MDN as the primary result for this cell. Report the Gaussian result only in the appendix.

This escalation protocol is pre-committed — it cannot be changed after seeing results.

**Learning rate stability**: Re-run the 3 most important cells (LeWM, PLDM, Autoencoder on PushT, Mode A) with learning rates 3e-5 and 3e-4 (in addition to default 1e-4). The encoder ranking on I_total must be preserved across all three LRs. If the ranking changes, the measurement is sensitive to optimization and results should be reported with this caveat.

**Seed stability**: Re-run the same 3 cells with 3 different random seeds (for measurement predictor initialization). Report mean ± std of I_total and S_learn. Std must be < 10% of mean for the results to be considered reliable.

**Predictor capacity check**: Re-run the same 3 cells with a larger measurement predictor (6 layers, 8 heads, 256 dim, ~6M params). If the encoder ranking on I_total changes, the 1.5M predictor is capacity-limited in a way that favors certain encoders. Report both rankings.

### 3.7. What to Observe

**(a) Encoder ranking on I_total.** Does LeWM rank highest? Does ground-truth rank highest? Compare R5_linear vs. R5_MLP: if R5_MLP >> R5_linear, the ground-truth state's predictive information is not linearly accessible and nonlinear projection matters. If LeWM beats R5_MLP on PushT or Cube, the encoder has discovered a dynamics-simplifying representation that even a nonlinear transformation of the raw state cannot match — a much stronger version of Candidate 2 than comparing against the linear projection alone.

**(b) Action information fraction ρ.** Is ρ large (dynamics are action-dependent, genuine physics learning needed) or small (state alone predicts future, action-pattern exploitation possible)? If ρ is small for PushT (expert policy), the model may be exploiting action predictability (Candidate 3).

**(c) I_total vs. Planning SR correlation.** Plot across the 9 encoder × environment combinations where planning is available (R1–R3 × 3 envs). Report Spearman rank correlation with exact binomial 95% CI. If non-monotonic, geometry matters independently of information content (Candidate 1).

**(d) LeWM vs. PLDM.** Similar I_total → JEPA prediction-only paradigm matters. LeWM dominates → SIGReg specifically matters.

**(e) Autoencoder profile.** Lower I_total than JEPA variants confirms Van Assel et al.'s prediction that reconstruction wastes capacity on irrelevant noise. If β_KL = 0 (deterministic AE) shows higher I_total than β_KL > 0 variants, the KL bottleneck was suppressing information, not the reconstruction objective per se.

**(f) Random encoder sanity check.** Must show lowest I_total and highest L^A_final across all encoders. If not, the measurement is broken.

**(g) S_learn vs. I_total consistency.** If an encoder has high I_total but low S_learn, the information is present but hard to learn in one pass — revealing an optimization accessibility gap.

**(h) Generalization gap Δ comparison.** If one encoder shows much larger Δ than others, its measurement predictor is overfitting. This could indicate the encoder's representation has spurious high-frequency structure that the predictor memorizes.

---

## 4. Phase 4: Expert vs. Random Policy (PushT Only)

### 4.1. Setup

Use the LeWM encoder (trained on expert PushT data) to encode both:
- The expert-policy dataset (from Phase 2)
- The random-policy dataset (from Phase 2.3)

Run Mode A + Mode B + Mode C measurement on both, using the same measurement predictor architecture.

### 4.2. What to Observe

| Dataset | I_total | I_state | I_{action\|state} | ρ | L^A_final |
|---|---|---|---|---|---|
| Expert policy | ? | ? | ? | ? | ? |
| Random policy | ? | ? | ? | ? | ? |

**(a) ρ comparison.** Random-policy data should have ρ closer to 1.0 (actions unpredictable from state). Expert-policy data should have ρ closer to 0 (actions predictable from state).

**(b) I_total comparison.** Random-policy data might show higher I_total (more diverse transitions expose more dynamics) despite worse planning performance.

**(c) L^A_final comparison.** Distinguishes "noisy exploration" (high L^A_final) from "diverse exploration" (low L^A_final).

---

## 5. Phase 5: λ Sweep (PushT Only)

### 5.1. Setup

Train LeWM on PushT with λ ∈ {0.01, 0.03, 0.1, 0.3, 1.0}. For each:
1. Freeze encoder
2. Run Mode A + Mode B + Mode C measurement
3. Evaluate CEM planning (**200 trajectories**)
4. Record S_straight

**Validation for each λ**: Check that training converges (prediction loss stabilizes). For λ = 0.01, SIGReg may be too weak → representation collapse. If the predictor loss is near zero AND S_straight is near zero AND probing accuracy is near random, the encoder has collapsed. Record this as a data point (collapsed encoder), not an error.

### 5.2. What to Observe

| λ | I_total | L^A_final | S^A_learn | S_straight | Planning SR | Collapsed? |
|---|---|---|---|---|---|---|
| 0.01 | ? | ? | ? | ? | ? | ? |
| 0.03 | ? | ? | ? | ? | ? | ? |
| 0.1 | ? | ? | ? | ? | ? | ? |
| 0.3 | ? | ? | ? | ? | ? | ? |
| 1.0 | ? | ? | ? | ? | ? | ? |

**(a) Non-monotonicity in I_total.** Peak at intermediate λ means there's a sweet spot for structural information.

**(b) I_total vs. Planning SR decorrelation.** I_total increases but Planning SR drops → geometry matters independently (Candidate 1).

**(c) S_straight vs. I_total relationship.** Same direction or decoupled? High straightening with low I_total = encoder simplified by discarding information. Low straightening with high I_total = rich dynamics in a curved space.

**(d) S_learn vs. I_total across λ.** If they diverge, λ affects learnability differently from information content.

---

## 6. Phase 6: Training Dynamics (PushT Only)

### 6.1. Setup

During LeWM training on PushT (Phase 1.1), save encoder checkpoints every 5000 training steps (~12 checkpoints across 10 epochs).

At each checkpoint:
1. Freeze encoder, encode 50K held-out transitions
2. Run Mode A + Mode B using the 2-layer MLP measurement model (from Section 1.6, validated in Section 1.6 cross-validation) on the 50K samples
3. Train Mode C (marginal) MLP to convergence
4. Compute I_total(t), I_state(t), I_{action|state}(t), ρ(t), L^A_final(t)
5. Compute S_straight(t) on the encoded held-out trajectories

### 6.2. What to Observe

Plot I_total(t), ρ(t), L^A_final(t), S_straight(t) as functions of training step.

**(a) Phase transitions.** Sharp changes in I_total slope indicate transitions between learning different types of structure.

**(b) ρ(t) trajectory.** Does ρ start high (action conditioning is valuable because the encoder hasn't learned dynamics) and decrease (encoder captures dynamics, reducing action's relative contribution)?

**(c) S_straight(t) vs. I_total(t).** Do they increase in lockstep, or does one lead/follow?

**(d) L^A_final(t).** Monotonically decreasing (encoder steadily improves) or non-monotonic (encoder trades off detail for predictability)?

---

## 7. Phase 7: Bipartite MI (All Environments)

This phase provides the formal connection to the prequential/epiplexity coding literature and the bipartite MI scaling framework (Li et al., 2503.04725). Unlike the shuffled single-step measurements in Phase 3, this phase processes data in temporal order and measures multi-step dependencies.

### 7.1. Setup

For each encoder × environment, for trajectory length T ∈ {20, 50, 100}:

1. Encode a held-out set of 1000 trajectories of length T
2. Split: 800 trajectories for training, 200 for evaluation
3. Train a "full" NLL measurement predictor on the 800 training trajectories (predictor sees all history via causal masking)
4. Train a "reset" NLL measurement predictor on **T/2-length trajectory segments** drawn from the second half of the 800 training trajectories, **plus additional independent T/2-length segments** from the training set to match the total number of training tokens seen by the "full" predictor. This ensures both predictors see the same amount of training data; the only difference is that the "reset" predictor never conditions on the first-half context.
5. Evaluate BOTH predictors on the 200 evaluation trajectories

### 7.2. Bipartite MI Estimate

$$\hat{I}^{BP} = \frac{1}{T/2} \sum_{t=T/2+1}^{T} \left[ \mathcal{L}^{\text{reset}}_t - \mathcal{L}^{\text{full}}_t \right]$$

averaged over the 200 evaluation trajectories.

**Negative value handling**: Report the fraction of evaluation trajectories with negative Î^BP. If > 20% are negative, flag the estimate as unreliable for that configuration.

### 7.3. What to Observe

**(a) Cross-encoder comparison at fixed T.** Which encoder retains the most long-range dependencies? Compute retention ratio = Î^BP(encoder) / Î^BP(ground-truth). All representations use the same 192-dim predictor, so values are directly comparable.

**(b) T-dependence.** Growing Î^BP with T = long-range structure exists. Saturating = near-Markovian dynamics. TwoRoom should grow (door navigation requires multi-step info). PushT may saturate faster.

**(c) Effective planning horizon.** If Î^BP saturates at T₀, planning beyond T₀/2 steps is uninformed.

**(d) Connection to transition learnability.** Compare the single-step I_total (Phase 3) with the per-step bipartite MI Î^BP at T=20. If Î^BP >> I_total / T, there is significant multi-step structure beyond what single-step measurements capture. If Î^BP ≈ 0 for all T, the dynamics are effectively Markovian in the encoder's representation and the single-step measurements in Phase 3 are sufficient.

---

## 8. Outputs and Deliverables

### Main Table

| Env | Encoder | I_total | I_state | I_{action\|state} | ρ | L^A_final | S^A_learn | Δ^A | Planning SR | S_straight | PIT flag |
|---|---|---|---|---|---|---|---|---|---|---|---|

6 encoder variants × 3 environments. S_straight marked N/A for ground-truth (reported separately as reference). PIT flag column indicates whether MDN escalation was triggered.

### Key Figures

**Figure 1**: I_total vs. Planning SR scatter (9 points: R1–R3 × 3 envs, colored by encoder). Tests Candidate 1. Include Spearman ρ with CI.

**Figure 2**: I_total bar chart: learned encoders vs. ground-truth (both R5_linear and R5_MLP), per environment. Tests Candidate 2. The gap between R5_linear and R5_MLP quantifies the importance of nonlinear state projection.

**Figure 3**: ρ grouped bar chart across encoders and environments. Tests Candidate 3.

**Figure 4**: ρ paired comparison: expert vs. random policy on PushT. Sharpest test of Candidate 3.

**Figure 5**: λ sweep panels: I_total, Planning SR, S_straight vs. λ on PushT. Tests Candidate 1 + structure-geometry.

**Figure 6**: Training dynamics multi-panel: I_total(t), ρ(t), S_straight(t) on PushT. Tests Candidate 4.

**Figure 7**: Bipartite MI Î^BP vs. T for each encoder on PushT. Shows retained temporal dependencies. Connects to theory.

### Appendix

**PIT diagnostic plots**: For each encoder × environment, aggregate PIT histogram. Cells where MDN was triggered shown with both Gaussian and MDN results overlaid.

**Gaussian calibration plots**: For each encoder × environment, scatter of predicted σ̂² vs. empirical residual variance across dimensions. Mean calibration error reported. Any encoder × environment with > 30% calibration error is flagged.

**S_learn vs. I_total consistency plot**: Scatter across all encoder × environment combinations. Highlights cases where the two measures disagree (information present but hard to learn, or vice versa).

**Generalization gap table**: Full Δ values for all cells, highlighting any > 10% relative gap.

**Autoencoder β_KL ablation**: I_total for β_KL ∈ {0, 0.001, 0.01, 0.1} on PushT. Disambiguates KL bottleneck from reconstruction objective.

---

## 9. Interpretation Matrix

The findings map onto a 2×2 matrix:

| | ρ ≈ 1 (actions carry most info → dynamics learning needed) | ρ ≈ 0 (state alone predicts → action patterns exploitable) |
|---|---|---|
| **I_total predicts Planning SR** | Expected, confirmatory. Write-up: Van Assel et al. theory extends to dynamics prediction. | Surprising: performance despite action-pattern exploitation. |
| **I_total does NOT predict Planning SR** | Surprising: information content doesn't determine planning success. Geometry matters independently. | Both surprising: model exploits action patterns AND information doesn't predict performance. Major negative result. |

Any cell is publishable. The experiment produces the data to determine which cell describes reality.