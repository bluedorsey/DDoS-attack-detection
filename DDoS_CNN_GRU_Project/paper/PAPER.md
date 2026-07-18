# ADF-MSDA-CGNet: Scientific Writing Support

Publication-ready building blocks for an IEEE manuscript on
**ADF-MSDA-CGNet** (Adaptive Dynamic Feature Gating + Multi-Scale Dual
Attention CNN-GRU Network) for DDoS detection in Software-Defined Networks.

All numeric results referenced below are produced by the experiment runner
and live in `experiments/<run>/results/`. **Never copy numbers into the
manuscript by hand from anywhere else** — every table maps to a generated
CSV/JSON named in its caption.

---

## 1. Architecture description (Section III material)

ADF-MSDA-CGNet processes each SDN flow record as a one-dimensional feature
sequence and produces a benign/attack probability. The network comprises
four stages. First, an Adaptive Dynamic Feature Gating (ADFG) module learns
a per-flow, per-feature importance weight through a lightweight gating MLP,
suppressing uninformative features while a residual path preserves the
original signal. Second, a Multi-Scale Residual CNN (MSR-CNN) extracts
spatial feature interactions through three parallel convolutional branches
with kernel sizes 3, 5, and 7, whose outputs are fused by a pointwise
convolution and stabilized by a residual shortcut. Third, a GRU models
sequential dependencies across the extracted feature maps. Finally, a Dual
Attention Fusion Module (DAFM) computes channel attention (which GRU hidden
channels matter) and temporal attention (which positions matter) and merges
the two summaries through a learnable gated fusion, feeding a
sigmoid-activated classification head.

## 2. Mathematical formulation

Notation: a flow record is x ∈ ℝ^F (F features after preprocessing);
σ denotes the logistic sigmoid; δ denotes GELU; ⊙ is element-wise product.

### 2.1 Adaptive Dynamic Feature Gating (ADFG)

    g = σ( W₂ · δ( W₁ x + b₁ ) + b₂ ),   g ∈ (0,1)^F          (1)
    x̃ = x ⊙ g + x                                             (2)

W₁ ∈ ℝ^{F/r × F}, W₂ ∈ ℝ^{F × F/r} with reduction ratio r (default r = 2).
Eq. (2)'s residual term guarantees x̃ ∈ [x, 2x] element-wise, so the gate
re-weights features without ever destroying information; if g → 0 the model
degrades gracefully to the ungated input.

### 2.2 Multi-Scale Residual CNN (MSR-CNN)

For input U ∈ ℝ^{T×C} and branch kernel sizes k ∈ {3,5,7}:

    B_k = SD( δ( BN( Conv1D_k(U) ) ) )                        (3)
    M   = Concat(B₃, B₅, B₇) ∈ ℝ^{T×3C'}                      (4)
    V   = δ( BN( Conv1D_1(M) ) + P(U) )                       (5)

SD is spatial dropout, BN batch normalization, Conv1D₁ the pointwise fusion
convolution, and P a 1×1 projection matching channel dimensions for the
residual sum. MaxPooling (stride 2) follows each block.

### 2.3 Dual Attention Fusion Module (DAFM)

Let H = [h₁,…,h_T] ∈ ℝ^{T×U} be the GRU hidden-state sequence.

Channel (feature) attention:

    c = σ( W_c2 · δ( W_c1 · mean_t(H) ) ) ∈ (0,1)^U           (6)
    s_ch = mean_t( H ⊙ c )                                    (7)

Temporal attention (additive):

    e_t = vᵀ tanh( W_t h_t ),   α = softmax(e) ∈ ℝ^T          (8)
    s_tp = Σ_t α_t h_t                                        (9)

Learnable gated fusion:

    γ = σ( W_g [s_tp ; s_ch] )                                (10)
    z = δ( W_f ( γ ⊙ s_tp + (1−γ) ⊙ s_ch ) )                  (11)

The gate γ lets the network decide per sample whether the temporal or the
channel view is more informative, replacing naive concatenation.

Classification head: ŷ = σ( w_oᵀ Dropout(δ(W_d z)) + b_o ).

Loss: binary cross-entropy with label smoothing ε = 0.05:
    L = −[ y' log ŷ + (1−y') log(1−ŷ) ],  y' = y(1−ε) + ε/2.  (12)

## 3. Algorithm pseudocode

    Algorithm 1: ADF-MSDA-CGNet forward pass
    Input: flow features x ∈ ℝ^F
    Output: attack probability ŷ ∈ (0,1)
    1:  g ← σ(W₂ δ(W₁x))                     ▷ ADFG gate, Eq. (1)
    2:  x̃ ← x ⊙ g + x                        ▷ gated residual, Eq. (2)
    3:  U ← reshape(x̃, [F, 1])
    4:  for each MSR block do
    5:      B_k ← SD(δ(BN(Conv1D_k(U)))), k ∈ {3,5,7}
    6:      U ← MaxPool(δ(BN(Conv1D₁([B₃;B₅;B₇])) + P(U)))
    7:  H ← GRU(U)                            ▷ return all hidden states
    8:  c ← channel attention(H)              ▷ Eq. (6)
    9:  α ← temporal attention(H)             ▷ Eq. (8)
    10: z ← δ(W_f(γ ⊙ s_tp + (1−γ) ⊙ s_ch))   ▷ Eqs. (10)–(11)
    11: return ŷ ← σ(w_oᵀ Dropout(δ(W_d z)))

    Algorithm 2: Leakage-free training protocol
    1:  split D into D_train / D_test, stratified, fixed seed
    2:  drop constant / redundant features decided on D_train only
    3:  D_train ← SMOTE(D_train)              ▷ test set untouched
    4:  fit StandardScaler on D_train; transform both splits
    5:  train with AdamW + cosine annealing, label smoothing,
        gradient clipping, early stopping on a validation split
        carved from D_train
    6:  evaluate once on D_test

## 4. Complexity analysis

With F features, T the post-CNN sequence length, C convolution filters and
U GRU units:

* ADFG: O(F²/r) parameters and FLOPs — negligible (< 1% of the model).
* MSR-CNN: O((3+5+7)·C·C_in·T + 3C²T) per block; the three branches run in
  parallel and add ≈ 3× the cost of one standard Conv1D layer.
* GRU: O(3(C·U + U²)·T), the dominant sequential cost.
* DAFM: O(U²/r + U·T) — two small MLPs and one softmax; cheaper than a
  second GRU layer or full self-attention's O(T²U).

Overall inference remains O(T·(C² + U²)), the same order as the CNN-GRU
baseline; measured parameters, FLOPs, latency and throughput are in
`results/computational_report.json` and `results/ablation_computational.csv`.

## 5. Ablation discussion (template — fill from `results/ablation_results.csv`)

> Table AB reports the eleven ablation configurations. Adding ADFG alone to
> the CNN-GRU backbone changes F1 by [Δ from module_contributions.csv];
> MSR-CNN alone by [Δ]; DAFM alone by [Δ]. Pairwise combinations show
> [complementary / overlapping] effects, and the full model attains the
> best [metric(s)], indicating the modules address distinct failure modes:
> ADFG input relevance, MSR-CNN multi-scale signatures, DAFM decision
> focus. [If any module does NOT improve validation performance, report
> that honestly and keep it out of the final model.]

## 6. Experimental discussion (template)

* Baselines (Table BC, `results/baseline_comparison.csv`): 12 models under
  identical preprocessing/splits/seeds.
* Cross-validation (`results/kfold_cv.json`): report mean ± std; folds
  re-fit SMOTE and scaling internally, so no optimistic bias.
* Robustness (Table RB, `results/robustness.csv`): report accuracy/F1 drops
  under the five perturbation families.
* Explainability: SHAP global rankings (`results/shap_importance.json`)
  vs the ADFG gate (Fig. gate_vs_shap); report the Pearson r between mean
  gate weight and mean |SHAP|, and the before/after-gating ranking shift
  (`results/shap_gate_comparison.csv`).

## 7. Limitations

1. Single dataset (Aiken Kazin SDN, binary labels); cross-dataset
   generalization (e.g., InSDN, CIC-DDoS2019) is not evaluated.
2. Flow-level records, not raw packet streams; detection latency in a live
   controller loop is not measured.
3. SMOTE synthesizes minority samples by interpolation; although confined
   to the training split, synthetic flows may not follow real attack
   dynamics.
4. Robustness is evaluated under statistical perturbations, not adaptive
   adversarial attacks.
5. The temporal axis is a feature ordering, not physical time; temporal
   attention should be interpreted as attention over feature positions.

## 8. Future work

Multi-class attack-type classification; online/continual learning under
traffic drift; adversarial training; deployment as an inline SDN-controller
application with latency budgets; knowledge distillation of the full model
into an edge-deployable student; cross-dataset and cross-topology transfer.

## 9. Figure captions

* **Fig. 1.** Overall architecture of ADF-MSDA-CGNet. (figures/architecture)
* **Fig. 2.** ADFG gate weights across sampled flows; rows grouped by class.
  The per-flow variation shows the gating is dynamic rather than a static
  feature ranking. (adfg_gate_heatmap)
* **Fig. 3.** Class-conditional mean ADFG gate weight per feature.
  (adfg_feature_importance)
* **Fig. 4.** DAFM temporal-attention (left) and channel-attention (right)
  class-mean profiles. (dafm_*_profile)
* **Fig. 5.** Training and validation loss/accuracy of the proposed model.
  (ADF_MSDA_CGNet_training_history)
* **Fig. 6.** Normalized confusion matrix on the held-out test set.
  (ADF_MSDA_CGNet_confusion_matrix_normalized)
* **Fig. 7.** ROC and precision–recall curves. (roc_curve / pr_curve)
* **Fig. 8.** Ablation comparison across the eleven configurations.
  (ablation_comparison)
* **Fig. 9.** SHAP summary plot of global feature attributions.
  (ADF_MSDA_CGNet_shap_summary)
* **Fig. 10.** Agreement between learned ADFG gate weights and post-hoc
  SHAP attributions; Pearson r shown in-figure. (gate_vs_shap)
* **Fig. 11.** Accuracy degradation under the five perturbation families.
  (robustness_degradation)

## 10. Table captions

* **Table I.** Dataset statistics after cleaning (logs/preprocessing_stats.json).
* **Table II.** Hyperparameter search space and selected values
  (results/optuna_best.json).
* **Table III.** Ablation results: eleven module configurations
  (results/ablation_results.csv).
* **Table IV.** Comparison with twelve baselines under identical
  preprocessing and splits (results/baseline_comparison.csv).
* **Table V.** Stratified 5-fold cross-validation, mean ± std
  (results/kfold_cv.json).
* **Table VI.** Computational profile: parameters, FLOPs, model size,
  latency, throughput, memory (results/computational_report.json).
* **Table VII.** Robustness under input perturbations
  (results/robustness.csv).
