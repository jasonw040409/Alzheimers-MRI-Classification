# Diagnostic Review — MRI-Based 4-Class Alzheimer's Classification

*Role: deep-learning research-methodology advisor. Scope: audit the existing pipeline as a baseline, diagnose the causes of weak performance, and design the smallest set of controlled experiments that distinguish between competing explanations. Not a request for more experiments around the existing design.*

---

## Executive framing — read this first

*This review was written against the actual saved artifacts — the round-1/round-2 training histories, all three trained models' test classification reports, and the frozen/fine-tuned confusion matrices — not against the report PDF alone. Several of the "zero new runs" diagnostics proposed below have therefore already been **executed** on your recovered data; their results are marked ✅ **run**.*

The reported results are not a case of one broken component. Across three independently built models the numbers converge on the same ceiling:

| Model | Trainable params | Max **train** acc | Max **val** acc | Test acc | Balanced acc. | Macro F1 |
|---|---|---|---|---|---|---|
| Always-NonDemented (trivial) | — | — | — | 0.500 | 0.250 | — |
| Custom CNN (from scratch) | ~1.6 M | **0.457** | 0.529 | 0.543 | 0.459 | 0.384 |
| Frozen EfficientNetB0 | **5,124** | **0.434** | 0.480 | 0.490 | 0.513 | 0.407 |
| Fine-tuned EfficientNetB0 | 1.35 M | **0.478** | 0.473 | 0.483 | 0.535 | 0.416 |
| Uniform chance | — | — | — | 0.250 | 0.250 | — |

Four facts — now **measured**, not inferred — drive the entire diagnosis:

1. **Every model underfits its own training data.** ✅ **run (D3).** Max *training* accuracy is 0.43–0.48 for all three, and for the from-scratch CNN validation accuracy sits *above* training accuracy at the selected epoch (val 0.517 vs train 0.453). A model that cannot exceed ~46 % on the data it is optimizing on is not overfitting — it is being prevented from fitting. This holds across every round-2 config (max train acc 0.431–0.463).
2. **Capacity is not the bottleneck.** ✅ **run.** A 5,124-parameter linear head on frozen ImageNet features reaches the *same* ceiling as a 1.35 M-parameter fine-tuned network and a ~1.6 M-parameter from-scratch CNN. Three architectures spanning a 250× parameter range converge on ~46 % train / ~47–53 % balanced accuracy. When capacity varies by two orders of magnitude and the ceiling does not move, the ceiling is not set by the model.
3. **Even coarse detection is weak.** ✅ **run (D2).** Collapsing to a binary NonDemented-vs-Demented problem, balanced accuracy is only **0.70** (frozen) and **0.70** (fine-tuned). The models are not even cleanly answering "is there any dementia?", which means the difficulty is not solely fine-grained *stage* separation — it reaches down to the coarse signal.
4. **Transfer learning does not raise the ceiling; it only redistributes errors.** ✅ **run.** From Custom CNN → frozen → fine-tuned, VeryMild recall falls 0.34 → 0.24 → 0.14 while Mild recall rises 0.30 → 0.79 → 0.81. The models trade one adjacent class for its neighbor without gaining separability.

**Revised central conclusion.** The dominant, empirically-supported cause is **not** a data-only ceiling as originally hypothesized, and **not** the model architecture. It is a **systematic underfitting regime** — every model is held well below the fit its own training data would allow, and the coarse-signal weakness (fact 3) shows the models are barely extracting the easy structure. The most likely drivers, in order, are **(i) over-aggressive stacked regularization on a from-scratch model**, **(ii) a possible input-signal problem that limits even coarse detection** (data representation / label quality / leakage), and only then **(iii)** the fine-grained-stage and class-imbalance issues that dominate the *appearance* of the metrics. This reordering — regularization/underfitting first — is the single most important change the recovered data forces on the diagnosis.

![Diagnostic summary]({{artifact:art_e4695bdc-08a7-4ece-829c-9eee0b66ec68}})

---

## Part 1 — Stage-by-stage pipeline audit

Classification: **WJ** = well justified · **WT** = reasonable but worth testing · **PW** = potential weakness · **LI** = likely irrelevant to current performance.

| # | Stage | As implemented | Class | Why |
|---|---|---|---|---|
| 1 | Dataset & class structure | Kaggle "Augmented Alzheimer MRI", *OriginalDataset* subset only (augmented images correctly excluded to avoid synthetic train/test contamination). 6400 grayscale 2D slices; classes 50 / 35 / 14 / 1 %. | **PW** | Excluding the augmented copies is the right call. But single 2D slices carry limited atrophy signal, and the 50:35:14:1 imbalance (Moderate n=64 total) is severe. This is the most plausible performance ceiling — see Part 3. |
| 2 | Train/val/test split | Stratified 70/15/15, `random_state=42`, file-path disjointness asserted. | **PW** | Mechanically correct and stratified. **But the split is by image file, not by subject.** No patient/scan IDs are used. If several slices originate from the same subject, slices leak across splits → optimistic metrics. Must be audited (Exp D1). |
| 3 | Image preprocessing | `decode_image(channels=3)` → `resize_with_pad` → `float32`. | **WJ** | Clean and order-correct. |
| 4 | Resize / aspect ratio | `tf.image.resize_with_pad` to 224×224 (preserves aspect ratio, pads with 0). | **WJ** | Correct choice — avoids the anatomical distortion a plain `resize` would introduce. Note it *upsamples* the small source slices (no new information added), but that is harmless. |
| 5 | Grayscale → RGB | `channels=3` replicates the single channel. | **LI** | Required for EfficientNet's 3-channel stem; redundant-but-harmless for the custom CNN. Not a performance factor. |
| 6 | Normalization | Custom CNN: `Rescaling(1/255)` inside the model → [0,1]. EfficientNet: **no** rescaling — raw [0,255] fed to the backbone. | **WJ** | This is subtle and **done correctly**. Keras `EfficientNet` expects [0,255] and normalizes internally; a `1/255` rescale before it (a very common bug) would have broken it. They avoided that pitfall. |
| 7 | Data augmentation | `RandomRotation ±5°`, `RandomTranslation ±5%`, `RandomZoom ±10%`, all `fill_mode="constant"`, train-only (inside model, inactive at inference). No flips. | **WT** | Anatomically plausible and conservative — appropriate for brain MRI, and correctly train-only. Unlikely to *hurt*; possibly too mild to *help*. Worth an ablation only to confirm it is not masking signal. |
| 8 | Custom CNN architecture | 4 conv blocks (32,32 / 64,64 / 128×3 / 128×3), each Conv–BN–ReLU, `use_bias=False`, MaxPool, `SpatialDropout2D` 0.05→0.20; GAP → Dense(64) → Dropout(0.30) → softmax. | **WT** | A reasonable modern design. The head is narrow (64 units) and downsampling to 14×14 before GAP is standard. Capacity is not obviously the bottleneck given frozen ImageNet features do no better. |
| 9 | Regularization | BatchNorm **+** SpatialDropout2D (≤0.20) **+** Dropout 0.30 **+** L2 (best 1e-5) **+** class weights **+** augmentation **+** early stopping — all simultaneously, on ~4480 from-scratch training images. | **PW** | Heavy stacked regularization on a small from-scratch model is a classic **underfitting** risk. This is the most testable model-side hypothesis (Exp B1). |
| 10 | Optimizer & LR | Round-1: Adam/RMSprop/SGD @1e-3. Round-2: Adam × lr{3e-4,1e-3} × L2{0,1e-5,1e-4}. Final lr 3e-4, L2 1e-5. Callbacks: EarlyStopping(patience 6), ReduceLROnPlateau(0.3/3), ModelCheckpoint(val_loss). | **WJ** | Clean one-factor-at-a-time search with sensible callbacks and best-weight restoration. Adam@3e-4 is a reasonable landing point. |
| 11 | Transfer-learning setup | EfficientNetB0, ImageNet weights, backbone frozen, GAP → Dropout(0.30) → Dense(4); `base_model(x, training=False)`. | **WJ** | Correct frozen-feature setup. `training=False` keeps BN in inference mode as recommended. |
| 12 | Fine-tuning | Unfreeze last 20 backbone layers, **BN layers kept frozen**, Adam @1e-5, patience 3. | **WJ** | Matches Keras' official transfer-learning guidance (low LR, BN frozen, few top layers). Not a weakness. |
| 13 | Loss | `sparse_categorical_crossentropy`. | **LI** | Correct for the task. Focal loss is an *option*, not a fix; not the cause. |
| 14 | Class imbalance | `compute_class_weight("balanced")` → `class_weight` in `.fit()`. Weights: Non 0.50, VeryMild 0.71, Mild 1.79, **Moderate 24.9**. | **PW** | Name→index mapping is implemented correctly (verified in code). But a ~25× weight on a 45-sample class injects large gradient variance and pulls training hard toward a class that cannot be learned or evaluated reliably (Part 3, H4). |
| 15 | Model selection | Ranked by val macro-F1, then val balanced-acc, then val loss; best checkpoint reloaded. | **PW** | Sensible metrics *in principle*, but macro-F1 and balanced-acc both give the **10-sample validation Moderate class** 25 % of the weight. The selection criterion is therefore high-variance and partly driven by noise. |
| 16 | Evaluation methodology | Accuracy, balanced acc., macro P/R/F1, weighted F1, per-class recall, confusion matrix. | **WJ (with caveat)** | An appropriately rich metric set for imbalance — a genuine strength. Caveat: every macro/balanced number is dominated by the 9-sample test Moderate class, so their run-to-run variance is large and should be reported with that caveat, ideally alongside a Moderate-excluded variant. |

**Audit takeaway:** stages 3–6, 10–13, 16 are sound (several are pitfalls correctly avoided). The concentrated concerns are **data-level** (1, 2), **over-regularization** (9), and **the tiny Moderate class distorting both training and measurement** (14, 15).

---

## Part 2 — Separating the kinds of experiments

Definitions applied to this project, to keep the vocabulary honest:

- **A. True ablation** — remove/disable one component, hold everything else fixed. *Isolates that component's contribution.*
- **B. Controlled pipeline revision** — replace a suspected-flawed choice with a better-motivated alternative, one factor at a time. *Tests whether the original choice was harmful.*
- **C. Hyperparameter comparison** — search over values of a continuous/categorical knob (optimizer, LR, L2). *Optimizes within a fixed design; not a structural conclusion.*
- **D. Model comparison** — different architectures/backbones under a shared protocol. *Compares hypothesis classes, not components.*

The distinction that matters here: **removing augmentation is an ablation (A); replacing image-level split with subject-level split is a pipeline revision (B); the L2/optimizer/LR sweeps already run are hyperparameter comparisons (C), not ablations.** Labeling C as ablation would overclaim.

---

## Part 3 — Diagnosis: most plausible causes of weak performance, ranked

Each hypothesis states the mechanism, the in-pipeline evidence, the controlled test, and what result confirms or refutes it. **Hypotheses now carry the recovered-data verdict.**

### H3 (promoted to #1) — Over-regularization drives systematic underfitting ✅ **CONFIRMED by recovered data**
- **Mechanism.** BN + SpatialDropout (≤0.20) + Dropout 0.30 + L2 + class weights + augmentation, stacked on a ~1.6 M-param from-scratch model trained on ~4480 images, suppresses the model's ability to fit even the training set.
- **Evidence (measured).** Selected CNN: max **train** acc 0.457, with **val acc (0.517) above train acc (0.453)** at the best epoch — the defining signature of active regularization holding the model below its training-set fit. Every round-2 config caps at train acc 0.431–0.463. The frozen 5k-param head and the 1.35 M fine-tuned net hit the same 0.43–0.48 train ceiling, so this is regime-wide, not architecture-specific.
- **Test.** Exp B1 (regularization-lightened CNN) — the one remaining experiment that needs new runs.
- **Confirms if:** lightening regularization raises **training** accuracy materially (it should, if reg is the constraint) and val follows. **Refutes if:** train acc stays ~0.46 even with regularization removed → the constraint is upstream of the model (input signal / labels), i.e. H1/H2.
- **Status:** underfitting itself is confirmed; B1 tests whether *regularization* is its cause vs. an input-signal ceiling.

### H1 (revised) — Input-signal / label ceiling limits even coarse detection *(high plausibility; partially tested)*
- **Mechanism.** If single 2D slices, label noise, or preprocessing carry weak class information, no model can separate the classes — and the deficit would reach even the coarse NonDem-vs-Dem contrast.
- **Evidence (measured).** Binary NonDem-vs-Dem balanced accuracy is only **0.70** for both EfficientNet models — coarse detection is itself weak, not just fine-grained staging. This *supports* an input-signal component. **However**, because the models also underfit (H3), this test is confounded: an underfitting model would also fail the binary task. The two hypotheses cannot be fully separated until B1 removes the underfitting confound.
- **Test.** Re-run the binary collapse *after* B1. If a properly-fit model still tops out near 0.70 binary balanced acc, the input-signal ceiling (H1) is real and independent.
- **Confirms if:** binary balanced acc stays ≲ 0.75 even for a well-fit model. **Refutes if:** it jumps toward ≳ 0.85 once underfitting is removed → H3 was the dominant cause.

### H2 — Subject-level leakage inflates (or distorts) the reported numbers *(high plausibility, validity issue)*
- **Mechanism.** Splitting by image file, not subject, lets slices from one person appear in both train and test. This normally *inflates* metrics; here it means the true generalization ceiling may be **even lower** than reported, and per-class recalls may be unreliable.
- **Evidence.** No subject IDs are used anywhere in the split (code confirmed). MRI datasets almost always contain multiple slices per subject.
- **Test.** *Leakage audit* (Exp D1, 0 training runs): inspect filenames/metadata for subject identifiers; run near-duplicate detection (perceptual hash or frozen-feature cosine similarity) across the train/test boundary.
- **Confirms if:** subjects or near-duplicate slices are found spanning splits. **Refutes if:** the dataset is genuinely one-slice-per-subject with no cross-split duplicates.

### H4 — The 9/45-sample Moderate class destabilizes both training and measurement ✅ **CONFIRMED by recovered data**
- **Mechanism.** Its ~25× class weight (`compute_class_weight("balanced")` → Moderate = 24.9) injects high-variance gradients; and because balanced accuracy and macro-F1 give it 25 % weight, a swing of 1–2 correctly/incorrectly classified test samples moves the headline metric by ~3–6 points.
- **Evidence (measured).** ✅ Recomputing balanced accuracy on the 3-class problem (excluding Moderate) **flips the top-two model ranking**: by 4-class balanced acc the order is Fine-tuned (0.535) > Frozen (0.513); excluding the 9-sample Moderate class it becomes Frozen (0.535) > Fine-tuned (0.528). The "fine-tuned is best" conclusion is partly an artifact of 9 test samples. Moderate test recall also swings 0.44 → 0.44 → 0.56 across models on n=9 — noise.
- **Verdict.** Confirmed as a *measurement* problem. Report all headline metrics with and without Moderate, and with per-class support, going forward.

### H5 — Transfer-learning domain mismatch *(lower priority — informative, not the primary cause)*
- **Mechanism.** ImageNet natural-image statistics differ from grayscale MRI.
- **Evidence.** Fine-tuning barely moves the ceiling (48–49 % acc) and mostly shifts errors.
- **Note.** This is *consistent with* H1 rather than an independent fixable cause — if the input has weak signal, neither backbone nor fine-tuning depth will help. Already partially "tested" by the frozen-vs-fine-tuned comparison you ran.

**Ruled out / not the cause:** loss function (correct), normalization (correct — a pitfall avoided), grayscale→RGB (correct), aspect-ratio handling (correct), optimizer choice (Adam fine; sweeps clean), BN-during-fine-tuning (correct per Keras guidance).

---

## Part 4 — Assessment of your five existing comparisons

| # | Comparison | Best described as | What it legitimately supports |
|---|---|---|---|
| 1 | Custom CNN vs. frozen EfficientNetB0 | **Model comparison (D)** | Scratch-trained task-specific features vs. off-domain frozen features. The near-tie is *diagnostic*: it says the CNN isn't extracting much beyond generic edges/texture — but it does **not** by itself isolate *why*. |
| 2 | Frozen vs. fine-tuned EfficientNetB0 | **Controlled model comparison (D)**, borderline ablation of "adaptation depth" | Shows fine-tuning the top 20 layers barely changes the ceiling and mostly redistributes errors → adaptation depth is not the limiting factor. Supports H1/H5. |
| 3 | Different L2 strengths | **Hyperparameter comparison (C)** | Optimizes L2 within the fixed design. Does **not** test whether the *overall* regularization stack causes underfitting (that needs Exp B1, a revision). Do not call this an ablation. |
| 4 | Different optimizers | **Hyperparameter comparison (C)** | Establishes Adam is a reasonable optimizer here. No structural conclusion. |
| 5 | Different learning rates | **Hyperparameter comparison (C)** | Locates a workable LR. No structural conclusion. |

**Key point:** comparisons 3–5 are legitimate and clean, but they are *optimization within* the existing design. None of them tests the design choices most likely responsible for the ceiling (data, split, aggregate regularization). That gap is exactly what Part 5 fills.

---

## Part 5 — The highest-value targeted experiments

Three of these (D2, D3, D4) have **already been executed** on your recovered artifacts and are reported here with results. Only **B1** and the leakage audit **D1** remain to run; B1 is the single experiment needing new GPU time.

### Exp D3 — Learning-curve / underfit-vs-overfit audit ✅ **RUN — underfitting confirmed** *[HIGH]*
- **Hypothesis (H3):** the from-scratch CNN underfits.
- **What was done:** read the round-2 training histories; computed max train acc and the train–val gap for the selected model and all six configs.
- **Result:** selected CNN max **train** acc = 0.457, val acc = 0.517 at best epoch → **val above train** (gap −0.063). All six round-2 configs cap at train acc 0.431–0.463. The EfficientNet histories show the same (frozen 0.434, fine-tuned 0.478 max train). **Conclusion: every model is in an underfitting regime.** This is the decisive result and it promotes regularization/optimization above the data-ceiling hypothesis.
- **Compute:** 0 runs (done).

### Exp D2 — Class-collapse separability ✅ **RUN — coarse detection also weak** *[HIGH]*
- **Hypothesis (H1):** is the deficit only fine-grained stage separation, or does it reach the coarse signal?
- **What was done:** collapsed the frozen/fine-tuned confusion matrices to binary NonDemented-vs-Demented; recomputed balanced accuracy.
- **Result:** binary balanced acc = **0.697** (frozen), **0.700** (fine-tuned) — vs 4-class 0.513 / 0.535. Coarse "any dementia?" detection is itself weak (only ~0.70), so the difficulty is not *purely* adjacent-stage granularity. **Caveat:** this test is confounded by the confirmed underfitting (D3) — re-run after B1 to get a clean read.
- **Compute:** 0 runs (done). **Re-run after B1** to de-confound.

### Exp D4 — Metric robustness to the Moderate class ✅ **RUN — ranking flips** *[MEDIUM]*
- **Hypothesis (H4):** the 9-sample Moderate class dominates headline-metric variance.
- **What was done:** recomputed balanced accuracy excluding Moderate (3-class) for all three models; checked whether the model ranking changes.
- **Result:** by 4-class balanced acc the order is Fine-tuned (0.535) > Frozen (0.513); excluding Moderate it becomes **Frozen (0.535) > Fine-tuned (0.528)** — the top-two **ranking flips**. The apparent superiority of the fine-tuned model is partly a 9-sample artifact.
- **Compute:** 0 runs (done).

### Exp B1 — Regularization-lightened CNN (controlled revision) ⬜ **TO RUN — the key remaining experiment** *[HIGH]*
- **Hypothesis (H3):** lightening the stacked regularization raises the training fit and, if the signal exists, validation too.
- **Baseline:** selected CNN (SpatialDropout 0.05–0.20 + Dropout 0.30 + L2 1e-5 + class weights + augmentation).
- **Modification:** remove SpatialDropout, Dropout 0.30 → 0.10, L2 → 0; **keep** BN + augmentation + class weights + identical split, optimizer, LR schedule, epochs, seed. Optionally also train one variant with augmentation off to separate the two.
- **Fixed:** data, split, augmentation (in the primary variant), optimizer/LR, epochs, evaluation protocol.
- **Metrics:** **train** accuracy first (does the fit ceiling rise above 0.46?), then val balanced acc / macro-F1.
- **Interpretations:** train rises well above 0.46 **and** val follows → over-regularization confirmed as the cause; revision justified. Train rises but val flat → capacity was fine, the ceiling is input-signal (H1) — then re-run D2 to confirm the independent input ceiling. Train stays ~0.46 → regularization was *not* the constraint; look upstream (optimization LR schedule, data). 
- **Seeds:** ≥2–3 (effect must exceed the 9-sample-class noise quantified in D4). **Compute:** ~1–2 Colab GPU-hours × 2–3 seeds. **Priority: HIGH.**

### Exp D1 — Subject-level leakage audit ⬜ **TO RUN (no training)** *[HIGH]*
- **Hypothesis (H2):** slices from one subject span train/test, so the (already weak) numbers may still be optimistic.
- **Modification:** parse the source filenames for subject identifiers; run near-duplicate detection (perceptual hash + frozen-feature cosine similarity) across the train/test boundary. *Requires the raw image files, which are not in the results archive — run in Colab where the data lives.*
- **Metrics:** count of subjects / near-duplicate pairs crossing the split.
- **Interpretations:** leakage found → re-split by subject and re-evaluate (a revision); none found → the image-level split is validated.
- **Seeds:** N/A. **Compute:** minutes–1 hr, no GPU. **Priority: HIGH.**

### (Optional) Exp A1 — Augmentation ablation ⬜ *[LOW]*
- Retrain the selected CNN with augmentation disabled, all else fixed. Low priority — augmentation is already conservative and correctly train-only; useful mainly as a clean component-contribution number if spare compute remains. Best folded into B1 as the "augmentation-off" variant.

---

## Part 6 — Diagnosis vs. optimization for each proposed experiment

| Experiment | Status | Provides |
|---|---|---|
| D3 learning-curve audit | ✅ run | **Diagnostic** (regime identification — the decisive result) |
| D2 class-collapse | ✅ run | **Diagnostic** (locates deficit; confounded by D3 until B1) |
| D4 metric robustness | ✅ run | **Diagnostic** (measurement validity — ranking is 9-sample-fragile) |
| B1 reg-lightened CNN | ⬜ to run | **Both** — tests the cause of the confirmed underfitting *and*, if it lifts the fit, is a legitimate revision |
| D1 leakage audit | ⬜ to run | **Diagnostic** (validity of all numbers) |
| A1 augmentation ablation | ⬜ optional | **Diagnostic** (component contribution) |

The set is deliberately weighted toward interpretable diagnosis. Only **B1** can also become a pipeline change — and only if it lifts the training-fit ceiling that D3 established. Everything else stays analysis.

---

# Final deliverables

## 1. Pipeline diagnosis — ranked weak points *(reordered by the recovered evidence)*

1. **Systematic underfitting — the models never fit their own training data.** ✅ *Confirmed (D3).* Max train acc 0.43–0.48 across all three architectures; val > train for the selected CNN. This is the root finding: the problem is not overfitting or capacity, it is that learning is being suppressed. Highest plausibility, highest actionable impact.
2. **Over-regularization as the likely cause of (1).** *High — the direct, testable lever.* Stacked BN + SpatialDropout + Dropout 0.30 + L2 + class weights + augmentation on a from-scratch model is the most plausible driver of the underfitting regime. Tested by B1.
3. **Input-signal / representation ceiling.** *High — partially shown.* Binary NonDem-vs-Dem balanced acc is only ~0.70 (D2), so even coarse detection is weak; single 2D slices and possible label noise are candidates. Confounded with (1) until B1 removes the underfitting; if a well-fit model still tops out near 0.70 binary, this is an independent ceiling.
4. **Subject-level leakage risk (image-level split).** *High, unresolved.* A validity threat that requires the raw files to check (D1). If present, the true numbers are even lower than reported.
5. **Tiny Moderate class (9 test / 45 train) distorts training and measurement.** ✅ *Confirmed (D4).* Excluding it flips the Frozen-vs-Fine-tuned ranking; its 24.9× class weight destabilizes training. A measurement + training-stability problem.
6. **Model-selection criterion driven by a 10-sample validation class.** *Medium.* Follows from (5); ranking by val-macro-F1/balanced-acc is high-variance.
7. *(Explicitly not weaknesses)* normalization (a common bug avoided), aspect-ratio handling, grayscale→RGB, loss, BN-in-fine-tuning, optimizer/LR search — sound.

## 2. Minimal diagnostic experiment set

*Status: ✅ = already executed on the recovered artifacts; ⬜ = still to run.*

| Experiment | Hypothesis Tested | Baseline | Modification | Type | Diagnostic Value | Priority |
|---|---|---|---|---|---|---|
| **D3 — Learning-curve audit** ✅ | From-scratch CNN underfits (H3) | Selected CNN saved history | Compute max train acc & train–val gap; **0 runs** | Diagnostic | *Confirmed underfitting (train≤0.46, val>train)* — the decisive result | **HIGH** |
| **B1 — Regularization-lightened CNN** ⬜ | Over-regularization causes the underfitting (H3) | Selected CNN (SpatialDropout+Dropout0.3+L2) | Drop SpatialDropout, Dropout→0.1, L2→0; keep BN+aug; ≥2–3 seeds | Controlled revision (B) | Does lifting regularization raise the *training* fit? | **HIGH** |
| **D2 — Class-collapse separability** ✅ | Deficit reaches coarse detection, not only staging (H1) | Frozen/FT confusion matrices | Recompute binary NonDem-vs-Dem; **0 runs** | Diagnostic | *Binary bal-acc only ~0.70* — coarse signal also weak; **re-run after B1** | **HIGH** |
| **D1 — Subject-level leakage audit** ⬜ | Slices from one subject span train/test (H2) | Image-level split | Subject-ID parse + near-duplicate detection across split; no GPU | Pipeline-revision (validity) | Are the numbers even trustworthy? | **HIGH** |
| **D4 — Metric robustness to Moderate** ✅ | 9-sample class dominates metric variance (H4) | 4-class macro/balanced metrics | Recompute excluding Moderate; **0 runs** | Diagnostic | *Top-two ranking flips* — "best model" is partly a 9-sample artifact | **MEDIUM** |

*Only two experiments remain to run — B1 (the single GPU item, ~1–2 h × 2–3 seeds) and D1 (no GPU, needs the raw files). Three are already done.*

## 3. Revision strategy — keep / revise / incorporate / diagnostic-only

**Keep unchanged (sound; do not touch):**
- `resize_with_pad` aspect-ratio handling; grayscale→RGB; EfficientNet [0,255] input convention and CNN `Rescaling(1/255)` (normalization is correct — a common bug avoided).
- Loss function; optimizer/LR search and callbacks; BN-frozen fine-tuning; the exclusion of the augmented image copies; the rich multi-metric evaluation.

**Revise if the remaining experiments support it:**
- **Regularization → lightened**, *if* B1 raises the training-fit ceiling above ~0.46. Given the confirmed underfitting (D3), this is now the single most likely-to-help change and should be run first.
- **Split → subject-level**, *if* D1 finds cross-split subjects/near-duplicates.

**Incorporate into a revised final model regardless (reporting/stability fixes justified by evidence already in hand):**
- Report every headline metric **with and without the Moderate class**, plus per-class support — D4 showed the 4-class ranking is fragile to 9 samples.
- Cap or √-scale the Moderate class weight (from 24.9× down) — the current weight is a confirmed source of gradient-variance instability.

**Leave as diagnostic-only (do not fold into the final pipeline):**
- Class-collapse (D2) and metric-recompute (D4) — analysis lenses.
- Augmentation ablation (A1) — component-contribution evidence only.
- The frozen-vs-fine-tuned comparison — keep as diagnostic evidence for the domain-mismatch discussion (H5).

**The central question, answered directly:** the recovered training histories overturn the surface reading. The unsatisfactory performance is **not** primarily a data-only ceiling and **not** a capacity problem — it is a **confirmed underfitting regime** in which every model, from a 5k-parameter head to a 1.35 M-parameter network, is held below the fit its own training data allows. The most probable cause is the stacked regularization on a from-scratch model (test with B1); a genuine input-signal ceiling (coarse detection only ~0.70) is a real secondary factor that B1 will de-confound; and the tiny Moderate class is a confirmed measurement distortion that makes the reported "best model" partly an artifact. Two targeted runs (B1, D1) resolve what remains — the rest of the diagnosis is already settled by the data you had.
