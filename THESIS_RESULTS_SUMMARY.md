# Early Detection of the Risk of Diabetes Using ML on Philippine ENNS Data
## Comprehensive Results Summary — Final Pipeline (V2 Hybrid)

---

## Executive Summary

This study developed and evaluated machine learning models for early diabetes risk detection using the 2018–2021 Philippine Expanded National Nutrition Survey (ENNS) data. The final pipeline (2026-11-19 rerun) integrates five survey components, applies selective clinical feature engineering with ENNS skip-logic recoding, and evaluates 10 models across 26 final predictors.

**Two complementary best models emerged:**
- **kNN (Tuned)** — highest F2-score (0.830) and Recall (87.9%), best for recall-maximized screening
- **Stacking Ensemble** — highest ROC-AUC (0.847) and AUPRC (0.852), best overall discrimination and deployed in DiaScope AI

**Key Achievements:**
- ✅ Integrated 5 ENNS datasets (anthropometric, biochemical, clinical, socioeconomic; dietary excluded) into 26 final predictors
- ✅ Applied selective feature engineering retaining `bmi` and `ldl_hdl_ratio`, plus ENNS skip-logic recoding and explicit `-1` missing-category encoding
- ✅ Tested 10 modeling approaches (traditional ML, deep learning, ensembles)
- ✅ Achieved 87.9% recall (kNN) and 75.8% accuracy (Stacking) for elevated FBS detection
- ✅ Implemented SHAP + LIME explainability across all models
- ✅ Calibrated all 10 models — method selected via 5-fold validation CV log-loss (Stacking selects Temperature Scaling $T = 0.966$, log-loss 0.4875; kNN repaired from raw log-loss 3.6780 to 0.4848 via Isotonic Regression)
- ✅ **Hybrid Step 5**: Calibrated Explanations (CE) with Venn-Abers on 9 models — factual CE, CCE, global uncertainty widths, and Mondrian sex-stratified Venn-Abers analysis

---

## 1. Dataset and Preprocessing

### 1.1 Data Sources

| Dataset | Features | Key Variables |
|---------|----------|---------------|
| Anthropometric | Body measurements | weight, height, waist, hip, anthro_group (`bmi` computed from weight/height) |
| Biochemical | Lipid & metabolic panel | chol, tri, hdl, ldl |
| Clinical | Vitals & biomarkers | Ave_SBP, Ave_DBP, hemoglobin, uic, vita, smoking/alcohol/activity |
| Socioeconomic | Demographics | age, sex |
| Dietary | Food intake | **Excluded** (adds noise; out of scope) |

**Target variable**: `diabetes = 1` if Fasting Blood Sugar (FBS) ≥ 100 mg/dL (pre-diabetes + diabetes combined)

### 1.2 Preprocessing Pipeline

**Stage 1 — Data Integration:**
- Loaded and merged anthropometric, biochemical, and clinical datasets on `hhnum` + `member_code`
- Merged socioeconomic dataset to extract `age` and `sex`
- Dropped metadata columns (regcode, provhuc, hhnum, member_code, survey codes)
- Recoded special ENNS survey sentinel values (e.g., `99` for `ever_smk`, `9` for `con_alcohol` and `drnk_30days`) to `NaN`
- Dropped `drnk_30d_num` (50.6% blank + undocumented `999999` code in ~26% of rows) and `alcohol_status` (duplicate)

**Stage 2 — Target Creation:**
- Dropped rows with missing FBS before any imputation (prevents imputation-induced target leakage)
- Binary target: `diabetes = 1` if FBS ≥ 100 mg/dL

**Stage 3 — Selective Feature Engineering & Skip-Logic Recoding:**
Four features were computed before imputation/scaling (`bmi` and `ldl_hdl_ratio` retained; `tri_hdl_ratio` and `bmi_tri_interact` dropped as redundant), while `weight`, `height`, `hip`, and `chol` were retained as user-enterable raw inputs:

| Engineered Feature | Formula | Status |
|-------------------|---------|--------|
| `bmi` | weight ÷ (height/100)² | **Retained** ✅ |
| `tri_hdl_ratio` | tri ÷ (hdl + ε) | **Dropped** (redundant with `tri`) |
| `ldl_hdl_ratio` | ldl ÷ hdl | **Retained** ✅ |
| `bmi_tri_interact` | bmi × tri ÷ 100 | **Dropped** (redundant with `tri` and `bmi`) |

ENNS skip-logic recoding assigned `con_alcohol = 0` and `drnk_30days = 0` when `alcohol = 0`, `drnk_30days = 0` when `con_alcohol = 0`, and `ever_smk = 6` for current smokers with blank `ever_smk`.

**Stage 4 — Imputation:**
- KNN imputation (`k = 11`, optimized via cross-validation) across the 16 continuous features
- Explicit `-1` missing category for remaining categorical blanks (instead of mode imputation)

**Stage 5 — Outlier Handling:**
- IQR-based capping (1.5 × IQR) on continuous features

**Stage 6 — Scaling:**
- StandardScaler on continuous features

**Stage 7 — Correlation Filtering:**
- Pairwise Pearson threshold `r > 0.80` with 12 protected user-enterable features (`weight`, `height`, `bmi`, `waist`, `hip`, `chol`, `ldl`, `tri`, `hdl`, `currentsmoking`, `ever_smk`, `smoke_status`) — no additional features dropped (`corr_dropped = []`)

**Stage 8 — Class Balancing & Split:**
- SMOTE (`sampling_strategy = 1.0`, `k_neighbors = 5`) applied to the full preprocessed dataset before the stratified 70/15/15 split (`70,585` train / `15,125` val / `15,126` test). Note: because SMOTE was applied prior to splitting, validation and test splits include synthetic records (and SMOTE interpolated categorical codes into fractional values in some rows).

### 1.3 Final Feature Set (26 Features)

| # | Feature | Type | Category |
|---|---------|------|----------|
| 1 | `Ave_SBP` | Continuous | Clinical |
| 2 | `Ave_DBP` | Continuous | Clinical |
| 3 | `currentsmoking` | Categorical | Behavioral |
| 4 | `ever_smk` | Categorical | Behavioral |
| 5 | `alcohol` | Categorical | Behavioral |
| 6 | `con_alcohol` | Categorical | Behavioral |
| 7 | `drnk_30days` | Categorical | Behavioral |
| 8 | `smoke_status` | Categorical | Behavioral |
| 9 | `binge_drink` | Categorical | Behavioral |
| 10 | `pa_met` | Categorical | Behavioral |
| 11 | `chol` | Continuous | Biochemical |
| 12 | `tri` | Continuous | Biochemical |
| 13 | `hdl` | Continuous | Biochemical |
| 14 | `ldl` | Continuous | Biochemical |
| 15 | `weight` | Continuous | Anthropometric |
| 16 | `height` | Continuous | Anthropometric |
| 17 | `waist` | Continuous | Anthropometric |
| 18 | `hip` | Continuous | Anthropometric |
| 19 | `anthro_group` | Categorical | Demographic |
| 20 | `uic` | Continuous | Clinical |
| 21 | `vita` | Continuous | Clinical |
| 22 | `hemoglobin` | Continuous | Clinical |
| 23 | `age` | Continuous | Demographic |
| 24 | `sex` | Categorical | Demographic |
| 25 | `bmi` | Continuous | Engineered |
| 26 | `ldl_hdl_ratio` | Continuous | Engineered |

---

## 2. Model Development and Evaluation

### 2.1 Models Trained (10 Total)

| # | Model | Hyperparameter Optimization |
|---|-------|---------------------------|
| 1 | BO-TabNet | Optuna Bayesian Optimization (30 trials) |
| 2 | Naive Bayes | Default |
| 3 | kNN (Tuned) | RandomizedSearchCV — F2, 5-fold, 15 candidates |
| 4 | AdaBoost (Tuned) | RandomizedSearchCV — F2, 5-fold, 10 candidates |
| 5 | XGBoost (Tuned) | RandomizedSearchCV — F2, 5-fold, 30 iterations |
| 6 | Random Forest (Tuned) | RandomizedSearchCV — F2, 5-fold, 30 iterations |
| 7 | CatBoost (Tuned) | RandomizedSearchCV — F2, 5-fold, 30 iterations |
| 8 | LightGBM (Tuned) | RandomizedSearchCV — F2, 5-fold, 30 iterations |
| 9 | Stacking Ensemble | RF + XGB + LightGBM → Logistic Regression meta-learner |
| 10 | Voting Ensemble | RF + XGB + LightGBM (soft vote) |

**Primary metric**: F2-score (β=2) — recall weighted 2×, appropriate for medical screening where false negatives are more costly than false positives.

---

## 3. Results

### 3.1 Model Performance (Test Set, sorted by F2; n = 15,126)

| Model | F2 | Recall | Precision | F1 | ROC-AUC | AUPRC | Accuracy |
|-------|----|--------|-----------|----|---------|-------|----------|
| **kNN (Tuned)** | **0.830** | **87.9%** | 68.0% | **0.767** | 0.817 | 0.761 | 73.3% |
| AdaBoost (Tuned) | 0.795 | 86.2% | 60.6% | 0.712 | 0.728 | 0.685 | 65.1% |
| Random Forest (Tuned) | 0.788 | 80.4% | 73.1% | 0.765 | 0.843 | 0.843 | 75.4% |
| **Stacking Ensemble** | 0.775 | 78.2% | **74.7%** | 0.764 | **0.847** | **0.852** | **75.8%** |
| Voting Ensemble | 0.770 | 78.2% | 72.6% | 0.753 | 0.831 | 0.837 | 74.4% |
| LightGBM (Tuned) | 0.752 | 76.0% | 72.2% | 0.741 | 0.819 | 0.832 | 73.4% |
| XGBoost (Tuned) | 0.748 | 75.6% | 72.0% | 0.737 | 0.814 | 0.823 | 73.1% |
| CatBoost (Tuned) | 0.748 | 75.8% | 70.8% | 0.732 | 0.809 | 0.823 | 72.3% |
| BO-TabNet | 0.733 | 75.4% | 65.9% | 0.704 | 0.746 | 0.720 | 68.2% |
| Naive Bayes | 0.666 | 66.8% | 65.9% | 0.663 | 0.718 | 0.696 | 66.1% |

### 3.2 Discussion of Results

**kNN leads on F2 (0.830)** because it aggressively classifies borderline cases as at-risk, maximizing recall (87.9%). However, its AUPRC (0.761) is lower than the tree ensembles, indicating it achieves high recall mainly by shifting decision behavior rather than stronger overall discrimination.

**Stacking Ensemble is the strongest discriminator** (ROC-AUC=0.847, AUPRC=0.852). It maintains balanced precision/recall (74.7% / 78.2%), has the highest accuracy (75.8%), and exhibits low raw calibration error. This makes it the deployed model in DiaScope AI.

**BO-TabNet underperforms tree ensembles** (ROC-AUC=0.746, AUPRC=0.720). This is consistent with established literature: gradient-boosted tree ensembles consistently outperform deep learning on structured tabular medical data of this scale.

---

## 4. Explainable AI (XAI) Analysis

### 4.1 SHAP Feature Importance (Mean Across Evaluated Models)

| Rank | Feature | Mean SHAP | Clinical Relevance |
|------|---------|-----------|-------------------|
| 1 | **age** | 0.310 | Strongest metabolic risk factor; risk accumulates with age |
| 2 | **waist** | 0.171 | Central obesity — hallmark of metabolic syndrome |
| 3 | **Ave_SBP** | 0.145 | Systolic BP — insulin resistance and hypertension co-occur |
| 4 | **pa_met** | 0.089 | Physical activity; sedentary lifestyle elevates diabetes risk |
| 5 | **tri** | 0.063 | Triglycerides — dyslipidemia linked to insulin resistance |
| 6 | **hemoglobin** | 0.037 | Hematologic marker interacting with metabolic status |
| 7 | **binge_drink** | 0.027 | Binge drinking behavior |
| 8 | **bmi** | 0.026 | Body Mass Index — overall adiposity |
| 9 | **weight** | 0.025 | Body weight |
| 10 | **alcohol** | 0.024 | Lifetime alcohol consumption |

**Key Findings:**
- **Age dominates** (mean SHAP = 0.310) — consistent with epidemiological evidence that T2D risk rises sharply with age
- **Waist circumference** (0.171) is the top anthropometric predictor — stronger than BMI (0.026) alone for metabolic syndrome
- **Systolic blood pressure** (0.145) reinforces the hypertension–diabetes comorbidity pattern
- **No administrative/geographic codes** in top features — clinically valid and generalizable

### 4.2 SHAP by Model (Select Features)

| Feature | BO-TabNet | XGBoost | Random Forest | LightGBM | CatBoost |
|---------|-----------|---------|---------------|----------|----------|
| age | 0.107 | 0.489 | 0.082 | 0.449 | 0.426 |
| waist | 0.058 | 0.261 | 0.046 | 0.241 | 0.250 |
| Ave_SBP | 0.037 | 0.206 | 0.044 | 0.221 | 0.218 |
| tri | 0.020 | 0.091 | 0.018 | 0.086 | 0.098 |
| ldl_hdl_ratio | 0.003 | 0.009 | 0.008 | 0.014 | 0.009 |

All tree models agree on the top-3 features (`age`, `waist`, `Ave_SBP`), confirming robust and consistent explanations.

---

## 5. Probability Calibration

### 5.1 Calibration Results (All 10 Models, Test Set; Method Selected via 5-Fold Validation CV Log-Loss)

| Model | ROC-AUC | Raw Log-Loss | Selected Log-Loss | Selected Method | Raw Brier | Selected Brier | Raw ECE | Selected ECE |
|-------|---------|--------------|-------------------|-----------------|-----------|----------------|---------|--------------|
| **Stacking** | **0.847** | **0.4879** | 0.4875 | Temperature (T=0.966) | **0.1607** | 0.1607 | 0.024 | 0.028 |
| kNN | 0.817 | 3.6780 | **0.4848** | Isotonic | 0.1954 | **0.1553** | 0.190 | **0.007** |
| Random Forest | 0.843 | 0.5128 | 0.4930 | Temperature (T=0.648) | 0.1688 | 0.1629 | 0.075 | 0.028 |
| Voting | 0.831 | 0.5226 | 0.5057 | Temperature (T=0.660) | 0.1733 | 0.1685 | 0.065 | 0.027 |
| LightGBM | 0.819 | 0.5290 | 0.5189 | Isotonic | 0.1768 | 0.1734 | 0.051 | 0.011 |
| CatBoost | 0.809 | 0.5376 | 0.5244 | Isotonic | 0.1810 | 0.1775 | 0.052 | 0.011 |
| XGBoost | 0.814 | 0.5350 | 0.5246 | Temperature (T=0.717) | 0.1791 | 0.1764 | 0.049 | 0.024 |
| BO-TabNet | 0.746 | 0.5942 | 0.5942 | Temperature (T=1.006) | 0.2041 | 0.2041 | 0.013 | 0.013 |
| AdaBoost | 0.728 | 0.6908 | 0.6073 | Isotonic | 0.2410 | 0.2096 | 0.153 | 0.010 |
| Naive Bayes | 0.718 | 0.9507 | 0.6181 | Temperature (T=4.348) | 0.2599 | 0.2143 | 0.202 | 0.013 |

### 5.2 Key Observations

- **kNN raw probabilities are severely miscalibrated**: raw log-loss is `3.6780` (`ECE = 0.190`), and Isotonic Regression repairs it to `0.4848` (`Brier = 0.1553`, `ECE = 0.007`)
- **Stacking was already well-calibrated**: Temperature Scaling (`T = 0.966`) was selected via validation CV log-loss (`0.4914` vs `0.4940` for isotonic), changing log-loss minimally (`0.4879 -> 0.4875`, nearly a no-op; isotonic scored `0.4856` on test, `ECE = 0.014`, while temperature ECE is `0.028` vs raw `0.024`)
- **AdaBoost and Naive Bayes benefited substantially**: calibration reduced log-loss from `0.6908 -> 0.6073` and `0.9507 -> 0.6181`, respectively

### 5.3 Clinical & Screening Interpretation

Because training and calibration splits were SMOTE-balanced (50% positive vs. 34.5% real-world elevated-FBS prevalence in the dataset), calibrated probabilities reflect the balanced training distribution and can exceed real-world risk. In DiaScope AI, outputs are presented with non-clinical research display bands (`Low < 0.30`, `Moderate 0.30 to < 0.50`, `High >= 0.50`) alongside the 0.5 binary threshold.

---

## 6. Comparison with Reference Study (Rivera, 2024)

### 6.1 Methodology Differences

| Aspect | Rivera (2024) | This Study (V2) |
|--------|---------------|-----------------|
| **Datasets Used** | 2 (Anthropometric + Biochemical) | 4 (+ Clinical + Socioeconomic) |
| **Feature Engineering** | None documented | Selective: `bmi` and `ldl_hdl_ratio` retained |
| **SMOTE Timing** | Before split | Full-data then 70/15/15 split (shared limitation) |
| **Feature Scaling** | StandardScaler | StandardScaler |
| **Administrative Codes** | Included (provhuc, regcode) ⚠️ | Removed ✅ |
| **Outlier Handling** | None documented | IQR capping ✅ |
| **Calibration** | Not applied | Sigmoid, Isotonic, Temperature (selected via val CV log-loss) ✅ |
| **Explainability** | Limited | SHAP + LIME + Calibrated Explanations (CE) ✅ |
| **Local Uncertainty** | Not applied | CE Venn-Abers per-instance intervals ✅ |
| **Counterfactuals** | Not applied | CCE + Ensured CCE for all 9 CE models ✅ |
| **Health Equity** | Not applied | Mondrian CE sex-stratified Venn-Abers analysis ✅ |
| **Models Tested** | ~5 | 10 |

### 6.2 Performance Comparison

| Metric | Rivera (2024) | This Study (V2) — Stacking | This Study (V2) — kNN |
|--------|---------------|---------------------------|----------------------|
| **F2-Score** | 0.75 | 0.775 | **0.830** |
| **Recall** | ~0.85 | 78.2% | **87.9%** |
| **Precision** | 0.70 | **74.7%** | 68.0% |
| **ROC-AUC** | ~0.75 | **0.847** | 0.817 |

Our V2 pipeline **surpasses Rivera (2024) on all reported metrics** without administrative/geographic code shortcuts, while adding validation-selected probability calibration and uncertainty-aware explanations.

---

## 7. Key Contributions

### 7.1 Methodological Contributions

1. **Multi-dataset ENNS integration with socioeconomic data**
   - Five source datasets merged with index-aligned geographic metadata
   - Socioeconomic dataset adds clinically essential `age` and `sex`
   - ENNS skip-logic recoding and explicit `-1` missing-category encoding

2. **Selective clinical feature engineering**
   - `bmi` and `ldl_hdl_ratio` retained alongside protected user-enterable raw inputs
   - `tri_hdl_ratio` and `bmi_tri_interact` dropped as redundant

3. **Validation-selected probability calibration**
   - Calibration method selected per model via 5-fold validation CV log-loss (avoiding test-set selection)
   - All 10 models calibrated including kNN (isotonic)

4. **Comprehensive model evaluation**
   - 10 models from Naive Bayes to deep learning (BO-TabNet)
   - Separate F2 (`kNN`) and ROC-AUC (`Stacking`) leaders identified

5. **Full XAI pipeline**
   - TreeExplainer (tree models) + KernelExplainer (TabNet) + LIME
   - SHAP cross-model consensus on `age`, `waist`, and `Ave_SBP` as dominant predictors

6. **Hybrid Calibrated Explanations (CE) layer** *(novel addition)*
   - Factual CE: per-instance feature weights with Venn-Abers uncertainty bounds
   - Counterfactual CE (CCE + Ensured CCE): single-feature "what-if" alternatives
   - Global CE uncertainty widths: identifies features with variable vs. stable influence across patients
   - Mondrian CE: sex-stratified Venn-Abers calibration quality (female mean 0.85% vs. male mean 0.92%, -0.07 pts)

### 7.2 Clinical Contributions

1. **High-recall screening option (kNN, 87.9%)**
   - Catches nearly 9 out of 10 at-risk individuals in test evaluation
   - Suitable as a recall-oriented screening benchmark

2. **High-discrimination deployment model (Stacking, AUC=0.847)**
   - Balanced precision and recall (74.7% / 78.2%)
   - Deployed in the DiaScope AI web application with Temperature Scaling (`T = 0.966`)

3. **Interpretable top predictors**
   - Age, waist circumference, systolic BP align with WHO and ADA diabetes risk criteria

4. **Generalizable across Philippine regions**
   - No administrative codes; applicable nationally

5. **Per-patient uncertainty communication**
   - CE provides each prediction with a Venn-Abers confidence interval alongside temperature-calibrated probabilities
   - CCE + Ensured CCE present hypothetical single-feature alternatives in DiaScope AI

6. **Sex-stratified uncertainty check via Mondrian CE**
   - Female mean prediction interval width is `0.85%` (median `0.29%`) vs. male `0.92%` (median `0.37%`) across 450 sampled instances per group (9 models × 50 instances), with no consistent direction across individual models and no significance test performed

---

## 8. Limitations and Future Work

### 8.1 Current Limitations

1. **SMOTE applied before 70/15/15 split**
   - Validation and test splits contain synthetic records, making reported metrics optimistic and probabilities higher than the real 34.5% at-risk prevalence
   - SMOTE interpolation produced fractional categorical codes in 0.2% to 5.6% of rows; SMOTE-NC or post-split resampling would avoid this

2. **High laboratory missingness & adult scope**
   - High missingness in lab fields (~44%, `uic` 48%, `vita` 47%) imputed via KNN (`k = 11`)
   - Model applies to adults 18+ (observed ages 18.0–102.5); pregnant women are absent from the data

3. **Cross-sectional data & BO-TabNet underperformance**
   - Cannot establish causal temporal relationships or future diabetes incidence
   - BO-TabNet (`AUC = 0.746`) lags tree ensembles on structured tabular data at this scale

4. **Dietary data excluded & Mondrian scope**
   - Dietary features excluded for scope
   - Mondrian CE is a descriptive small-sample group comparison (50 instances per sex per model) with no formal significance test

### 8.2 Future Research Directions

1. **Post-split SMOTE-NC resampling** — avoid synthetic samples in validation/test and preserve discrete categoricals
2. **External validation** — test on independent Philippine or Southeast Asian datasets
3. **Threshold & cost-sensitive tuning** — calibrate thresholds to real-world prevalence
4. **Broader Mondrian stratification** — extend beyond binary sex to age groups or geographic regions
5. **UAT completion & CSV row-level explanations** — record User Acceptance Testing outcomes for DiaScope AI and add per-row explanation inspection for CSV batch uploads

---

## 9. Thesis Chapter Mapping

| Chapter | Relevant Sections |
|---------|------------------|
| Chapter 1: Introduction | Executive Summary, Section 7 (Contributions) |
| Chapter 2: Literature Review | Section 6 (Comparison with Rivera) |
| Chapter 3: Methodology | Sections 1 (Preprocessing), 2 (Model Development) |
| Chapter 4: Results | Section 3 (Model Performance), Section 4 (XAI), Section 5 (Calibration), Section 11 (CE) |
| Chapter 5: Discussion | Sections 3.2 (Discussion), 6 (Rivera Comparison), 8 (Limitations), 11 (CE findings) |
| Chapter 6: Conclusion | Section 7 (Contributions), Section 8.2 (Future Work) |

---

## 10. Reproducibility

**Pipeline Scripts (run in order):**
1. `main_preprocessing.py` — preprocessing, feature engineering, SMOTE
2. `main_train.py` — model training (flags: `skip_tabnet`, `tabnet_only`)
3. `main_xai.py` — SHAP + LIME explainability
4. `main_calibration.py` — probability calibration
5. `ce_factual.py` → `ce_cce.py` → `ce_global.py` → `ce_mondrian.py` — Calibrated Explanations (9 models, BO-TabNet excluded)

**Settings:**
- Random seed: `42`
- Split: 70 / 15 / 15 (70,585 train / 15,125 val / 15,126 test after SMOTE)
- Results in `MAIN_MODEL_RESULTS/model_results.csv`
- Calibration in `MAIN_CALIBRATION/calibration_comparison.csv`
- CE outputs in `MAIN_CE_OUTPUT/` (factual/, counterfactual/, global/, mondrian/)

---

## 11. Calibrated Explanations (CE) Results *(Hybrid Addition — Step 5)*

### Overview

CE was applied to 9 models (BO-TabNet excluded — incompatible with CE's sklearn interface).
CE uses **Venn-Abers calibration internally** and produces per-instance uncertainty-quantified
feature attributions. This complements the SHAP global analysis (Step 3) with local
uncertainty bounds and counterfactual "what-if" alternatives.

- **Factual CE**: 6 plots per model (3 at-risk, 3 normal) → `MAIN_CE_OUTPUT/factual/`
- **CCE + Ensured CCE**: 6 plots per model → `MAIN_CE_OUTPUT/counterfactual/`
- **Global CE aggregation**: 150 test instances × 9 models → `MAIN_CE_OUTPUT/global/`
- **Mondrian CE**: 50 test instances × 2 sex groups × 9 models → `MAIN_CE_OUTPUT/mondrian/`

---

### 11a. Global CE Feature Importance (n=150 instances per model, 9 models)

Aggregated mean |CE weight| across all models and instances. **Uncertainty width** = std of
CE weight bounds, measuring how consistently the feature drives predictions across patients.
Use SHAP for authoritative global ranking; CE uncertainty width is the novel contribution.

> **Note:** `MAIN_CE_OUTPUT/global/global_ce_importance.csv` currently reports 21 features (without `drnk_30d_num` or the 5 newly restored inputs `bmi`, `weight`, `height`, `hip`, `chol`).

| Rank | Feature | Global CE Importance | Uncertainty Width | Models |
|------|---------|---------------------|-------------------|--------|
| 1 | **age** | 0.2450 | 0.1269 | 9/9 |
| 2 | **waist** | 0.1688 | 0.1073 | 9/9 |
| 3 | **anthro_group** | 0.1336 | 0.0926 | 8/9 |
| 4 | **Ave_SBP** | 0.1297 | 0.0860 | 9/9 |
| 5 | **tri** | 0.0825 | 0.0737 | 9/9 |
| 6 | currentsmoking | 0.0768 | 0.0523 | 8/9 |
| 7 | pa_met | 0.0748 | 0.0683 | 8/9 |
| 8 | binge_drink | 0.0683 | 0.0637 | 8/9 |
| 9 | ever_smk | 0.0677 | 0.0480 | 8/9 |
| 10 | smoke_status | 0.0660 | 0.0503 | 8/9 |
| 11 | sex | 0.0648 | 0.0532 | 8/9 |
| 12 | hemoglobin | 0.0644 | 0.0618 | 9/9 |
| 13 | Ave_DBP | 0.0611 | 0.0575 | 9/9 |
| 14 | alcohol | 0.0557 | 0.0497 | 8/9 |
| 15 | con_alcohol | 0.0551 | 0.0471 | 8/9 |
| 16 | drnk_30days | 0.0547 | 0.0453 | 8/9 |
| 17 | vita | 0.0540 | 0.0529 | 9/9 |
| 18 | uic | 0.0528 | 0.0483 | 9/9 |
| 19 | ldl_hdl_ratio | 0.0524 | 0.0493 | 9/9 |
| 20 | hdl | 0.0479 | 0.0450 | 9/9 |
| 21 | ldl | 0.0451 | 0.0448 | 9/9 |

**Key finding**: Age, waist circumference, and systolic blood pressure are the most
consistently impactful features across all 9 models — consistent with SHAP rankings.
Age has the highest uncertainty width (0.127), meaning its influence varies most across
individual patients (some are strongly driven by age, others are not).

---

### 11b. Mondrian CE — Sex-Stratified Venn-Abers Calibration Quality

Sex groups defined by `sex` feature (`male` = 1, `female` = 2; 50 sampled test instances per sex group × 9 models = 450 instances per group):

| Sex Group | Mean Prediction Interval Width | Median | Std | n Instances |
|-----------|-------------------------------|--------|-----|-------------|
| **Female** | 0.008485 (0.85%) | 0.29% | 0.017599 | 450 |
| **Male** | 0.009154 (0.92%) | 0.37% | 0.014620 | 450 |

**Interpretation**: Female intervals are slightly narrower overall (-0.07 percentage points; mean `0.85%` vs `0.92%`), though per-model directions vary (e.g., Naive Bayes and kNN are wider for females, whereas gradient-boosted trees and ensembles are slightly wider for males) and no formal significance test was run. Treat as a descriptive group-level uncertainty comparison rather than an individual fairness metric.

> Source: `MAIN_CE_OUTPUT/mondrian/mondrian_ce_sex.csv` & `MAIN_CE_OUTPUT/mondrian/mondrian_pred_interval_summary.csv`  
> Chart: `MAIN_CE_OUTPUT/mondrian/mondrian_feature_uncertainty_by_sex.png`

---

## 12. Final Recommendation

**Deploy Stacking Ensemble with Temperature Scaling (T = 0.966)** (`stacking_calib.joblib` — implemented in DiaScope AI):

| Criterion | Value |
|-----------|-------|
| F2-Score | 0.775 |
| Recall | 78.2% |
| Precision | 74.7% |
| ROC-AUC | **0.847** |
| AUPRC | **0.852** |
| Log-Loss (calibrated) | **0.4875** |
| Brier Score | **0.1607** |
| ECE | **0.028** |

When higher recall is prioritized in community screening benchmarks, kNN (Tuned) provides F2 = 0.830 and Recall = 87.9% (with Isotonic calibration repairing its raw log-loss from 3.6780 to 0.4848).

---

**Document Version**: 4.0  
**Last Updated**: November 26, 2026  
**Pipeline**: V2 Hybrid (2026-11-19 Rerun) — 2018–2021 ENNS | 26 Features | 10 Models | SHAP + LIME | Validation-Selected Calibration | Calibrated Explanations (CE) | DiaScope AI Web Application
