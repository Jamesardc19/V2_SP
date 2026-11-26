# Early Detection of the Risk of Diabetes Using Calibrated Explanations and Explainable AI (XAI) with Philippine Data

This repository contains the full machine learning pipeline for early diabetes risk detection using the 2018–2021 Philippine Expanded National Nutrition Survey (ENNS) dataset.

## Project Overview

This study develops, evaluates, and explains machine learning models for diabetes risk prediction using Philippine population data. The pipeline covers:

1. Multi-dataset preprocessing with selective feature engineering
2. Hyperparameter-tuned training of 10 ML/DL models
3. Explainability via SHAP and LIME (XAI) — global feature importance
4. Probability calibration (Platt Scaling, Isotonic Regression, Temperature Scaling)
5. **Calibrated Explanations (CE)** — local uncertainty-aware explanations + counterfactuals + health equity

## Hybrid Methodology (V2 + CE)

| Analysis Layer | Script | Purpose |
|---|---|---|
| Global feature importance | `main_xai.py` (SHAP) | Theoretically grounded global ranking via Shapley values |
| CE uncertainty per feature | `main_ce.py` | How *consistently* each feature drives predictions (uncertainty width) |
| Local explanation per patient | `main_ce.py` (factual CE) | Uncertainty-aware individual explanation with confidence intervals |
| Counterfactuals | `main_ce.py` (CCE + Ensured) | Actionable "what-if" with reliability filter |
| Probability calibration | `main_calibration.py` | Platt / Isotonic / Temperature comparison |
| Health equity | `main_ce.py` (Mondrian CE) | Sex-stratified Venn-Abers uncertainty comparison |

**Best model by F2-score**: kNN (Tuned) — F2=0.830, Recall=87.9%  
**Best model by discrimination**: Stacking Ensemble — ROC-AUC=0.847, AUPRC=0.852

---

## Directory Structure

```
├── DATASETS/
│   └── 2018-2021/                          # ENNS 2018-2021 (with data dictionaries)
│       ├── MAIN DATASET/
│       │   ├── data-set_anthrop.csv        # Anthropometric measurements
│       │   ├── data-set_biochemical.csv    # Biochemical/lipid panel
│       │   ├── data-set_clinical.csv       # Clinical (BP, hemoglobin, etc.)
│       │   ├── data-set_dietary_indiv.csv  # Dietary intake (excluded by default)
│       │   └── data-set_socio.csv          # Socioeconomic (age, sex)
│       ├── ANTHROP DATASET/ BIOMEDICAL DATASET/ CLINICAL DATASET/
│       ├── DIETARY INDIV DATASET/ SOCIO DATASET/
│
├── Thesis Manuscript/                      # Proposal, SP document templates, reference papers, notes
├── ARCHIVE/                                # Local only (git-ignored): earlier versions and unused material
│   ├── code/  docs/  notebooks/            # Superseded scripts, documents, notebooks
│   ├── outputs/  model_binaries/           # Earlier outputs and trained models
│   ├── experiments_2013/                   # 2013-dataset experiments
│   ├── datasets_unused/  reference/        # 2013 and 2015 data, extracted reference text
│   └── legacy_archives/                    # Earlier archive folders
│
├── MAIN_PREPROCESS_OUTPUT/                 # Preprocessed arrays, scalers, feature list
├── MAIN_TRAINED_MODELS/                    # Saved model files (.joblib / .zip)
├── MAIN_MODEL_RESULTS/                     # Metrics CSV, confusion matrices
├── MAIN_XAI/
│   ├── SHAP/                               # SHAP plots and global_importance.csv
│   └── LIME/                               # LIME local explanation plots
├── MAIN_CALIBRATION/                       # Calibration plots and comparison CSV
├── MAIN_CE_OUTPUT/                         # Step 5 — Calibrated Explanations output
│   ├── factual/                            # Per-model: CE plots + _narrative.txt
│   │   └── <model_key>/
│   ├── counterfactual/                     # Per-model: CCE + Ensured CCE plots
│   │   └── <model_key>/
│   ├── global/                             # global_ce_importance.csv/png, heatmap
│   └── mondrian/                           # Sex-stratified uncertainty comparison
│
├── V2_Pipeline.ipynb                       # Notebook documentation of the full V2 pipeline
├── THESIS_RESULTS_SUMMARY.md               # Consolidated V2 results
├── preprocessing_pipeline_v7.py            # Core preprocessing utilities
├── main_preprocessing.py                   # Step 1 — preprocessing
├── main_eda_extra.py                       # Supplementary EDA (eda2_* outputs)
├── main_train.py                           # Step 2 — training
├── main_xai.py                             # Step 3 — SHAP + LIME
├── main_calibration.py                     # Step 4 — Platt / Isotonic / Temperature
├── ce_utils.py                             # Step 5 shared utilities (imported by all ce_*.py)
├── ce_factual.py                           # Step 5a — factual CE plots + narratives
├── ce_cce.py                               # Step 5b — CCE + Ensured CCE plots
├── ce_global.py                            # Step 5c — global CE importance (crash-safe, n=150)
└── ce_mondrian.py                          # Step 5d — Mondrian sex-stratified CE
```

---

## Requirements

```
pandas numpy scikit-learn matplotlib seaborn imbalanced-learn
xgboost lightgbm catboost pytorch-tabnet torch optuna shap lime joblib
calibrated-explanations
```

Install all at once:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn imbalanced-learn xgboost lightgbm catboost pytorch-tabnet optuna shap lime joblib calibrated-explanations
```

---

## Pipeline Execution

Run scripts in this order:

### Step 1 — Preprocessing

```bash
python main_preprocessing.py
```

**What it does:**
1. Loads and merges anthropometric, biochemical, and clinical datasets
2. Integrates socioeconomic dataset (adds `age` and `sex`)
3. Recodes special survey missing codes to `NaN`
4. Creates binary target: `diabetes = 1` if FBS ≥ 100 mg/dL
5. Applies **selective feature engineering**:
   - `bmi` from weight ÷ (height/100)² — retained alongside `weight` and `height`
   - `tri_hdl_ratio`, `ldl_hdl_ratio`, `bmi_tri_interact` computed (`ldl_hdl_ratio` retained; `tri_hdl_ratio` and `bmi_tri_interact` dropped as redundant)
6. ENNS skip-logic recoding (`alcohol`/`con_alcohol`/`drnk_30days`, `ever_smk` code `6` for current smokers); drops `drnk_30d_num` and `alcohol_status`
7. KNN imputation (`k = 11`) on 16 continuous features; explicit `-1` missing category for remaining categorical blanks
8. IQR-based outlier capping (1.5 × IQR) on continuous features
9. StandardScaler on continuous features
10. Correlation-based feature filtering (threshold = 0.80 with 12 protected user-enterable features; retains `chol` and `ldl`)
11. SMOTE (strategy = 1.0) applied to full dataset before 70/15/15 stratified split (70,585 train / 15,125 val / 15,126 test)

**Outputs** → `MAIN_PREPROCESS_OUTPUT/`:
- `X_train.npy`, `X_val.npy`, `X_test.npy`, `y_train.npy`, `y_val.npy`, `y_test.npy`
- `feature_list.csv` — 26 final features
- `preprocessing_info.pkl` — scaler, imputer, feature metadata
- `EDA/` — demographic and descriptive plots

### Step 2 — Training

```bash
python main_train.py
```

Trains 10 models with RandomizedSearchCV (traditional ML) and Optuna BO (TabNet):

| # | Model | Optimization |
|---|-------|-------------|
| 1 | BO-TabNet | Optuna Bayesian Optimization (30 trials) |
| 2 | Naive Bayes | — |
| 3 | kNN | RandomizedSearchCV (F2, 5-fold) |
| 4 | AdaBoost | RandomizedSearchCV |
| 5 | XGBoost | RandomizedSearchCV (30 iter) |
| 6 | Random Forest | RandomizedSearchCV (30 iter) |
| 7 | CatBoost | RandomizedSearchCV (30 iter) |
| 8 | LightGBM | RandomizedSearchCV (30 iter) |
| 9 | Stacking Ensemble | RF + XGB + LightGBM → Logistic Regression meta |
| 10 | Voting Ensemble | RF + XGB + LightGBM (soft vote) |

**Config flags** (in `main_train.py → Config`):

| Flag | Default | Description |
|------|---------|-------------|
| `skip_tabnet` | `False` | Skip TabNet, load prior metrics from CSV |
| `tabnet_only` | `False` | Train only TabNet, load other model metrics from CSV |

**Outputs** → `MAIN_MODEL_RESULTS/` and `MAIN_TRAINED_MODELS/`

### Step 3 — Explainability (XAI)

```bash
python main_xai.py
```

- **SHAP**: TreeExplainer for tree models, KernelExplainer for BO-TabNet
  - Global bar, beeswarm, dependency, waterfall plots per model
  - `global_importance.csv` — mean SHAP across all models
- **LIME**: Local explanations for BO-TabNet and Stacking Ensemble

**Outputs** → `MAIN_XAI/SHAP/` and `MAIN_XAI/LIME/`

### Step 4 — Calibration

```bash
python main_calibration.py
```

Applies three calibration methods per model:
- **Sigmoid** (Platt Scaling)
- **Isotonic Regression**
- **Temperature Scaling**

Evaluates using Log-Loss, Brier score, and ECE. Calibration method per model is selected via 5-fold cross-validated Log-Loss on the validation set. Saves calibrated models and comparison CSV.

**Outputs** → `MAIN_CALIBRATION/`

### Step 5 — Calibrated Explanations (CE) *(Hybrid Addition)*

Step 5 is split into 4 independent scripts for reliability. Run them in order:

```bash
python ce_factual.py    # 5a — factual CE plots + narratives  (~20-30 min)
python ce_cce.py        # 5b — CCE + Ensured CCE plots        (~25-40 min)
python ce_global.py     # 5c — global CE importance (n=150)   (~30-90 min, crash-safe)
python ce_mondrian.py   # 5d — sex-stratified Mondrian CE     (~30-60 min)
```

> **Run after** Steps 1–2 (models must exist). Steps 3 and 4 can run independently.
> Loads **uncalibrated** models from `MAIN_TRAINED_MODELS/` — CE applies Venn-Abers
> calibration internally. Do **not** load from `MAIN_TRAINED_MODELS_CALIB/`.
>
> **`ce_global.py` is crash-safe** — saves a checkpoint per model (`ckpt_*.csv`).
> If it crashes or is interrupted, rerun it and already-completed models are skipped.

For each of the 10 models, produces:

| Output | Description | Files |
|--------|-------------|-------|
| **Factual CE** | Feature weights with confidence intervals per patient + narrative text | `factual/<model>/ce_factual_*.png` + `_narrative.txt` |
| **CCE** | Counterfactual "what-if" with uncertainty | `counterfactual/<model>/cce_*.png` |
| **Ensured CCE** | Filtered CCE — only reliable alternatives (Lofstrom et al., 2024) | `counterfactual/<model>/cce_ensured_*.png` |
| **Global CE** | Mean \|weight\| + uncertainty width aggregated across all models | `global/global_ce_importance.csv/png` |
| **Mondrian CE** | Sex-stratified Venn-Abers: uncertainty width by sex group | `mondrian/mondrian_pred_interval_summary.csv` |

**Hybrid interpretation guide:**

| Question | Where to look |
|----------|---------------|
| Which features matter most globally? | `MAIN_XAI/SHAP/global_importance.csv` (Step 3) |
| How consistently does each feature matter? | `MAIN_CE_OUTPUT/global/global_ce_importance.csv` (uncertainty_width column) |
| Why is *this patient* at risk? | `MAIN_CE_OUTPUT/factual/<model>/` plots + narratives |
| What could change *this patient's* outcome? | `MAIN_CE_OUTPUT/counterfactual/<model>/cce_ensured_*.png` |
| Does uncertainty differ between sexes? | `MAIN_CE_OUTPUT/mondrian/mondrian_pred_interval_summary.csv` |
| What are the calibrated probabilities? | `MAIN_CALIBRATION/` (Step 4) |

---

## Final Results

### Model Performance (Test Set)

| Model | F2 | Recall | Precision | ROC-AUC | AUPRC | Accuracy |
|-------|----|--------|-----------|---------|-------|----------|
| **kNN (Tuned)** | **0.830** | **87.9%** | 68.0% | 0.817 | 0.761 | 73.3% |
| AdaBoost (Tuned) | 0.795 | 86.2% | 60.6% | 0.728 | 0.685 | 65.1% |
| Random Forest (Tuned) | 0.788 | 80.4% | 73.1% | 0.843 | 0.843 | 75.4% |
| **Stacking Ensemble** | 0.775 | 78.2% | **74.7%** | **0.847** | **0.852** | **75.8%** |
| Voting Ensemble | 0.770 | 78.2% | 72.6% | 0.831 | 0.837 | 74.4% |
| LightGBM (Tuned) | 0.752 | 76.0% | 72.2% | 0.819 | 0.832 | 73.4% |
| XGBoost (Tuned) | 0.748 | 75.6% | 72.0% | 0.814 | 0.823 | 73.1% |
| CatBoost (Tuned) | 0.748 | 75.8% | 70.8% | 0.809 | 0.823 | 72.3% |
| BO-TabNet | 0.733 | 75.4% | 65.9% | 0.746 | 0.720 | 68.2% |
| Naive Bayes | 0.666 | 66.8% | 65.9% | 0.718 | 0.696 | 66.1% |

### Calibration Results (Selected Method per Model via Validation CV Log-Loss)

| Model | ROC-AUC | Raw Log-Loss | Selected Log-Loss | Selected Method | Brier Score | ECE |
|-------|---------|--------------|-------------------|-----------------|-------------|-----|
| **Stacking** | **0.847** | **0.4879** | 0.4875 | Temperature (T=0.966) | 0.1607 | 0.028 |
| kNN | 0.817 | 3.6780 | **0.4848** | Isotonic | **0.1553** | **0.007** |
| Random Forest | 0.843 | 0.5128 | 0.4930 | Temperature (T=0.648) | 0.1629 | 0.028 |
| Voting | 0.831 | 0.5226 | 0.5057 | Temperature (T=0.660) | 0.1685 | 0.027 |
| LightGBM | 0.819 | 0.5290 | 0.5189 | Isotonic | 0.1734 | 0.011 |
| CatBoost | 0.809 | 0.5376 | 0.5244 | Isotonic | 0.1775 | 0.011 |
| XGBoost | 0.814 | 0.5350 | 0.5246 | Temperature (T=0.717) | 0.1764 | 0.024 |
| BO-TabNet | 0.746 | 0.5942 | 0.5942 | Temperature (T=1.006) | 0.2041 | 0.013 |
| AdaBoost | 0.728 | 0.6908 | 0.6073 | Isotonic | 0.2096 | 0.010 |
| Naive Bayes | 0.718 | 0.9507 | 0.6181 | Temperature (T=4.348) | 0.2143 | 0.013 |

### Top SHAP Features (Mean Across Models)

| Rank | Feature | Mean SHAP | Clinical Meaning |
|------|---------|-----------|-----------------|
| 1 | `age` | 0.310 | Age — strongest metabolic risk factor |
| 2 | `waist` | 0.171 | Waist circumference — central obesity |
| 3 | `Ave_SBP` | 0.145 | Systolic BP — hypertension indicator |
| 4 | `pa_met` | 0.089 | Physical activity — metabolic equivalent |
| 5 | `tri` | 0.063 | Triglycerides — lipid metabolism |
| 6 | `hemoglobin` | 0.037 | Hematologic marker |
| 7 | `binge_drink` | 0.027 | Binge drinking indicator |
| 8 | `bmi` | 0.026 | Body Mass Index — overall adiposity |
| 9 | `weight` | 0.025 | Body weight |
| 10 | `alcohol` | 0.024 | Lifetime alcohol consumption |

---

## Key Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| SMOTE timing | Before 70/15/15 split (on full data) | Balances classes across splits (note: val/test include synthetic samples) |
| Feature engineering | Selective (`bmi`, `ldl_hdl_ratio` retained) | `tri_hdl_ratio` and `bmi_tri_interact` removed; user-enterable raw inputs kept |
| `chol` and `ldl` | Both retained (12 protected features) | Distinct user-enterable laboratory measures preserved through correlation filter |
| Missingness & skip logic | Skip-logic recoding + `-1` category; `drnk_30d_num` dropped | Avoids mode distortion on conditional items and drops invalid 999999 codes |
| Population filter | None — all adult ENNS records included | Broader coverage aligns with national screening scope |
| Primary metric | F2-score (β=2) | Recall weighted 2× — missing a diabetic case is costlier than a false positive |
| Recommended deployment model | Stacking Ensemble + Temperature Scaling (T=0.966) | Highest discrimination (AUC=0.847) with validation-selected calibration |

---

## Reproducibility

- Fixed random seed: `42` across all scripts
- Train / Val / Test split: **70 / 15 / 15** (70,585 / 15,125 / 15,126 after SMOTE)
- Preprocessing transformers fitted cleanly after target creation (missing-FBS rows dropped first); calibration methods selected via 5-fold validation CV log-loss
- Hyperparameters logged in `MAIN_MODEL_RESULTS/model_results.csv`

---

## Citation

```
Early Detection of the Risk of Diabetes Using Calibrations on Explainable
Artificial Intelligence (XAI) with Philippine Data
2018–2021 ENNS Dataset — FNRI, Department of Science and Technology
```
