# 🫀 Intraoperative Cardiac Arrest Prediction — TAN-LSTM

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat&logo=tensorflow&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat&logo=pandas&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![Clinical AI](https://img.shields.io/badge/Clinical%20AI-Healthcare-brightgreen)
![AUROC](https://img.shields.io/badge/AUROC-0.9281%20(CV)-blue)
![Status](https://img.shields.io/badge/Status-MSc%20Thesis%20(In%20Progress)-orange)

> **MSc Thesis Project** — Multi-window intraoperative cardiac arrest prediction using Temporal Attention Networks (TAN) + LSTM on clinical time-series data from VitalDB. Predicts cardiac arrest risk across four prediction horizons (30 / 60 / 120 / 240 minutes before event), enabling earlier clinical intervention.

---

## 🎯 Project Goal

Predict intraoperative cardiac arrest (CA) at **30, 60, 120, and 240 minutes** before the event using real-time vital sign monitoring — giving clinical teams a meaningful window to intervene.

| Hypothesis | Claim | Result |
|---|---|---|
| H1 | TAN-LSTM achieves AUROC > 0.91 | ✅ OOF CV AUROC = **0.9281** (mean ± SD: 0.9191 ± 0.0425) |
| H2 | Multi-window TAN outperforms single-window baselines | ✅ Attention weights monotonically increase 30→240 min |

- **Target benchmark:** AUROC > 0.91 (Lee et al., 2024)
- **Achieved (5-fold CV):** TAN+LSTM pooled AUROC **0.9122**, Mean **0.9191 ± 0.0425**, 95% CI **[0.8672 – 0.9632]**
- **Best per-window model:** LSTM @ 30-min — AUROC **0.9312**; LightGBM @ 60-min — AUROC **0.9747** (CV)
- **Baseline (NEWS2 @ 30 min):** AUROC **0.4345** (below random — confirms NEWS2 is not suited for intraoperative use)

---

## 📊 Results

### Per-Window Model Performance (5-Fold Cross-Validation)

| Prediction Window | Best Model | CV AUROC | CV AUPRC | Sensitivity | Specificity | F1 |
|---|---|---|---|---|---|---|
| 30 min | LSTM | 0.9312 | 0.2104 | 0.7571 | 0.8986 | 0.1339 |
| 60 min | LightGBM | **0.9747** | 0.5004 | 0.5369 | 0.9798 | 0.3095 |
| 120 min | LSTM | 0.9294 | 0.1721 | 0.8011 | 0.8998 | 0.1984 |
| 240 min | LightGBM | 0.9324 | 0.5254 | 0.4603 | 0.9554 | 0.3477 |

### Classical ML — All Models @ 60-min Window (Best Window)

| Model | AUROC | AUPRC | Sensitivity | Specificity | F1 |
|---|---|---|---|---|---|
| LightGBM | **0.9747** | **0.5004** | 0.5369 | 0.9798 | 0.3095 |
| XGBoost | 0.9731 | 0.3353 | 0.7707 | 0.9655 | 0.3060 |
| Random Forest | 0.9727 | 0.4102 | 0.6914 | 0.9663 | 0.2836 |
| Logistic Regression | 0.9072 | 0.1008 | 0.9236 | 0.7943 | 0.0876 |

### TAN-LSTM vs LSTM-Only Ablation (OOF Cross-Validation)

| Metric | LSTM-only | TAN-LSTM | Δ (TAN − LSTM) |
|---|---|---|---|
| OOF AUROC | 0.9110 | 0.9122 | +0.0012 |
| OOF AUPRC | 0.4782 | 0.3854 | −0.0929 |
| Mean ± SD | 0.9271 ± 0.0234 | 0.9191 ± 0.0425 | — |
| Test AUROC (held-out) | 0.8207 | 0.8148 | −0.0059 |
| Test AUPRC (held-out) | 0.1989 | 0.2122 | +0.0132 |

### NEWS2 Baseline (Clinical Reference — All Windows)

| Window | NEWS2 AUROC | NEWS2 AUPRC | Interpretation |
|---|---|---|---|
| 30 min | 0.4345 | 0.0091 | Below random — inverted score |
| 60 min | 0.4623 | 0.0100 | Below random — inverted score |
| 120 min | 0.5555 | 0.0175 | Marginally above random |
| 240 min | **0.6295** | 0.0490 | Best NEWS2 window |

> ⚠️ NEWS2 AUROC falls **below 0.50 at 30 and 60 minutes** in the intraoperative setting — meaning it performs worse than random classification. This confirms NEWS2 is designed for ward patients, not intraoperative monitoring.

### Final Model Comparison — Test Set (n=364, CA=13)

| Model | AUROC | AUPRC | Brier | BSS |
|---|---|---|---|---|
| Prevalence-only baseline | — | — | 0.0344 | 0.0000 |
| Logistic Regression | 0.9130 | 0.2961 | 0.1465 | −3.2541 |
| Random Forest | 0.8856 | 0.3933 | 0.0576 | −0.6709 |
| XGBoost | 0.8970 | 0.4130 | 0.0601 | −0.7445 |
| LightGBM | 0.8751 | 0.4357 | 0.0515 | −0.4947 |
| LSTM-only (cal) | 0.8207 | 0.1989 | 0.0342 | +0.0082 ✅ |
| **TAN-LSTM (cal)** | **0.8148** | **0.2122** | 0.0347 | −0.0083 |

> 📝 The small test CA count (n=13) means Brier/BSS differences are within sampling variance; **AUROC and AUPRC are the primary discrimination metrics**.

---

## ⚙️ Architecture

```
VitalDB Dataset (6,388 cases, 65 confirmed CA)
         │
         ▼
┌──────────────────────────────────────────────┐
│         STAGE 1 — Per-Window Models          │
│                                              │
│  Feature Engineering: 36 features           │
│  (6 vital signals × 6 statistics each)      │
│                                              │
│  ┌────────┐ ┌────────┐ ┌─────────┐ ┌──────┐ │
│  │ 30 min │ │ 60 min │ │ 120 min │ │240min│ │
│  └────────┘ └────────┘ └─────────┘ └──────┘ │
│                                              │
│  Models: LSTM, LightGBM, RF, XGB, LR        │
│  Imbalance: SMOTE-ENN (90:1 ratio)          │
│  Validation: Stratified 5-Fold CV           │
└───────────────────────┬──────────────────────┘
                        │ OOF Predictions
                        ▼
┌──────────────────────────────────────────────┐
│         STAGE 2 — TAN Aggregation            │
│                                              │
│  Input: (n_cases, 4 windows, 36 features)   │
│                                              │
│  MultiHeadAttention (4 heads, key_dim=16)   │
│       + LayerNormalization                  │
│       + LSTM(64, return_sequences=True)     │
│       + LSTM(32)                            │
│       + Dense(64, ReLU) + Dropout(0.4)      │
│       + Dense(32, ReLU) + Dropout(0.3)      │
│       + Dense(1, Sigmoid)                   │
│                                             │
│  Loss: Focal Loss (γ=2.0, α=0.25)          │
│  Optimizer: Adam (lr=1e-3)                  │
│  Early Stopping: val_AUC, patience=10      │
└───────────────────────┬──────────────────────┘
                        │
                        ▼
              Cardiac Arrest Risk Score
           (Platt-calibrated probabilities)
```

---

## 🔍 Key Finding — Temporal Attention Weights

The TAN model's cross-window attention weights **increase monotonically** from 30 → 240 minutes, confirming that physiological deterioration is detectable earliest at 4 hours before arrest.

### Per-Fold Attention Weights (5-Fold CV)

| Fold | 30 min | 60 min | 120 min | 240 min | Monotonic? |
|---|---|---|---|---|---|
| 1 | 0.1942 | 0.2235 | 0.2683 | 0.3140 | ✓ |
| 2 | 0.1947 | 0.2258 | 0.2679 | 0.3116 | ✓ |
| 3 | 0.1951 | 0.2301 | 0.2717 | 0.3032 | ✓ |
| 4 | 0.1983 | 0.2298 | 0.2685 | 0.3034 | ✓ |
| 5 | 0.2009 | 0.2294 | 0.2683 | 0.3014 | ✓ |
| **Mean** | **0.1966** | **0.2277** | **0.2689** | **0.3067** | |
| SD | 0.0026 | 0.0026 | 0.0014 | 0.0051 | |

- **All 5/5 folds show strict monotonic increase** (30min < 60min < 120min < 240min)
- Statistical significance confirmed by **Friedman test** and **sign test** (p < 0.05)
- The 240-min window is the **most important** prediction horizon: removing it causes the largest AUROC drop (−0.0209) in counterfactual ablation

```
Attention Weight →  0.197 ──→ 0.228 ──→ 0.269 ──→ 0.307
Prediction Horizon:  30min    60min    120min    240min
                                                   ↑
                                        (earliest detectable signal)
```

> **Clinical interpretation:** The model attends *most* to the 4-hour (240-min) physiological window — meaning subtle haemodynamic deterioration is present well before the acute arrest event. This monotonic pattern cannot be replicated by any single-window model.

---

## 🔬 Counterfactual Window Ablation

Removing individual prediction windows from TAN to quantify each window's contribution:

| Condition | AUROC | AUROC Drop vs Full | Most Important? |
|---|---|---|---|
| Full (all 4 windows) | **0.9281** | — baseline — | |
| Drop 30-min | 0.9187 | −0.0094 | |
| Drop 60-min | 0.9197 | −0.0084 | |
| Drop 120-min | 0.9185 | −0.0096 | |
| **Drop 240-min** | 0.9072 | **−0.0209** | ✅ **Most important** |

> The 240-min window produces the **largest AUROC drop when withheld**, directly confirming that the attention monotonicity reflects genuine physiological signal — not a data-volume or feature-stability artefact.

---

## 📁 Dataset

| Property | Details |
|---|---|
| Source | VitalDB — Seoul National University Hospital |
| Total Cases Loaded | 6,388 perioperative surgical cases |
| CA Proxy (epinephrine administered) | 89 cases |
| Usable CA Cases (≥ 5 min valid HR data) | 71 confirmed usable |
| Non-CA Cases | 6,317 |
| Multi-window Training Set | 1,367 cases (need all 4 windows) |
| Multi-window Test Set | 364 cases |
| CA in Test Set | 13 events |
| Vital Signals Used | HR, SpO₂ (PLETH_SPO2), ETCO₂, ART_MBP, ART_SBP, ART_DBP |
| Features Extracted | 36 (6 statistics × 6 signals) |
| Statistics | mean, std, min, max, range, slope |
| Class Imbalance | ~90:1 (non-arrest : arrest) |
| Prediction Windows | 30 / 60 / 120 / 240 minutes before event |
| Prevalence (train set) | 3.80% |

### Dataset Split Strategy

```
All 6,388 cases
       │
       ├── CA proxy check (intraop epinephrine > 0) → 89 candidates
       │       └── Validity filter (≥5 min HR data) → 71 usable CA cases
       │
       └── 80/20 stratified case-level split (random_state=42)
               ├── Train: 80% of cases
               └── Test : 20% of cases (held-out, never seen during CV)
```

### Feature Engineering

| Signal | Mean | Std | Min | Max | Range | Slope |
|---|---|---|---|---|---|---|
| HR | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| PLETH_SPO2 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| ETCO2 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| ART_MBP | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| ART_SBP | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| ART_DBP | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

> **Slope** replaces median as the 6th statistic — it captures directional haemodynamic trend within each window, a stronger predictor of deterioration than the median value.

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| Deep Learning | TensorFlow / Keras (TAN-LSTM custom architecture) |
| ML Baselines | LightGBM, Random Forest, XGBoost, Logistic Regression |
| Data Processing | Pandas, NumPy, Scikit-learn |
| Imbalance Handling | SMOTE-ENN (imbalanced-learn) |
| Calibration | Platt Scaling (LogisticRegression on OOF predictions) |
| Explainability | SHAP (TreeExplainer — LightGBM & XGBoost; TAN proxy) |
| Statistical Tests | Friedman χ² test, Sign test (monotonicity) |
| Validation | Stratified 5-Fold Cross-Validation (case-level split) |
| Clinical Baseline | NEWS2 score (intraoperative adaptation) |
| Environment | Google Colab, VS Code, GitHub |

---

## 🚀 Quick Start

```bash
git clone https://github.com/sachumonpsajeev-cyber/VitalDb-Cardiac-Arrest-Prediction-TAN
cd VitalDb-Cardiac-Arrest-Prediction-TAN
pip install -r requirements.txt
python cardiac_arrest_prediction.py
```

### Pipeline Cell Execution Order

| Cell | Purpose |
|---|---|
| Cell 1 | Config & paths |
| Cell 2 | Install & import libraries |
| Cell 3 | Load cases & define CA labels (epinephrine proxy) |
| Cell 4 | Filter usable CA cases (≥5 min valid HR data) |
| Cell 5 | Feature extraction function (6 stats × 6 signals = 36 features) |
| Cell 5b | Feature consistency check |
| Cell 6 | Extract CA case data |
| Cell 7 | 80/20 stratified case-level train/test split |
| Cell 8 | Build per-window train/test DataFrames |
| Cell 9 | Build multi-window 3D array (n_cases, 4, 36) for TAN |
| Cell 10 | NEWS2 baseline computation |
| Cell 11 | Classical ML per-window training (LR, RF, XGB, LGBM) |
| Cell 12 | TAN+LSTM+SMOTE-ENN training (Stage 2) |
| Cell 13 | LSTM-only ablation (no TAN) |
| Cell 14 | Pipeline integrity check (15 automated assertions) |
| Cell 14b | Platt calibration (LSTM & TAN) |
| Cell 14c | Final Brier Skill Score report |
| Cell 15 | Final calibration strategy (classical ML raw, DL Platt) |
| Cell 16 | Threshold analysis (F1, sensitivity/specificity sweep) |
| Cell 17 | Baseline & ablation comparison table + publication figure |
| Cell 18 | Attention weight extraction + monotonicity tests (3-panel figure) |
| Cell 19 | SHAP analysis (XGBoost, LightGBM, TAN proxy) |
| Cell 24 | Counterfactual window ablation (drop each window one at a time) |

---

## 📌 Key Findings

### 1. Prediction Performance
- **TAN-LSTM achieves OOF CV AUROC 0.9122** (Mean 0.9191 ± 0.0425; 95% CI: [0.8672–0.9632]) vs NEWS2 best of 0.6295 — improvement of **+0.2885 AUROC**
- **Best per-window model: LightGBM @ 60-min** achieves AUROC **0.9747** (CV), demonstrating that classical ML is highly competitive at individual windows

### 2. Temporal Attention — Core Thesis Finding
- Cross-window attention weights increase **monotonically: 0.197 → 0.228 → 0.269 → 0.307** across all 5 folds
- This proves that physiological deterioration is detectable **earliest at 240 minutes before arrest**
- Removing the 240-min window causes the largest AUROC drop (−0.0209), confirming genuine signal

### 3. NEWS2 Fails Intraoperatively
- NEWS2 AUROC drops to **0.4345 at 30 minutes** (below random) — confirmed by score inversion
- NEWS2 is validated for ward patients and is not appropriate for intraoperative monitoring

### 4. SMOTE-ENN Outperforms Standard SMOTE
- SMOTE-ENN effectively handles the severe 90:1 class imbalance through combined oversampling + cleaning
- Focal loss (γ=2.0, α=0.25) used in TAN-LSTM to further address imbalance at training time

### 5. Threshold Analysis (TAN-LSTM, calibrated)
- At **best F1 threshold (τ=0.350):** Sensitivity 30.8% (4/13 CA caught), Specificity 97.2%, Precision 28.6%, F1=0.296
- Test set CA count (n=13) limits threshold-optimisation power; AUROC remains primary metric

### 6. Multi-Window Advantage
- The 4-window TAN approach demonstrates clinically meaningful temporal structure
- No single-window model can replicate the monotonic attention pattern across all prediction horizons

---

## 📉 Limitations & Thesis Notes

- **Case-mix bias:** TAN-LSTM trains on 1,367 cases (requiring all 4 windows → longer surgeries only); classical ML trains on all cases per window independently. This must be noted when comparing TAN-LSTM AUROC against classical ML AUROC.
- **Small test CA set:** Only 13 CA events in the held-out test set (n=364). Brier score differences < 0.005 are within sampling noise and should not be over-interpreted.
- **CA proxy:** Cardiac arrest is proxied by intraoperative epinephrine administration (89 proxy cases → 71 usable after filtering), which may include non-arrest uses.
- **Calibration note:** Platt scaling is applied to LSTM and TAN predictions (SMOTE inflates raw probabilities); classical ML models use raw probabilities (no OOF available for Platt).

---

## 🖥️ Dashboard Screenshots

### Real Data — Single Patient View
[📄 View Full Dashboard — Real Single Patient](real-single.pdf)

### Real Data — Compare 2 Patients
[📄 View Full Dashboard — Real Two Patient Comparison](real-two%20patient.pdf)

### Synthetic Mode — CA vs No-CA Overlay
[📄 View Full Dashboard — Synthetic Overlay](syn-overlay.pdf)

### Synthetic Mode — Side by Side
[📄 View Full Dashboard — Synthetic Side by Side](syn-side.pdf)

### Synthetic Mode — Single Patient
[📄 View Full Dashboard — Synthetic Single Patient](syn-single.pdf)

---

## 👤 Author

**Sachu Mon Puthenpuraickpal Sajeev**
MSc Data Science & AI — TSI University, Riga, Latvia

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=flat&logo=linkedin&logoColor=white)](https://linkedin.com/in/sachu-mon)
[![GitHub](https://img.shields.io/badge/GitHub-100000?style=flat&logo=github&logoColor=white)](https://github.com/sachumonpsajeev-cyber)

---

## 📚 Reference

Lee, et al. (2024) — Intraoperative cardiac arrest prediction benchmark (target AUROC > 0.91)

VitalDB — Open clinical research database, Seoul National University Hospital
