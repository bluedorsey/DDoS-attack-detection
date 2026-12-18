<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:200122,50:6f0000,100:ff4b2b&height=240&section=header&text=DDoS%20Attack%20Detection&fontSize=56&fontColor=ffffff&animation=twinkling&fontAlignY=38&desc=ADF-MSDA-CGNet%20%C2%B7%20Deep%20learning%20for%20Software-Defined%20Networks&descSize=20&descAlignY=62" alt="DDoS Attack Detection banner" width="100%"/>

<img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&size=21&duration=2800&pause=800&color=FF4B2B&center=true&vCenter=true&width=760&lines=Gate+the+features.+Convolve+the+scales.;CNN+%E2%86%92+GRU+%E2%86%92+Dual+Attention;Benign+or+attack%3F+Explained+with+SHAP;A+reproducible+research+pipeline%2C+end+to+end" alt="Typing animation"/>

<br/><br/>

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Optuna](https://img.shields.io/badge/Optuna-2C5AA0?style=for-the-badge)
![SHAP](https://img.shields.io/badge/SHAP-explainable-8A2BE2?style=for-the-badge)
![Colab](https://img.shields.io/badge/Google_Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)

**A research-grade deep-learning framework that spots DDoS attacks in SDN traffic, and shows you why it flagged them.**

</div>

---

## 🛡️ The model: ADF-MSDA-CGNet

**A**daptive **D**ynamic **F**eature gating + **M**ulti-**S**cale **D**ual **A**ttention **C**NN-**G**RU **Net**work.

```text
 SDN flow record
       │
       ▼
┌───────────────┐   learns a per-flow, per-feature importance weight
│ 1. ADFG gate  │   with a residual path, so no information is destroyed
└───────────────┘
       ▼
┌───────────────┐   three parallel conv branches (kernels 3, 5, 7),
│ 2. MSR-CNN    │   fused by a pointwise conv with a residual shortcut
└───────────────┘
       ▼
┌───────────────┐   models sequential dependencies
│ 3. GRU        │   across the extracted feature maps
└───────────────┘
       ▼
┌───────────────┐   channel attention + temporal attention,
│ 4. DAFM       │   merged by a learnable gated fusion
└───────────────┘
       ▼
  Sigmoid head  →  P(attack)
```

The full mathematical formulation, ready for an IEEE-style manuscript, is in [`paper/PAPER.md`](DDoS_CNN_GRU_Project/paper/PAPER.md).

## 🧪 What the pipeline does

One entry point drives the whole study. Each run writes a timestamped, self-contained folder with its config, environment, seeds, metrics, predictions, checkpoints and figures.

| Stage | Purpose |
|---|---|
| `prepare` | Load, clean, EDA, scale, split, SMOTE balancing |
| `optuna` | Hyper-parameter search |
| `train` | Train ADF-MSDA-CGNet |
| `ablation` | Switch ADFG, CNN, GRU and attention on and off to prove each part matters |
| `baselines` | Compare against classic ML (including XGBoost and LightGBM) and DL baselines |
| `cv` | 5-fold cross-validation |
| `robustness` | Stress tests |
| `shap` | Explainability: which features drive the decision |
| `report` | Tables and figures, including architecture diagram and gate and attention heatmaps |

Metrics reported: accuracy, precision, recall, F1, ROC-AUC, PR-AUC, MCC, Cohen's κ, balanced accuracy, FPR and FNR. A computational-cost report is included.

## 🗂️ Layout

```text
DDoS_CNN_GRU_Project/
├── config/default.json        # Hyper-parameters, seed, folds, trial counts
├── data/raw/                  # dataset_sdn.csv.zip
├── src/                       # Preprocessing, model, evaluation, explainability
├── modules/                   # ADFG gate, MSR-CNN block, DAFM attention
├── models/                    # Model factory (all ablations), ML and DL baselines
├── training/                  # Trainer and k-fold CV
├── optimization/              # Optuna search
├── evaluation/                # Metrics, robustness, SHAP, compute cost
├── visualization/             # Figures and heatmaps
├── experiments/run_experiment.py
├── notebooks/                 # One-file Colab notebook and its builder
└── paper/PAPER.md             # Architecture and math for the manuscript
```

## 🚀 Quick start

```bash
git clone https://github.com/bluedorsey/DDoS-attack-detection.git
cd DDoS-attack-detection/DDoS_CNN_GRU_Project
pip install -r requirements.txt

# run the full study
python experiments/run_experiment.py --stages all

# or pick stages
python experiments/run_experiment.py --stages prepare,train,robustness
python experiments/run_experiment.py --stages optuna --optuna-trials 50
```

Stage order when chained: `prepare → optuna → train → ablation → baselines → cv → robustness → shap → report`.

No GPU at home? Open `notebooks/CNN_GRU_Colab_Standalone.ipynb` in **Google Colab**. It's fully self-contained and downloads the dataset for you.

## ⚙️ Defaults

Seed `42` · 80/20 split · AdamW with cosine schedule · 30 epochs · batch size 64 · early stopping · 5-fold CV · 30 Optuna trials. Everything is overridable in `config/default.json` or on the command line.

## 📚 Dataset

SDN DDoS flow records (`dataset_sdn.csv`), bundled under `data/raw/`.

> Numbers in any paper or report should come from the generated files in `experiments/<run>/results/`, never typed in by hand.

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:ff4b2b,50:6f0000,100:200122&height=100&section=footer" alt="footer" width="100%"/>

<sub>Detect early. Explain clearly. 🔍</sub>

</div>
