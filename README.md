# Constrained Last-Layer Gradient Redirection Defense for SHM & Earthquake Detection (`v2.0-final`)

Official PyTorch implementation of **Top-1 Preserved Constrained Gradient Redirection on the Probability Simplex** — a deterministic, retraining-free, test-time evasion defense against query-based black-box adversarial attacks on **Structural Health Monitoring (SHM)**, **Visual Bridge Inspection**, and **Seismology / Earthquake Early Warning (EEW)** deep neural networks.

## Key Theoretical & Engineering Features
- **Exact Top-1 Preservation (`0.00%` Clean Accuracy Drop, Theorem 1 & Eq. 4-8):** Caps transferable probability mass by $\tau_{\mathrm{safe}}(x) = \min\big(\frac{\epsilon}{2},\, 1-y_{c^*},\, \max(0,\frac{y_{c_1}-y_{c^*}-\gamma}{2}),\, \max(0, y_{c_1}-y_{\mathrm{other}}-\gamma)\big)$, mathematically guaranteeing $\arg\max_c \tilde{y}_c(x) = \arg\max_c y_c(x)$ against *all* competing classes for every budget $\epsilon \in [0, 2]$.
- **Strictly Attacker-Independent Design & Fractional Knapsack Optimality (Theorems 2 & 3, Algorithm 1):** Builds target directions solely from the defender's own self-gradient $g_{\mathrm{self}}(x) = -\nabla_x \log f_{c_1}(x;\theta)$ without access to $y_{\mathrm{true}}$, attacker loss, or target class. Solves the exact single-recipient Fractional Knapsack subproblem in $\mathcal{O}(n \log n)$.
- **$\mathcal{O}(1)$ Double Backpropagation (Eq. 4-18):** Computes the implicit Jacobian-vector product $v = J(x)z = \nabla_{\tilde{y}}\big(z^\top \nabla_x H(\tilde{y}, f(x;\theta))\big)$ with backward pass count independent of the number of classes $n$.
- **Dynamic Orthogonal Direction Switching (`dynamic_ortho`):** Defends against defense-aware adaptive black-box attackers (`SignFlip-NES`, `Adaptive-EOT`) while preserving `0.00%` clean accuracy drop.
- **Leakage-Free & Cross-Dataset Protocols:** Includes Chronological Block Split with 2048-sample Guard Band and Cross-Load Independent-Record Split for CWRU, plus Cross-Dataset Reference Evaluation (zero self-labeling) for SeisBench `PhaseNet` and `GPD`.

---

## Repository Structure
```text
GradRedir-SHM-Earthquake/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── core_engine.py               # Algorithm 1, O(1) Double Backprop, 8 defenses, 8+5 attacks, metrics
│   ├── shm_models_and_data.py       # Domain 1: CWRU (3 split protocols), Official_WDCNN, Official_QCNN, SAEM_1DResNet18
│   ├── shm_civil_and_vision.py      # Domain 3 & 4: CODEBRIM (ResNet-18, DenseNet-121), UCR/UEA (Karim1DFCN, Abdeljaber1DCNN)
│   └── seismic_models_and_data.py   # Domain 2: SeisBench (PhaseNet, GPD), Official_ConvNetQuake, Cross-Dataset Eval
├── experiments/
│   ├── eval_utils.py                # Shared 8-Defense x 8-Attack & 15-point budget sweep runners
│   ├── run_session1_shm.py          # Domain 1: CWRU 1797/1772 RPM + Data Leakage protocol comparison
│   ├── run_session2_civil.py        # Domain 3 & 4: CODEBRIM + UCR/UEA (NATOPS, UWave, CricketX, Earthquakes)
│   ├── run_session3_seismic.py      # Domain 2: SeisBench PhaseNet/GPD (STEAD/ETHZ) + ConvNetQuake + Cross-Dataset
│   └── run_supplementary_eval.py    # gamma/Delta_y sensitivity, cos(theta) stats, 5-seed bootstrap/Wilcoxon, adaptive/transfer, VRAM profiling
├── tests/
│   └── test_theory_and_engine.py    # Unit tests verifying Theorems 1, 2, 3 & Double-Backprop exactness
└── results/
    └── .gitkeep                     # Output CSV tables and summary statistics
```

---

## 15 Evaluated Models Across 4 Operational Domains
| Domain | Dataset / Archive | Architectures | Classes ($n$) |
| :--- | :--- | :--- | :---: |
| **1. Vibration SHM** | CWRU Bearing (`1797` & `1772 RPM`) | `Official_WDCNN` (×2), `SAEM_1DResNet18`, `Official_QCNN` | 10 |
| **2. Seismology & EEW** | SeisBench (`STEAD`, `ETHZ`) & Oklahoma | Pretrained `PhaseNet` (×2), Pretrained `GPD` (×2), `Official_ConvNetQuake` | 3, 6 |
| **3. Visual Bridge SHM** | CODEBRIM (`3×64×64` RGB) | `ResNet-18`, `DenseNet-121` | 6 |
| **4. UCR/UEA Sensors** | `NATOPS`, `UWave`, `CricketX`, `Earthquakes` | `Karim1DFCN` (×3), `Abdeljaber1DCNN` | 2, 6, 8, 12 |

---

## Evaluated Defenses, Attacks & Metrics
- **8 Defense Configurations:** `None`, `iRND` ($\nu=0.02$), `oRND` ($c=1.0$), `Sine-Post`, `AAA-Sine`, `RLS` ($[0.5, 1000]$), `Grad-Redir Raw` (unconstrained, $\epsilon_{\mathrm{gr}}=0.90$), and **`Grad-Redir Ours`** ($\epsilon_{\mathrm{gr}}=0.90, \gamma=10^{-4}$).
- **8 Standard Attacks:** `NES`, `Bandit-TD`, `Square` (1D temporal & 2D spatial), `SignHunter`, `ZO-SignSGD`, `EOT-NES`, `FGSM`, and `PGD` (non-adaptive).
- **5 Adaptive & Transfer Attacks:** `E2E-Diff-PGD`, `BPDA-PGD`, `SignFlip-NES` (Static/Dynamic), `Adaptive-EOT` (Static/Dynamic), and `Transfer-PGD`.
- **Hardware & Environment:** Python 3.11, PyTorch 2.11.0, SeisBench 0.13.0, ObsPy, aeon, NumPy, SciPy, Scikit-learn, tested on NVIDIA Tesla T4 (single-GPU and dual-GPU `2x T4`).

---

## Quick Start

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/Erfan-Zarinkia/GradRedir-SHM-Earthquake.git
cd GradRedir-SHM-Earthquake
pip install -r requirements.txt
```

### 2. Verify Core Theory & Unit Tests (No External Dataset Required)
```bash
python tests/test_theory_and_engine.py
```

### 3. Download External Datasets (Required for Full Reproduction)
```bash
# Domain 1: Real CWRU Bearing NumPy dataset
git clone --depth 1 https://github.com/srigas/CWRU_Bearing_NumPy.git

# Domain 3: Real CODEBRIM Concrete Bridge Defect Images (CERN Zenodo)
# Download & extract https://zenodo.org/records/2620293 into ./codebrim/
# (Domain 2 SeisBench weights & Domain 4 UCR/UEA datasets download automatically via seisbench & aeon)
```

### 4. Run Experiments
```bash
# Domain 1: CWRU Vibration SHM + Data Leakage Protocols (Tables 5-2 to 5-11)
python experiments/run_session1_shm.py

# Domain 3 & 4: CODEBRIM Vision SHM & UCR/UEA Sensors (Tables 5-20 to 5-29)
python experiments/run_session2_civil.py

# Domain 2: SeisBench PhaseNet/GPD & ConvNetQuake + Cross-Dataset Eval (Tables 5-12 to 5-19)
python experiments/run_session3_seismic.py

# Supplementary Suite: gamma sensitivity, cos(theta) stats, 5-seed bootstrap/Wilcoxon, adaptive/transfer & profiling (Tables 5-31 to 5-35)
python experiments/run_supplementary_eval.py
```

---

## Open-Source Reference Repositories
- `CWRU_Bearing_NumPy`: https://github.com/srigas/CWRU_Bearing_NumPy
- `QCNN_for_bearing_diagnosis`: https://github.com/asdvfghg/QCNN_for_bearing_diagnosis
- `SeisBench`: https://github.com/seisbench/seisbench
- `ConvNetQuake`: https://github.com/txpdev/ConvNetQuake
- `QuakeScope`: https://github.com/SeisSCOPED/QuakeScope
- `PNW-ML`: https://github.com/niyiyu/PNW-ML
- `meta-learning-CODEBRIM`: https://github.com/MrtnMndt/meta-learning-CODEBRIM
- `CODEBRIM (CERN Zenodo)`: https://zenodo.org/records/2620293
- `Adversarial-Attacks-Time-Series`: https://github.com/titu1994/Adversarial-Attacks-Time-Series
- `aeon (UCR/UEA Archive)`: https://github.com/aeon-toolkit/aeon

## License
Released under the MIT License. See `LICENSE` for details.
