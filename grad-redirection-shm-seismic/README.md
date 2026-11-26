# Last-Layer Gradient Redirection Defense for SHM and Earthquake Detection

Official PyTorch implementation of **Last-Layer Gradient Redirection**—a deterministic, test-time defense against score-based black-box adversarial attacks on **Structural Health Monitoring (SHM)** and **Earthquake Detection** deep neural networks.

## Key Features
- **O(1) Double Backpropagation:** Computes the simplex-to-input gradient projection in a single second-order pass independent of the number of classes $n$.
- **Strict Top-1 Preservation (0.00% Clean Accuracy Drop):** Greedy fractional knapsack optimization on the probability simplex $\Delta^{n-1}$ guarantees $\arg\max_c \tilde{y}_c(x) = \arg\max_c y_c(x)$.
- **Multi-Modal Benchmarks:** Supports 1D bipolar sensor waveforms (Z-score normalized, SNR-evaluated) and 2D RGB concrete defect images.
- **Dual-GPU (`2x T4`) Accelerated:** Batched query evaluation + `torch.multiprocessing` parallel dispatch across `cuda:0` and `cuda:1`.

## Repository Structure
```text
grad-redirection-shm-seismic/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── core_engine.py              # Unified defense (Grad-Redir + 6 baselines) & 6 batched attacks
│   ├── shm_models_and_data.py      # Session 1: Real CWRU (WDCNN, 1D-ResNet18) & LANL 17-class
│   ├── shm_civil_and_vision.py     # Session 2: CODEBRIM (ResNet18, DenseNet121), ASCE, QUGS
│   └── seismic_models_and_data.py  # Session 3: QuakeXNet, PNW-ML, Pretrained GPD & PhaseNet
├── experiments/
│   ├── run_session1_shm.py         # Dual-GPU runner for Vibration SHM
│   ├── run_session2_civil.py       # Dual-GPU runner for Vision & Civil Frame SHM
│   └── run_session3_seismic.py     # Dual-GPU runner for Earthquake & Seismology
└── results/
    └── .gitkeep                    # CSV outputs are saved here
```

## Benchmarks Included
| Session | Domain | Benchmarks & Architectures | Classes ($n$) |
| :--- | :--- | :--- | :---: |
| **Session 1** | Vibration SHM | Real CWRU (`WDCNN`, `1D-ResNet18`), LANL 3-Story Frame (`1D-ResNet18`) | 10, 17 |
| **Session 2** | Vision & Civil SHM | CODEBRIM (`ResNet-18`, `DenseNet-121`), IASC-ASCE (`Abdeljaber 1D-CNN`), QUGS (`CGsformer`) | 6, 9, 30 |
| **Session 3** | Seismology & Earthquake | `QuakeXNet`, PNW-ML `SeisConvNet`, Pretrained SeisBench `GPD` & `PhaseNet` | 3, 4, 6 |

## Evaluated Defenses & Attacks
- **Defenses:** `None`, `iRND`, `oRND`, `Sine-Post`, `AAA-Sine`, `RLS` (Random Logit Scaling), and **`Grad-Redir` (Ours)**.
- **Attacks:** `NES`, `Bandit-TD`, `Square` (1D temporal & 2D spatial), `SignHunter`, `ZO-SignSGD`, and adaptive **`EOT-NES`**.
- **Metrics:** Clean Accuracy Drop, Attack Success Rate (ASR %), Average Queries (AVG Q), Mean Confusion Impact Index (MCII), Signal-to-Noise Ratio (SNR dB), and Expected Cosine Similarity $\mathbb{E}[\cos\theta]$.

## Quick Start (Local or Kaggle `2x T4` Notebook)

### 1. Clone & Install
```bash
git clone https://github.com/<YOUR_USERNAME>/grad-redirection-shm-seismic.git
cd grad-redirection-shm-seismic
pip install -r requirements.txt
```

### 2. Clone External Benchmark Data (Required for Session 1 Real CWRU)
```bash
git clone --depth 1 https://github.com/srigas/CWRU_Bearing_NumPy.git
```

### 3. Run Experiments
```bash
# Session 1: Vibration SHM (CWRU & LANL)
python experiments/run_session1_shm.py

# Session 2: Vision Bridge SHM (CODEBRIM) & Civil Frame/Truss (ASCE & QUGS)
python experiments/run_session2_civil.py

# Session 3: Earthquake & Seismology (QuakeXNet, PNW-ML, GPD, PhaseNet)
python experiments/run_session3_seismic.py
```

All CSV result tables and hyperparameter sweeps are saved automatically to `results/`.
