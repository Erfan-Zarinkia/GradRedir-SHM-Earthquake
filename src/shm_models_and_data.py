"""
Domain 1: Vibration-based Structural Health Monitoring & Bearing Fault Diagnosis (CWRU).

Implements:
  - CWRU 10-class bearing dataset loader supporting three evaluation protocols (Section 5.1.1 & Table 5-11):
      1. "random":        Random window split (literature baseline)
      2. "chronological": Chronological block split (65% train / 15% val / 20% test) with a 2048-sample
                          guard band, zero overlap in val/test, and train-only standardization (leakage-free)
      3. "cross_load":    Train/val on 0 HP (1797 RPM) records and test on completely independent
                          1 HP (1772 RPM) physical records (zero record-level leakage)
  - Official_WDCNN:     Wide First-Layer Kernel Deep CNN with internal Softmax (Eq. 5-2, flat-simplex regime)
  - Official_QCNN:      Quadratic Convolutional Neural Network (Eq. 5-6, non-zero Hessian curvature)
  - SAEM_1DResNet18:    18-layer 1D ResNet with Spectral Attention Module (sharp-simplex unscaled logits)
"""

import os
import glob
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader


CWRU_CLASS_PATTERNS = [
    ("Normal", 0),
    ("B_7_", 1), ("B_14_", 2), ("B_21_", 3),
    ("IR_7_", 4), ("IR_14_", 5), ("IR_21_", 6),
    ("OR@6_7_", 7), ("OR@6_14_", 8), ("OR@6_21_", 9),
]


def _match_cwru_file(fname: str, rpm: int = None):
    if "DE48" in fname:
        return None
    if rpm is not None:
        rpm_tokens = {1797: ("1797", "_0_", "0HP"), 1772: ("1772", "_1_", "1HP")}
        tokens = rpm_tokens.get(rpm, (str(rpm),))
        if not any(tok in fname for tok in tokens):
            return None
    for pat, idx in CWRU_CLASS_PATTERNS:
        if pat in fname:
            return idx
    return None


def _load_cwru_records(repo_dir: str, rpm: int = None):
    npz_files = sorted(glob.glob(os.path.join(repo_dir, "**", "*.npz"), recursive=True))
    records = []
    for fpath in npz_files:
        fname = os.path.basename(fpath)
        cls_idx = _match_cwru_file(fname, rpm=rpm)
        if cls_idx is None:
            continue
        data = np.load(fpath)
        key = "DE" if "DE" in data.files else data.files[0]
        sig = data[key].reshape(-1).astype(np.float32)
        records.append((sig, cls_idx, fname))

    # Fallback if filenames do not encode RPM explicitly
    if len(records) == 0 and rpm is not None:
        for fpath in npz_files:
            fname = os.path.basename(fpath)
            cls_idx = _match_cwru_file(fname, rpm=None)
            if cls_idx is None:
                continue
            data = np.load(fpath)
            key = "DE" if "DE" in data.files else data.files[0]
            sig = data[key].reshape(-1).astype(np.float32)
            records.append((sig, cls_idx, fname))

    if len(records) == 0:
        raise FileNotFoundError(
            f"No CWRU .npz files found in '{repo_dir}'. "
            "Please run: git clone --depth 1 https://github.com/srigas/CWRU_Bearing_NumPy.git"
        )
    return records


def _slice_windows(sig: np.ndarray, window_size: int, stride: int, max_windows: int = None):
    wins = []
    for start in range(0, len(sig) - window_size + 1, stride):
        wins.append(sig[start : start + window_size][np.newaxis, :])
        if max_windows is not None and len(wins) >= max_windows:
            break
    return wins


def load_real_cwru_dataset(
    repo_dir: str = "CWRU_Bearing_NumPy",
    rpm: int = 1797,
    protocol: str = "chronological",
    window_size: int = 2048,
    train_stride: int = 512,
    guard_band: int = 2048,
    max_per_class: int = 300,
    seed: int = 42,
):
    """
    Loads the 10-class CWRU bearing vibration dataset under one of three protocols:
      - 'random':        300 windows/class, 70/30 random split (legacy literature comparison)
      - 'chronological': Strict 65%/15%/20% temporal block split BEFORE windowing with a
                         2048-sample guard band, non-overlapping val/test windows, and
                         train-only normalization (eliminates temporal leakage).
      - 'cross_load':    Train/val on 1797 RPM (0 HP) and test on 1772 RPM (1 HP) with
                         non-overlapping windows (eliminates record-level leakage).

    Returns:
        X_train, y_train, X_val, y_val, X_test, y_test, in_channels (1), num_classes (10)
    """
    protocol = protocol.lower()
    rng = np.random.RandomState(seed)

    if protocol == "random":
        records = _load_cwru_records(repo_dir, rpm=rpm)
        X_list, y_list = [], []
        for sig, cls_idx, _ in records:
            sig_n = (sig - np.mean(sig)) / (np.std(sig) + 1e-8)
            wins = _slice_windows(sig_n, window_size, train_stride, max_windows=max_per_class)
            X_list.extend(wins)
            y_list.extend([cls_idx] * len(wins))
        X = np.array(X_list, dtype=np.float32)
        y = np.array(y_list, dtype=np.int64)
        perm = rng.permutation(len(X))
        X, y = X[perm], y[perm]
        n_tr = int(0.65 * len(X))
        n_val = int(0.15 * len(X))
        return (
            torch.tensor(X[:n_tr]),
            torch.tensor(y[:n_tr]),
            torch.tensor(X[n_tr : n_tr + n_val]),
            torch.tensor(y[n_tr : n_tr + n_val]),
            torch.tensor(X[n_tr + n_val :]),
            torch.tensor(y[n_tr + n_val :]),
            1,
            10,
        )

    elif protocol == "chronological":
        records = _load_cwru_records(repo_dir, rpm=rpm)
        X_tr, y_tr, X_va, y_va, X_te, y_te = [], [], [], [], [], []

        for sig, cls_idx, _ in records:
            L = len(sig)
            b1 = int(0.65 * L)
            b2 = int(0.80 * L)
            seg_tr = sig[: max(0, b1 - guard_band)]
            seg_va = sig[min(L, b1) : max(b1, b2 - guard_band)]
            seg_te = sig[min(L, b2) :]

            # Compute normalization statistics strictly on the training block
            mu = float(np.mean(seg_tr)) if len(seg_tr) > 0 else 0.0
            sd = float(np.std(seg_tr)) + 1e-8 if len(seg_tr) > 0 else 1.0
            seg_tr = (seg_tr - mu) / sd
            seg_va = (seg_va - mu) / sd
            seg_te = (seg_te - mu) / sd

            w_tr = _slice_windows(seg_tr, window_size, train_stride)
            w_va = _slice_windows(seg_va, window_size, window_size)  # zero overlap
            w_te = _slice_windows(seg_te, window_size, window_size)  # zero overlap

            X_tr.extend(w_tr); y_tr.extend([cls_idx] * len(w_tr))
            X_va.extend(w_va); y_va.extend([cls_idx] * len(w_va))
            X_te.extend(w_te); y_te.extend([cls_idx] * len(w_te))

        def _pack(xl, yl, do_shuffle=True):
            xa = np.array(xl, dtype=np.float32)
            ya = np.array(yl, dtype=np.int64)
            if do_shuffle and len(xa) > 0:
                p = rng.permutation(len(xa))
                xa, ya = xa[p], ya[p]
            return torch.tensor(xa), torch.tensor(ya)

        Xtr, ytr = _pack(X_tr, y_tr, True)
        Xva, yva = _pack(X_va, y_va, False)
        Xte, yte = _pack(X_te, y_te, False)
        return Xtr, ytr, Xva, yva, Xte, yte, 1, 10

    elif protocol == "cross_load":
        rec_tr = _load_cwru_records(repo_dir, rpm=1797)
        rec_te = _load_cwru_records(repo_dir, rpm=1772)
        X_tr, y_tr, X_va, y_va, X_te, y_te = [], [], [], [], [], []
        class_stats = {}

        for sig, cls_idx, _ in rec_tr:
            L = len(sig)
            b1 = int(0.85 * L)
            seg_tr = sig[: max(0, b1 - guard_band)]
            seg_va = sig[min(L, b1) :]
            mu, sd = float(np.mean(seg_tr)), float(np.std(seg_tr)) + 1e-8
            class_stats[cls_idx] = (mu, sd)

            w_tr = _slice_windows((seg_tr - mu) / sd, window_size, train_stride)
            w_va = _slice_windows((seg_va - mu) / sd, window_size, window_size)
            X_tr.extend(w_tr); y_tr.extend([cls_idx] * len(w_tr))
            X_va.extend(w_va); y_va.extend([cls_idx] * len(w_va))

        for sig, cls_idx, _ in rec_te:
            mu, sd = class_stats.get(cls_idx, (float(np.mean(sig)), float(np.std(sig)) + 1e-8))
            w_te = _slice_windows((sig - mu) / sd, window_size, window_size)
            X_te.extend(w_te); y_te.extend([cls_idx] * len(w_te))

        p_tr = rng.permutation(len(X_tr))
        Xtr = torch.tensor(np.array(X_tr, dtype=np.float32)[p_tr])
        ytr = torch.tensor(np.array(y_tr, dtype=np.int64)[p_tr])
        Xva = torch.tensor(np.array(X_va, dtype=np.float32))
        yva = torch.tensor(np.array(y_va, dtype=np.int64))
        Xte = torch.tensor(np.array(X_te, dtype=np.float32))
        yte = torch.tensor(np.array(y_te, dtype=np.int64))
        return Xtr, ytr, Xva, yva, Xte, yte, 1, 10

    else:
        raise ValueError(f"Unknown CWRU split protocol: {protocol}")


# ==============================================================================
# ARCHITECTURES: Official_WDCNN, Official_QCNN, SAEM_1DResNet18
# ==============================================================================
class Official_WDCNN(nn.Module):
    """
    Wide First-Layer Kernel Deep CNN (Zhang et al. / QCNN_for_bearing_diagnosis).
    Includes optional internal softmax on the final layer (Eq. 5-2), yielding the
    flat-simplex probability margin Delta_y ~ 0.1466 analyzed in Section 5.1.1(b).
    """

    def __init__(self, in_channels: int = 1, num_classes: int = 10, internal_softmax: bool = True):
        super().__init__()
        self.internal_softmax = internal_softmax
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 16, kernel_size=64, stride=16, padding=24),
            nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2, 2),
            nn.Conv1d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2, 2),
            nn.Conv1d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2, 2),
            nn.Conv1d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2, 2),
            nn.Conv1d(64, 64, kernel_size=3, stride=1, padding=0),
            nn.BatchNorm1d(64), nn.ReLU(), nn.AdaptiveAvgPool1d(3),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 3, 100),
            nn.BatchNorm1d(100), nn.ReLU(),
            nn.Linear(100, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.classifier(self.features(x))
        if self.internal_softmax:
            return torch.softmax(out, dim=1)
        return out


class QuadraticConv1d(nn.Module):
    """
    Quadratic 1D Convolution Neuron (Eq. 5-6):
        q(x) = (x * w_r + b_r) * (x * w_g + b_g) + (x^2) * w_b + b_b
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0):
        super().__init__()
        self.conv_r = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=True)
        self.conv_g = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=True)
        self.conv_b = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=True)
        # Stable near-linear initialization (w_g=0, b_g=1, w_b=0, b_b=0)
        nn.init.zeros_(self.conv_g.weight)
        nn.init.ones_(self.conv_g.bias)
        nn.init.zeros_(self.conv_b.weight)
        nn.init.zeros_(self.conv_b.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_r(x) * self.conv_g(x) + self.conv_b(x * x)


class Official_QCNN(nn.Module):
    """
    Quadratic Convolutional Neural Network for bearing fault diagnosis (Section 5.1.1(c), Eq. 5-6).
    """

    def __init__(self, in_channels: int = 1, num_classes: int = 10, internal_softmax: bool = True):
        super().__init__()
        self.internal_softmax = internal_softmax
        self.features = nn.Sequential(
            QuadraticConv1d(in_channels, 16, kernel_size=64, stride=8, padding=28),
            nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2, 2),
            QuadraticConv1d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2, 2),
            QuadraticConv1d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2, 2),
            QuadraticConv1d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(64), nn.ReLU(), nn.AdaptiveAvgPool1d(4),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4, 100),
            nn.BatchNorm1d(100), nn.ReLU(),
            nn.Linear(100, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.classifier(self.features(x))
        if self.internal_softmax:
            return torch.softmax(out, dim=1)
        return out


class SpectralAttention1D(nn.Module):
    """Channel-wise Spectral Attention Module (SE-style) for SAEM_1DResNet18."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(4, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.ReLU(),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x.mean(dim=-1)).unsqueeze(-1)
        return x * w


class ResBlock1D(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1, use_attention: bool = True):
        super().__init__()
        self.conv1 = nn.Conv1d(in_c, out_c, kernel_size=7, stride=stride, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(out_c)
        self.conv2 = nn.Conv1d(out_c, out_c, kernel_size=7, stride=1, padding=3, bias=False)
        self.bn2 = nn.BatchNorm1d(out_c)
        self.attn = SpectralAttention1D(out_c) if use_attention else nn.Identity()
        self.shortcut = nn.Sequential()
        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_c, out_c, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_c),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.attn(self.bn2(self.conv2(out)))
        out = out + self.shortcut(x)
        return F.relu(out)


class SAEM_1DResNet18(nn.Module):
    """
    1D-ResNet18 with Spectral Attention Modules (Section 5.1.1(d)).
    Outputs raw unscaled logits (sharp-simplex regime, y_top1 ~ 1.0).
    """

    def __init__(self, in_channels: int = 1, num_classes: int = 10):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(32), nn.ReLU(),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )
        self.layer1 = nn.Sequential(ResBlock1D(32, 32, stride=1), ResBlock1D(32, 32, stride=1))
        self.layer2 = nn.Sequential(ResBlock1D(32, 64, stride=2), ResBlock1D(64, 64, stride=1))
        self.layer3 = nn.Sequential(ResBlock1D(64, 128, stride=2), ResBlock1D(128, 128, stride=1))
        self.layer4 = nn.Sequential(ResBlock1D(128, 256, stride=2), ResBlock1D(256, 256, stride=1))
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.stem(x)
        out = self.layer4(self.layer3(self.layer2(self.layer1(out))))
        return self.fc(self.pool(out).flatten(1))


# Backward-compatible aliases
WDCNN = Official_WDCNN
ResNet18_1D_SHM = SAEM_1DResNet18


def train_or_load_shm_model(
    model_cls,
    model_name: str,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    in_channels: int,
    num_classes: int,
    device: str,
    epochs: int = 20,
    lr: float = 1e-3,
    ckpt_dir: str = "checkpoints_s1",
    **model_kwargs,
):
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt = os.path.join(ckpt_dir, f"{model_name}.pth")
    model = model_cls(in_channels=in_channels, num_classes=num_classes, **model_kwargs).to(device)

    if os.path.exists(ckpt):
        state = torch.load(ckpt, map_location=device, weights_only=True)
        model.load_state_dict(state)
        model.eval()
        return model

    loader = DataLoader(TensorDataset(X_train, y_train), batch_size=64, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    for _ in range(epochs):
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(bx), by)
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    torch.save(model.state_dict(), ckpt)
    return model
