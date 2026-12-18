"""
Domain 3 (Visual Bridge Inspection: CODEBRIM) & Domain 4 (UCR/UEA Sensor & Seismic Archive).

Implements:
  - CODEBRIM 6-class concrete defect RGB dataset loader (720 balanced 64x64 images: 576 train / 144 test)
  - ResNet18_CODEBRIM & DenseNet121_CODEBRIM (Section 5.1.3)
  - UCR/UEA standard dataset loader via `aeon` for:
      * NATOPS (C=24, L=51, n=6)
      * UWaveGestureLibraryAll (C=1, L=945, n=8)
      * CricketX (C=1, L=300, n=12)
      * Earthquakes (C=1, L=512, n=2)
  - Karim1DFCN (Karim et al. 2020) & Abdeljaber1DCNN (Abdeljaber et al. 2017)
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from PIL import Image

try:
    import torchvision.models as tv_models
except ImportError:
    tv_models = None


# ==============================================================================
# 1. CODEBRIM 6-CLASS CONCRETE BRIDGE DEFECTS (DOMAIN 3)
# ==============================================================================
CODEBRIM_CLASSES = [
    "background",
    "crack",
    "spallation",
    "efflorescence",
    "exposed_bars",
    "corrosion",
]


def load_codebrim_6class(
    data_roots=("/kaggle/input", ".", "codebrim"),
    img_size: int = 64,
    per_class: int = 120,
    seed: int = 42,
):
    """
    Loads real 6-class CODEBRIM bridge inspection patches (balanced 120/class = 720 images:
    576 train / 144 test, 3x64x64 RGB) from local/Kaggle Zenodo directory.
    """
    rng = np.random.RandomState(seed)
    class_files = {i: [] for i in range(6)}

    for search_root in data_roots:
        if not os.path.exists(search_root):
            continue
        for root, _, files in os.walk(search_root):
            if "codebrim" not in root.lower():
                continue
            for f in sorted(files):
                if not f.lower().endswith((".png", ".jpg", ".jpeg")):
                    continue
                fpath = os.path.join(root, f)
                low_p = fpath.lower()
                for idx, cname in enumerate(CODEBRIM_CLASSES):
                    if cname in low_p:
                        class_files[idx].append(fpath)
                        break

    total_found = sum(len(v) for v in class_files.values())
    if total_found < 60:
        raise FileNotFoundError(
            "Real CODEBRIM dataset images were not found in data_roots. "
            "Download from CERN Zenodo (https://zenodo.org/records/2620293) into ./codebrim/."
        )

    X_tr, y_tr, X_te, y_te = [], [], [], []
    for cls_idx in range(6):
        files = class_files[cls_idx]
        rng.shuffle(files)
        selected = files[:per_class]
        n_tr = int(0.8 * len(selected))
        for j, fpath in enumerate(selected):
            img = Image.open(fpath).convert("RGB").resize((img_size, img_size))
            arr = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
            if j < n_tr:
                X_tr.append(arr); y_tr.append(cls_idx)
            else:
                X_te.append(arr); y_te.append(cls_idx)

    p_tr = rng.permutation(len(X_tr))
    p_te = rng.permutation(len(X_te))
    Xtr = torch.tensor(np.array(X_tr, dtype=np.float32)[p_tr])
    ytr = torch.tensor(np.array(y_tr, dtype=np.int64)[p_tr])
    Xte = torch.tensor(np.array(X_te, dtype=np.float32)[p_te])
    yte = torch.tensor(np.array(y_te, dtype=np.int64)[p_te])
    return Xtr, ytr, Xte, yte, 3, 6


class ResNet18_CODEBRIM(nn.Module):
    def __init__(self, in_channels: int = 3, num_classes: int = 6, pretrained: bool = True):
        super().__init__()
        if tv_models is None:
            raise ImportError("torchvision is required for ResNet18_CODEBRIM.")
        weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
        try:
            self.net = tv_models.resnet18(weights=weights)
        except Exception:
            self.net = tv_models.resnet18(weights=None)
        if in_channels != 3:
            self.net.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.net.fc = nn.Linear(self.net.fc.in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DenseNet121_CODEBRIM(nn.Module):
    def __init__(self, in_channels: int = 3, num_classes: int = 6, pretrained: bool = True):
        super().__init__()
        if tv_models is None:
            raise ImportError("torchvision is required for DenseNet121_CODEBRIM.")
        weights = tv_models.DenseNet121_Weights.DEFAULT if pretrained else None
        try:
            self.net = tv_models.densenet121(weights=weights)
        except Exception:
            self.net = tv_models.densenet121(weights=None)
        if in_channels != 3:
            self.net.features.conv0 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.net.classifier = nn.Linear(self.net.classifier.in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ==============================================================================
# 2. UCR/UEA TIME-SERIES ARCHIVE (DOMAIN 4: NATOPS, UWave, CricketX, Earthquakes)
# ==============================================================================
def load_ucr_dataset(dataset_name: str):
    """
    Loads official train/test splits from the UCR/UEA Archive via `aeon`:
      - "NATOPS"                  -> C=24, L=51,  n=6
      - "UWaveGestureLibraryAll"  -> C=1,  L=945, n=8
      - "CricketX"                -> C=1,  L=300, n=12
      - "Earthquakes"             -> C=1,  L=512, n=2

    Applies train-only Z-score standardization per channel.
    """
    try:
        from aeon.datasets import load_classification
    except ImportError as exc:
        raise ImportError(
            "The `aeon` package is required to load UCR/UEA datasets. "
            "Install with: pip install aeon"
        ) from exc

    X_tr, y_tr_raw = load_classification(dataset_name, split="train")
    X_te, y_te_raw = load_classification(dataset_name, split="test")

    X_tr = np.asarray(X_tr, dtype=np.float32)
    X_te = np.asarray(X_te, dtype=np.float32)
    if X_tr.ndim == 2:
        X_tr = X_tr[:, np.newaxis, :]
        X_te = X_te[:, np.newaxis, :]

    # Train-only per-channel standardization
    mu = X_tr.mean(axis=(0, 2), keepdims=True)
    sd = X_tr.std(axis=(0, 2), keepdims=True) + 1e-8
    X_tr = (X_tr - mu) / sd
    X_te = (X_te - mu) / sd

    classes = sorted(set(y_tr_raw.tolist()))
    label_map = {c: i for i, c in enumerate(classes)}
    y_tr = np.array([label_map[c] for c in y_tr_raw], dtype=np.int64)
    y_te = np.array([label_map[c] for c in y_te_raw], dtype=np.int64)

    return (
        torch.tensor(X_tr, dtype=torch.float32),
        torch.tensor(y_tr, dtype=torch.long),
        torch.tensor(X_te, dtype=torch.float32),
        torch.tensor(y_te, dtype=torch.long),
        int(X_tr.shape[1]),
        int(len(classes)),
    )


class Karim1DFCN(nn.Module):
    """
    1D Fully Convolutional Network (Karim et al., IEEE TPAMI 2020) used for
    NATOPS (n=6), CricketX (n=12), and Earthquakes (n=2).
    """

    def __init__(self, in_channels: int = 1, num_classes: int = 6):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv1d(in_channels, 128, kernel_size=8, padding=4),
            nn.BatchNorm1d(128),
            nn.ReLU(),
        )
        self.block2 = nn.Sequential(
            nn.Conv1d(128, 256, kernel_size=5, padding=2),
            nn.BatchNorm1d(256),
            nn.ReLU(),
        )
        self.block3 = nn.Sequential(
            nn.Conv1d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
        )
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.block3(self.block2(self.block1(x)))
        gap = h.mean(dim=-1)
        return self.fc(gap)


class Abdeljaber1DCNN(nn.Module):
    """
    1D Convolutional Neural Network (Abdeljaber et al., JSV 2017) used for
    UWaveGestureLibraryAll (n=8) and multi-channel structural vibration benchmarks.
    """

    def __init__(self, in_channels: int = 1, num_classes: int = 8):
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=41, stride=2, padding=20),
            nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2, 2),
            nn.Conv1d(64, 64, kernel_size=21, stride=2, padding=10),
            nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2, 2),
            nn.Conv1d(64, 128, kernel_size=11, stride=1, padding=5),
            nn.BatchNorm1d(128), nn.ReLU(), nn.AdaptiveAvgPool1d(8),
        )
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.conv_layers(x))


def train_or_load_s2_model(
    model_cls,
    model_name: str,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    in_channels: int,
    num_classes: int,
    device: str,
    epochs: int = 25,
    lr: float = 1e-3,
    ckpt_dir: str = "checkpoints_s2",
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

    loader = DataLoader(TensorDataset(X_train, y_train), batch_size=32, shuffle=True)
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
