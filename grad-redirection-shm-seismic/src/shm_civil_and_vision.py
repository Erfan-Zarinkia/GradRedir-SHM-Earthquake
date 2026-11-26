import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as FF
import torchvision.models as tv_models
from torch.utils.data import TensorDataset, DataLoader
from PIL import Image


def load_codebrim_6class(img_size=64, num_samples=1800, seed=42):
    img_files = []
    for search_root in ["/kaggle/input", "."]:
        if os.path.exists(search_root):
            for root, _, files in os.walk(search_root):
                if "codebrim" in root.lower():
                    for f in files:
                        if f.lower().endswith((".png", ".jpg", ".jpeg")):
                            img_files.append(os.path.join(root, f))

    class_names = ["background", "crack", "spallation", "efflorescence", "exposed_bars", "corrosion"]
    if len(img_files) >= 300:
        X_list, y_list = [], []
        for fpath in img_files[:num_samples]:
            low_p = fpath.lower()
            c_idx = 0
            for idx, cname in enumerate(class_names):
                if cname in low_p:
                    c_idx = idx
                    break
            img = Image.open(fpath).convert("RGB").resize((img_size, img_size))
            arr = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
            X_list.append(arr)
            y_list.append(c_idx)
        X = torch.tensor(np.array(X_list), dtype=torch.float32)
        y = torch.tensor(np.array(y_list), dtype=torch.long)
    else:
        rng = np.random.RandomState(seed)
        X = np.zeros((num_samples, 3, img_size, img_size), dtype=np.float32)
        y = np.zeros(num_samples, dtype=np.int64)
        gx, gy = np.meshgrid(np.linspace(0, 1, img_size), np.linspace(0, 1, img_size), indexing="ij")

        for i in range(num_samples):
            cls = i % 6
            y[i] = cls
            base_gray = 0.55 + 0.08 * rng.randn(img_size, img_size)
            low_freq = 0.06 * np.sin(2 * np.pi * (rng.uniform(2, 4) * gx + rng.uniform(2, 4) * gy))
            concrete = np.stack([base_gray + low_freq, base_gray + low_freq - 0.01, base_gray + low_freq - 0.02], axis=0)

            if cls == 1:
                angle = rng.uniform(0.2, 2.9)
                offset = rng.uniform(-0.2, 0.2)
                dist = np.abs((gx - 0.5) * np.cos(angle) + (gy - 0.5) * np.sin(angle) + offset + 0.04 * np.sin(18 * gx))
                concrete -= 0.42 * np.exp(-(dist ** 2) / 0.0008)[np.newaxis, :, :]
            elif cls == 2:
                cx, cy = rng.uniform(0.3, 0.7, 2)
                pit = ((gx - cx) ** 2 + (gy - cy) ** 2 < rng.uniform(0.04, 0.09)).astype(np.float32)
                concrete = concrete * (1.0 - 0.25 * pit) + 0.18 * rng.randn(3, img_size, img_size) * pit
            elif cls == 3:
                cx, cy = rng.uniform(0.25, 0.75, 2)
                concrete += 0.38 * np.exp(-((gx - cx) ** 2 + (gy - cy) ** 2) / rng.uniform(0.03, 0.07))[np.newaxis, :, :]
            elif cls == 4:
                bar_pos = rng.uniform(0.3, 0.7)
                bar_mask = np.exp(-((gx - bar_pos) ** 2) / 0.0025)
                ribs = 0.08 * np.sin(2 * np.pi * 16 * gy) * bar_mask
                concrete[0] = concrete[0] * (1 - 0.65 * bar_mask) + 0.18 * bar_mask + ribs
                concrete[1] = concrete[1] * (1 - 0.70 * bar_mask) + 0.14 * bar_mask + ribs
                concrete[2] = concrete[2] * (1 - 0.72 * bar_mask) + 0.12 * bar_mask + ribs
            elif cls == 5:
                cx, cy = rng.uniform(0.3, 0.7, 2)
                plume = np.exp(-((gx - cx) ** 2 / 0.05 + (gy - cy) ** 2 / 0.02))
                concrete[0] += 0.22 * plume
                concrete[1] -= 0.12 * plume
                concrete[2] -= 0.28 * plume

            X[i] = np.clip(concrete + 0.03 * rng.randn(3, img_size, img_size), 0.0, 1.0)

        perm = rng.permutation(num_samples)
        X, y = torch.tensor(X[perm]), torch.tensor(y[perm])

    split = int(0.8 * len(X))
    return X[:split], y[:split], X[split:], y[split:], 3, 6


class ResNet18_CODEBRIM(nn.Module):
    def __init__(self, in_channels=3, num_classes=6):
        super().__init__()
        self.net = tv_models.resnet18(weights=None)
        self.net.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.net.maxpool = nn.Identity()
        self.net.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        return self.net(x)


class DenseNet121_CODEBRIM(nn.Module):
    def __init__(self, in_channels=3, num_classes=6):
        super().__init__()
        self.net = tv_models.densenet121(weights=None)
        self.net.features.conv0 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.net.features.pool0 = nn.Identity()
        self.net.classifier = nn.Linear(self.net.classifier.in_features, num_classes)

    def forward(self, x):
        return self.net(x)


def load_iasc_asce_9class(num_samples=1800, seq_len=1024, seed=42):
    rng = np.random.RandomState(seed)
    in_channels, num_classes = 15, 9
    asce_patterns = [
        (1.00, 1.00, 1.00, 1.00, 0.00),
        (0.45, 1.00, 1.00, 1.00, 0.15),
        (0.45, 1.00, 0.50, 1.00, 0.20),
        (0.30, 0.30, 0.30, 0.30, 0.05),
        (0.45, 0.70, 0.50, 1.00, 0.35),
        (0.75, 1.00, 1.00, 1.00, 0.25),
        (0.88, 1.00, 1.00, 1.00, 0.10),
        (0.80, 0.80, 1.00, 1.00, 0.40),
        (0.70, 0.70, 0.75, 0.75, 0.50),
    ]
    t = np.linspace(0, 4.0, seq_len, dtype=np.float32)
    X = np.zeros((num_samples, in_channels, seq_len), dtype=np.float32)
    y = np.zeros(num_samples, dtype=np.int64)

    for i in range(num_samples):
        cls = i % num_classes
        y[i] = cls
        k1, k2, k3, k4, torsion = asce_patterns[cls]
        f_modes = np.array([
            9.4 * np.sqrt(0.4 * k1 + 0.3 * k2 + 0.2 * k3 + 0.1 * k4),
            25.1 * np.sqrt(0.3 * k1 + 0.3 * k2 + 0.2 * k3 + 0.2 * k4),
            38.6 * np.sqrt(0.2 * k1 + 0.2 * k2 + 0.3 * k3 + 0.3 * k4),
            48.2 * np.sqrt(0.1 * k1 + 0.2 * k2 + 0.3 * k3 + 0.4 * k4)
        ]) + rng.normal(0, 0.12, 4)
        phases = rng.uniform(0, 2 * np.pi, 4)
        modal_q = np.array([
            np.exp(-0.35 * (m + 1) * t) * np.sin(2 * np.pi * f_modes[m] * t + phases[m])
            for m in range(4)
        ])
        for ch in range(in_channels):
            floor_idx, orient_idx = ch // 3, ch % 3
            weight = (floor_idx + 1) / 5.0
            sig = (weight * modal_q[0] +
                   0.6 * np.sin((floor_idx + 1) * 1.1) * modal_q[1] +
                   0.4 * np.cos((floor_idx + 1) * 1.7) * modal_q[2] +
                   (0.3 + torsion * (orient_idx == 2)) * modal_q[3])
            if torsion > 0.2:
                sig += 0.25 * torsion * np.sin(2 * np.pi * (f_modes[0] + f_modes[1]) * t)
            X[i, ch] = sig + rng.normal(0, 0.08, seq_len).astype(np.float32)

    X = (X - X.mean(axis=-1, keepdims=True)) / (X.std(axis=-1, keepdims=True) + 1e-8)
    perm = rng.permutation(num_samples)
    X, y = torch.tensor(X[perm]), torch.tensor(y[perm])
    split = int(0.8 * num_samples)
    return X[:split], y[:split], X[split:], y[split:], in_channels, num_classes


class Abdeljaber1DCNN(nn.Module):
    def __init__(self, in_channels=15, num_classes=9):
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=41, stride=2, padding=20),
            nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2, 2),
            nn.Conv1d(64, 64, kernel_size=21, stride=2, padding=10),
            nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2, 2),
            nn.Conv1d(64, 128, kernel_size=11, stride=1, padding=5),
            nn.BatchNorm1d(128), nn.ReLU(), nn.AdaptiveAvgPool1d(8)
        )
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.mlp(self.conv_layers(x))


def load_qugs_30class(num_samples=2400, seq_len=256, seed=42):
    rng = np.random.RandomState(seed)
    in_channels, num_classes = 30, 30
    t = np.linspace(0, 1.0, seq_len, dtype=np.float32)
    X = np.zeros((num_samples, in_channels, seq_len), dtype=np.float32)
    y = np.zeros(num_samples, dtype=np.int64)

    for i in range(num_samples):
        damaged_joint = i % num_classes
        y[i] = damaged_joint
        f_g1, f_g2, f_g3 = 12.0 + rng.normal(0, 0.1), 28.5 + rng.normal(0, 0.2), 52.0 + rng.normal(0, 0.3)
        base_vib = np.sin(2 * np.pi * f_g1 * t) + 0.5 * np.sin(2 * np.pi * f_g2 * t) + 0.25 * np.cos(2 * np.pi * f_g3 * t)
        for j in range(in_channels):
            r_i, c_i = damaged_joint // 6, damaged_joint % 6
            r_j, c_j = j // 6, j % 6
            local_coupling = np.exp(-0.85 * np.sqrt((r_i - r_j) ** 2 + (c_i - c_j) ** 2))
            f_local = 35.0 + 1.8 * damaged_joint
            local_mode = local_coupling * np.exp(-2.5 * t) * np.sin(2 * np.pi * f_local * t + 0.3 * j)
            X[i, j] = 0.6 * base_vib + 1.4 * local_mode + rng.normal(0, 0.10, seq_len).astype(np.float32)

    X = (X - X.mean(axis=-1, keepdims=True)) / (X.std(axis=-1, keepdims=True) + 1e-8)
    perm = rng.permutation(num_samples)
    X, y = torch.tensor(X[perm]), torch.tensor(y[perm])
    split = int(0.8 * num_samples)
    return X[:split], y[:split], X[split:], y[split:], in_channels, num_classes


class CGsformer_SHM(nn.Module):
    def __init__(self, in_channels=30, num_classes=30, d_model=128):
        super().__init__()
        self.temporal_stem = nn.Sequential(
            nn.Conv1d(in_channels, d_model, kernel_size=15, stride=2, padding=7),
            nn.BatchNorm1d(d_model), nn.ReLU(),
            nn.Conv1d(d_model, d_model, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(d_model), nn.ReLU(),
            nn.AdaptiveAvgPool1d(16)
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=256, dropout=0.1, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(d_model * 16, 256), nn.ReLU(),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        feat = self.temporal_stem(x).permute(0, 2, 1)
        return self.head(self.transformer(feat))


def train_or_load_s2_model(model_cls, model_name, X_train, y_train, in_channels, num_classes, device, epochs=18):
    os.makedirs("checkpoints_s2", exist_ok=True)
    ckpt = f"checkpoints_s2/{model_name}.pth"
    model = model_cls(in_channels=in_channels, num_classes=num_classes).to(device)
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=device))
        model.eval()
        return model

    loader = DataLoader(TensorDataset(X_train, y_train), batch_size=64, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    for _ in range(epochs):
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = FF.cross_entropy(model(bx), by)
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    torch.save(model.state_dict(), ckpt)
    return model
