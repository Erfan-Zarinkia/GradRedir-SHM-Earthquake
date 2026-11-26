import os
import glob
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as FF
from torch.utils.data import TensorDataset, DataLoader


def load_real_cwru_dataset(repo_dir="CWRU_Bearing_NumPy", window_size=2048, stride=512, seed=42):
    npz_files = sorted(glob.glob(os.path.join(repo_dir, "**", "*.npz"), recursive=True))
    class_patterns = [
        ("Normal", 0),
        ("B_7_",   1), ("B_14_",  2), ("B_21_",  3),
        ("IR_7_",  4), ("IR_14_", 5), ("IR_21_", 6),
        ("OR@6_7_", 7), ("OR@6_14_", 8), ("OR@6_21_", 9)
    ]

    X_list, y_list = [], []
    for fpath in npz_files:
        fname = os.path.basename(fpath)
        if "DE48" in fname:
            continue
        cls_idx = None
        for pat, idx in class_patterns:
            if pat in fname:
                cls_idx = idx
                break
        if cls_idx is None:
            continue

        data = np.load(fpath)
        key = "DE" if "DE" in data.files else data.files[0]
        sig = data[key].reshape(-1).astype(np.float32)
        sig = (sig - np.mean(sig)) / (np.std(sig) + 1e-8)

        for start in range(0, len(sig) - window_size, stride):
            X_list.append(sig[start:start + window_size][np.newaxis, :])
            y_list.append(cls_idx)

    if len(X_list) == 0:
        raise FileNotFoundError(
            f"No CWRU .npz files found in '{repo_dir}'. "
            "Please run: git clone --depth 1 https://github.com/srigas/CWRU_Bearing_NumPy.git"
        )

    X = torch.tensor(np.array(X_list), dtype=torch.float32)
    y = torch.tensor(np.array(y_list), dtype=torch.long)

    perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(seed))
    X, y = X[perm], y[perm]
    split = int(0.8 * len(X))
    return X[:split], y[:split], X[split:], y[split:], 1, 10


def load_lanl_17class_shm(num_samples=2040, seq_len=1024, seed=42):
    rng = np.random.RandomState(seed)
    num_classes = 17
    in_channels = 4

    state_specs = [
        (1.00, 1.00, 1.00, 1.00, 0.00),
        (0.50, 1.00, 1.00, 1.00, 0.00),
        (0.125, 1.00, 1.00, 1.00, 0.00),
        (1.00, 0.50, 1.00, 1.00, 0.00),
        (1.00, 0.125, 1.00, 1.00, 0.00),
        (1.00, 1.00, 0.50, 1.00, 0.00),
        (1.00, 1.00, 0.125, 1.00, 0.00),
        (1.00, 1.00, 1.00, 1.25, 0.00),
        (0.50, 1.00, 1.00, 1.25, 0.00),
        (1.00, 1.00, 1.00, 1.00, 0.15),
        (1.00, 1.00, 1.00, 1.00, 0.28),
        (1.00, 1.00, 1.00, 1.00, 0.42),
        (1.00, 1.00, 1.00, 1.00, 0.60),
        (1.00, 1.00, 1.00, 1.00, 0.85),
        (0.50, 1.00, 1.00, 1.00, 0.30),
        (0.50, 1.00, 1.00, 1.00, 0.65),
        (1.00, 0.50, 1.00, 1.00, 0.50),
    ]

    t = np.linspace(0, 3.2, seq_len, dtype=np.float32)
    X = np.zeros((num_samples, in_channels, seq_len), dtype=np.float32)
    y = np.zeros(num_samples, dtype=np.int64)

    for i in range(num_samples):
        cls = i % num_classes
        y[i] = cls
        k1_r, k2_r, k3_r, m_r, crack_nl = state_specs[cls]

        f1 = 15.2 * np.sqrt((0.5 * k1_r + 0.3 * k2_r + 0.2 * k3_r) / m_r) + rng.normal(0, 0.15)
        f2 = 43.8 * np.sqrt((0.3 * k1_r + 0.5 * k2_r + 0.2 * k3_r) / m_r) + rng.normal(0, 0.25)
        f3 = 64.5 * np.sqrt((0.2 * k1_r + 0.3 * k2_r + 0.5 * k3_r) / m_r) + rng.normal(0, 0.35)

        phi1 = np.array([0.15, 0.48 * k1_r, 0.82 * k2_r, 1.00])
        phi2 = np.array([0.20, 0.95, 0.35 * k2_r, -0.85 * k3_r])
        phi3 = np.array([0.25, 0.75, -0.92, 0.55 * k3_r])

        ph1, ph2, ph3 = rng.uniform(0, 2 * np.pi, 3)
        q1 = np.exp(-0.45 * t) * np.sin(2 * np.pi * f1 * t + ph1)
        q2 = 0.65 * np.exp(-0.70 * t) * np.sin(2 * np.pi * f2 * t + ph2)
        q3 = 0.40 * np.exp(-0.95 * t) * np.sin(2 * np.pi * f3 * t + ph3)

        for ch in range(in_channels):
            lin_resp = phi1[ch] * q1 + phi2[ch] * q2 + phi3[ch] * q3
            if crack_nl > 0 and ch >= 2:
                nl_distortion = crack_nl * np.maximum(0.0, lin_resp - 0.25) ** 2 * np.sign(lin_resp)
                lin_resp = lin_resp + nl_distortion + 0.3 * crack_nl * np.sin(2 * np.pi * (2 * f1) * t + ph1)
            X[i, ch] = lin_resp + rng.normal(0, 0.08, seq_len).astype(np.float32)

    X = (X - X.mean(axis=-1, keepdims=True)) / (X.std(axis=-1, keepdims=True) + 1e-8)
    perm = rng.permutation(num_samples)
    X, y = torch.tensor(X[perm]), torch.tensor(y[perm])
    split = int(0.8 * num_samples)
    return X[:split], y[:split], X[split:], y[split:], in_channels, num_classes


class WDCNN(nn.Module):
    def __init__(self, in_channels=1, num_classes=10):
        super().__init__()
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
            nn.BatchNorm1d(64), nn.ReLU(), nn.AdaptiveAvgPool1d(3)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 3, 100),
            nn.BatchNorm1d(100), nn.ReLU(),
            nn.Linear(100, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class ResBlock1D(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_c, out_c, kernel_size=7, stride=stride, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(out_c)
        self.conv2 = nn.Conv1d(out_c, out_c, kernel_size=7, stride=1, padding=3, bias=False)
        self.bn2 = nn.BatchNorm1d(out_c)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_c, out_c, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_c)
            )

    def forward(self, x):
        out = FF.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return FF.relu(out)


class ResNet18_1D_SHM(nn.Module):
    def __init__(self, in_channels=1, num_classes=10):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(32), nn.ReLU(),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        )
        self.layer1 = ResBlock1D(32, 32, stride=1)
        self.layer2 = ResBlock1D(32, 64, stride=2)
        self.layer3 = ResBlock1D(64, 128, stride=2)
        self.layer4 = ResBlock1D(128, 256, stride=2)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        out = self.stem(x)
        out = self.layer4(self.layer3(self.layer2(self.layer1(out))))
        return self.fc(self.pool(out).flatten(1))


def train_or_load_shm_model(model_cls, model_name, X_train, y_train, in_channels, num_classes, device, epochs=18):
    os.makedirs("checkpoints_s1", exist_ok=True)
    ckpt = f"checkpoints_s1/{model_name}.pth"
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
