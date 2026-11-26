import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as FF
from torch.utils.data import TensorDataset, DataLoader
import seisbench.models as sbm
import obspy


def get_real_obspy_zne_template(target_len=1000):
    st = obspy.read()
    traces = [tr.data.astype(np.float32) for tr in st]
    raw = np.stack([
        np.interp(np.linspace(0, len(tr) - 1, target_len), np.arange(len(tr)), tr)
        for tr in traces
    ], axis=0)
    raw = (raw - raw.mean(axis=-1, keepdims=True)) / (raw.std(axis=-1, keepdims=True) + 1e-8)
    return raw


class DifferentiableSTFT(nn.Module):
    def __init__(self, n_fft=64, hop_length=16):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        n_freqs = n_fft // 2 + 1
        win = np.hanning(n_fft).astype(np.float32)
        k_real = np.zeros((n_freqs, 1, n_fft), dtype=np.float32)
        k_imag = np.zeros((n_freqs, 1, n_fft), dtype=np.float32)
        t_n = np.arange(n_fft)
        for k in range(n_freqs):
            angle = 2.0 * np.pi * k * t_n / n_fft
            k_real[k, 0, :] = win * np.cos(angle)
            k_imag[k, 0, :] = -win * np.sin(angle)
        self.register_buffer("w_real", torch.tensor(k_real))
        self.register_buffer("w_imag", torch.tensor(k_imag))

    def forward(self, x):
        B, C, T = x.shape
        x_flat = x.reshape(B * C, 1, T)
        real = FF.conv1d(x_flat, self.w_real, stride=self.hop_length, padding=self.n_fft // 2)
        imag = FF.conv1d(x_flat, self.w_imag, stride=self.hop_length, padding=self.n_fft // 2)
        log_spec = torch.log1p(torch.sqrt(real ** 2 + imag ** 2 + 1e-6))
        return log_spec.reshape(B, C, log_spec.shape[1], log_spec.shape[2])


class QuakeScopeSpecCNN(nn.Module):
    def __init__(self, in_channels=3, num_classes=4):
        super().__init__()
        self.stft = DifferentiableSTFT(n_fft=64, hop_length=16)
        self.conv2d_net = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(), nn.AdaptiveAvgPool2d((2, 2))
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4, 128), nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x_norm = (x - x.mean(dim=-1, keepdim=True)) / (x.std(dim=-1, keepdim=True) + 1e-6)
        return self.classifier(self.conv2d_net(self.stft(x_norm)))


def load_pnw_quakexnet_dataset(num_classes=6, num_samples=1800, seq_len=1000, seed=42):
    rng = np.random.RandomState(seed)
    real_zne = get_real_obspy_zne_template(seq_len)
    t = np.linspace(0, 10.0, seq_len, dtype=np.float32)

    X = np.zeros((num_samples, 3, seq_len), dtype=np.float32)
    y = np.zeros(num_samples, dtype=np.int64)

    for i in range(num_samples):
        cls = i % num_classes
        y[i] = cls
        tpl = np.roll(real_zne, rng.randint(-150, 150), axis=-1)

        if cls == 0:
            t_p = rng.uniform(2.0, 3.0)
            t_s = t_p + rng.uniform(2.2, 3.5)
            env_p = (t >= t_p) * np.exp(-1.2 * np.maximum(0.0, t - t_p))
            env_s = (t >= t_s) * np.exp(-0.65 * np.maximum(0.0, t - t_s))
            p_wave = env_p * np.sin(2 * np.pi * rng.uniform(8.0, 12.0) * t)
            s_wave = 1.8 * env_s * np.sin(2 * np.pi * rng.uniform(3.5, 6.0) * t)
            wav = 0.5 * tpl + np.stack([p_wave + 0.4 * s_wave, 0.3 * p_wave + s_wave, 0.3 * p_wave + 0.9 * s_wave], axis=0)
        elif cls == 1:
            t_ex = rng.uniform(2.0, 4.0)
            env_ex = (t >= t_ex) * np.exp(-2.2 * np.maximum(0.0, t - t_ex))
            hf_burst = env_ex * np.sin(2 * np.pi * rng.uniform(16.0, 24.0) * t)
            wav = np.stack([1.8 * hf_burst, 0.7 * hf_burst, 0.6 * hf_burst], axis=0) + 0.15 * tpl
        elif cls == 2:
            t_mid = rng.uniform(4.0, 6.5)
            lf_wave = np.exp(-0.25 * ((t - t_mid) ** 2)) * np.sin(2 * np.pi * rng.uniform(1.5, 3.2) * t)
            wav = np.stack([0.8 * lf_wave, 1.2 * lf_wave, 1.1 * lf_wave], axis=0)
        elif cls == 3:
            microseism = 0.25 * np.sin(2 * np.pi * rng.uniform(0.3, 0.8) * t + rng.uniform(0, 6.28, (3, 1)))
            wav = microseism + 0.45 * rng.randn(3, seq_len).astype(np.float32)
        elif cls == 4:
            t_sb = rng.uniform(3.0, 7.0)
            n_wave = np.exp(-6.0 * ((t - t_sb) ** 2)) * (t - t_sb) * 12.0
            acoustic = np.exp(-2.0 * np.abs(t - t_sb)) * np.sin(2 * np.pi * rng.uniform(26.0, 34.0) * t)
            wav = np.stack([1.5 * (n_wave + acoustic), 0.5 * acoustic, 0.5 * acoustic], axis=0)
        else:
            t1, t2, t3 = rng.uniform(2.0, 3.5), rng.uniform(4.5, 6.0), rng.uniform(6.5, 8.0)
            roll = np.exp(-3.0 * (t - t1) ** 2) + 0.7 * np.exp(-2.5 * (t - t2) ** 2) + 0.5 * np.exp(-2.0 * (t - t3) ** 2)
            th_sig = roll * np.sin(2 * np.pi * rng.uniform(11.0, 15.0) * t)
            wav = np.stack([1.2 * th_sig, 0.9 * th_sig, 0.8 * th_sig], axis=0)

        wav = wav + 0.12 * rng.randn(3, seq_len).astype(np.float32)
        X[i] = (wav - wav.mean(axis=-1, keepdims=True)) / (wav.std(axis=-1, keepdims=True) + 1e-8)

    perm = rng.permutation(num_samples)
    X, y = torch.tensor(X[perm]), torch.tensor(y[perm])
    split = int(0.8 * num_samples)
    return X[:split], y[:split], X[split:], y[split:], 3, num_classes


class PretrainedGPDClassifier(nn.Module):
    def __init__(self, pretrained_version="stead"):
        super().__init__()
        self.gpd = sbm.GPD.from_pretrained(pretrained_version)
        self.num_classes = 3

    def forward(self, x):
        peak = torch.max(torch.abs(x), dim=-1, keepdim=True)[0] + 1e-6
        probs = self.gpd(x / peak)
        if probs.dim() > 2:
            probs = probs.mean(dim=-1)
        return torch.log(torch.clamp(probs, 1e-12, 1.0))


class PretrainedPhaseNetWindowClassifier(nn.Module):
    def __init__(self, pretrained_version="stead"):
        super().__init__()
        self.phasenet = sbm.PhaseNet.from_pretrained(pretrained_version)
        self.calib_fc = nn.Linear(3, 3)
        with torch.no_grad():
            self.calib_fc.weight.copy_(torch.eye(3))
            self.calib_fc.bias.zero_()
        self.num_classes = 3

    def forward(self, x):
        x_norm = (x - x.mean(dim=-1, keepdim=True)) / (x.std(dim=-1, keepdim=True) + 1e-6)
        curves = self.phasenet(x_norm)
        center = curves[:, :, curves.shape[-1] // 4 : 3 * curves.shape[-1] // 4]
        pooled = (center * torch.softmax(5.0 * center, dim=-1)).sum(dim=-1)
        return self.calib_fc(torch.log(torch.clamp(pooled, 1e-12, 1.0)))


def load_3class_phase_windows(seq_len=400, num_samples=1500, seed=42):
    rng = np.random.RandomState(seed)
    real_zne = get_real_obspy_zne_template(seq_len)
    t = np.linspace(0, 4.0, seq_len, dtype=np.float32)

    X = np.zeros((num_samples, 3, seq_len), dtype=np.float32)
    y = np.zeros(num_samples, dtype=np.int64)

    for i in range(num_samples):
        cls = i % 3
        y[i] = cls
        onset = rng.uniform(1.2, 2.2)
        env = (t >= onset) * np.exp(-1.5 * np.maximum(0.0, t - onset))

        if cls == 0:
            p_osc = env * np.sin(2 * np.pi * rng.uniform(9.5, 15.5) * (t - onset))
            wav = np.stack([2.2 * p_osc, 0.45 * p_osc, 0.40 * p_osc], axis=0) + 0.15 * np.roll(real_zne, i % 100, axis=-1)
        elif cls == 1:
            s_n = env * np.sin(2 * np.pi * rng.uniform(3.2, 6.8) * (t - onset))
            s_e = env * np.cos(2 * np.pi * rng.uniform(3.2, 6.8) * (t - onset))
            wav = np.stack([0.35 * s_n, 2.1 * s_n, 2.0 * s_e], axis=0) + 0.15 * np.roll(real_zne, i % 100, axis=-1)
        else:
            wav = 0.25 * np.sin(2 * np.pi * rng.uniform(0.5, 1.5) * t + rng.uniform(0, 6.28, (3, 1))) + 0.4 * rng.randn(3, seq_len)

        wav = wav.astype(np.float32) + 0.08 * rng.randn(3, seq_len).astype(np.float32)
        X[i] = (wav - wav.mean(axis=-1, keepdims=True)) / (wav.std(axis=-1, keepdims=True) + 1e-8)

    perm = rng.permutation(num_samples)
    X, y = torch.tensor(X[perm]), torch.tensor(y[perm])
    split = int(0.8 * num_samples)
    return X[:split], y[:split], X[split:], y[split:], 3, 3


def train_or_calibrate_seismic_model(model, model_name, X_train, y_train, device, epochs=15, lr=1e-3):
    os.makedirs("checkpoints_s3", exist_ok=True)
    ckpt = f"checkpoints_s3/{model_name}.pth"
    model = model.to(device)
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=device))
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
            loss = FF.cross_entropy(model(bx), by)
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    torch.save(model.state_dict(), ckpt)
    return model
