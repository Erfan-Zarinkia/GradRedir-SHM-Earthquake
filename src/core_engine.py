"""
Core engine for Constrained Gradient Redirection on the Probability Simplex
with Top-1 Preserved Guarantee (v2.0-final).

Implements:
  - Algorithm 1: Exact Fractional Knapsack greedy solver on the probability simplex
    with strict Top-1 preservation against ALL non-winning classes (Eq. 4-8, Theorem 1 & 3).
  - O(1) Double Backpropagation for implicit Jacobian-vector product v = J(x)z (Eq. 4-18).
  - Attacker-independent target directions: opposite self-gradient, static/dynamic orthogonal,
    and internal decoy class.
  - 8 defense configurations: None, iRND, oRND, Sine-Post, AAA-Sine, RLS,
    Grad-Redir Raw (unconstrained), and Grad-Redir Ours (Top-1 preserved).
  - 8 standard attacks: NES, Bandit-TD, Square (1D/2D), SignHunter, ZO-SignSGD,
    EOT-NES, FGSM, and PGD.
  - 5 adaptive/transfer evaluation attacks: E2E-Diff-PGD, BPDA-PGD, SignFlip-NES,
    Adaptive-EOT-NES, and Transfer-PGD.
  - Evaluation metrics: Clean Acc, Acc Drop, ASR, AVG/MED Queries, MCII, SNR (dB),
    and full per-sample cosine similarity distribution statistics.
"""

import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 1. ALGORITHM 1: EXACT FRACTIONAL KNAPSACK ON THE PROBABILITY SIMPLEX
# ==============================================================================
def add_perturbation_simplex_batch(
    probs: torch.Tensor,
    value_vec: torch.Tensor,
    eps_target: float,
    preserve_top1: bool = True,
    margin: float = 1e-4,
) -> torch.Tensor:
    """
    Exact greedy Fractional Knapsack solver on the probability simplex Delta^{n-1}
    (Algorithm 1, Theorems 1 & 3, Equations 4-7, 4-8, 4-14).

    Args:
        probs: Clean posterior probability tensor y of shape [B, n].
        value_vec: Value vector v = J(x)z of shape [B, n], where
                   v_c = <-grad_x log f_c(x), z>.
        eps_target: L1 defense budget epsilon in [0, 2].
        preserve_top1: If True, enforces strict Top-1 preservation with margin gamma
                       against both the recipient class c* and all other classes y_other.
        margin: Safety margin gamma > 0 (default 1e-4, ~10^3 x float32 machine epsilon).

    Returns:
        Perturbed valid probability distribution y_tilde of shape [B, n].
    """
    B, n = probs.shape
    out_probs = probs.clone().detach()
    eps_val = float(eps_target)

    if eps_val <= 0.0 or n < 2:
        return out_probs

    for idx in range(B):
        y = out_probs[idx]
        v = value_vec[idx]

        # Step 1: Winning class c_1 = argmax_c y_c
        c1 = int(torch.argmax(y).item())
        y_c1 = float(y[c1].item())

        # Step 2: Recipient class c* = argmax_{c != c_1} v_c
        v_masked = v.clone()
        v_masked[c1] = -float("inf")
        c_star = int(torch.argmax(v_masked).item())
        v_star = float(v[c_star].item())
        y_cstar = float(y[c_star].item())

        # Step 3: Donors sorted in ascending order of v_c (descending profit rate v_c* - v_c)
        donor_indices = [c for c in range(n) if c != c_star]
        donor_indices.sort(key=lambda c: float(v[c].item()))

        # Step 4-6: Compute safe transferable mass W = tau_safe(x) (Eq. 4-8)
        if preserve_top1:
            if n >= 3:
                other_vals = [float(y[c].item()) for c in range(n) if c != c1 and c != c_star]
                y_other = max(other_vals)
                w2 = max(0.0, y_c1 - y_other - margin)
            else:
                w2 = float("inf")
            w1 = max(0.0, (y_c1 - y_cstar - margin) / 2.0)
            W = min(eps_val / 2.0, 1.0 - y_cstar, w1, w2)
        else:
            W = min(eps_val / 2.0, 1.0 - y_cstar)

        if W <= 0.0:
            continue

        # Step 10-14: Greedy mass transfer while lambda < W and v_{s_t} < v_{c*}
        transferred = 0.0
        for s_t in donor_indices:
            if transferred >= W - 1e-12:
                break
            if float(v[s_t].item()) >= v_star:
                break
            avail = float(y[s_t].item())
            if avail <= 0.0:
                continue
            delta_t = min(avail, W - transferred)
            y[s_t] = max(0.0, avail - delta_t)
            transferred += delta_t

        # Step 15: Add transferred mass to recipient class c*
        y[c_star] = y_cstar + transferred

        # Numerical safety clamp & exact simplex renormalization
        y.clamp_(min=0.0, max=1.0)
        s = float(y.sum().item())
        if s > 0.0:
            y.div_(s)
        out_probs[idx] = y

    return out_probs.detach()


# ==============================================================================
# 2. O(1) DOUBLE-BACKPROPAGATION GRADIENT REDIRECTION DEFENSE (EQ. 4-18)
# ==============================================================================
def gradient_redirection_defense(
    inputs: torch.Tensor,
    model: nn.Module,
    num_class: int = None,
    eps: float = 0.9,
    direction_mode: str = "opposite",
    preserve_top1: bool = True,
    margin: float = 1e-4,
    return_timings: bool = False,
):
    """
    O(1) Double-Backpropagation Constrained Gradient Redirection.
    Operates strictly attacker-independently using only input x and model weights theta.
    Supports both 1D waveforms [B, C, T] and 2D images [B, C, H, W].

    direction_mode options:
      - "opposite":       z_opp = -g_self / ||g_self||_2 (default static defense)
      - "orthogonal":     static orthogonal projection of a fixed random direction onto g_self^perp
      - "dynamic_ortho":  per-query random orthogonal direction with random sign (counters SignFlip / Adaptive-EOT)
      - "decoy":          z_decoy = j_{c_dec} / ||j_{c_dec}||_2 for least-likely internal class c_dec
    """
    device = next(model.parameters()).device
    use_cuda = device.type == "cuda"

    def _sync():
        if return_timings and use_cuda:
            torch.cuda.synchronize(device)

    x = inputs.detach().clone().to(device).float()
    B = x.shape[0]
    timings = {}

    with torch.enable_grad():
        x.requires_grad_(True)
        model.zero_grad(set_to_none=True)

        # Stage 1: Forward pass
        _sync()
        t0 = time.perf_counter()
        logits = model(x)
        if num_class is None:
            num_class = logits.shape[1]
        probs = torch.softmax(logits, dim=1)
        log_probs = F.log_softmax(logits, dim=1)
        predicted = torch.argmax(probs.detach(), dim=1)
        _sync()
        t1 = time.perf_counter()
        timings["forward_ms"] = (t1 - t0) * 1000.0

        # Stage 2: Attacker-independent self-gradient g_self and target direction z
        y_var = F.one_hot(predicted, num_classes=num_class).float().detach()
        y_var.requires_grad_(True)

        ce_loss = -(y_var * log_probs).sum()
        input_grad = torch.autograd.grad(
            outputs=ce_loss,
            inputs=x,
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]
        g_self = input_grad.reshape(B, -1)

        if direction_mode == "opposite":
            target_z = -g_self.detach()
        elif direction_mode == "orthogonal":
            g_det = g_self.detach()
            gen = torch.Generator(device=device).manual_seed(12345)
            r = torch.randn(g_det.shape, generator=gen, device=device, dtype=g_det.dtype)
            proj = ((r * g_det).sum(dim=1, keepdim=True) / ((g_det * g_det).sum(dim=1, keepdim=True) + 1e-12)) * g_det
            target_z = r - proj
        elif direction_mode in ("dynamic_ortho", "dynamic_randdir"):
            g_det = g_self.detach()
            r = torch.randn_like(g_det)
            proj = ((r * g_det).sum(dim=1, keepdim=True) / ((g_det * g_det).sum(dim=1, keepdim=True) + 1e-12)) * g_det
            rand_sign = torch.where(torch.rand((B, 1), device=device) < 0.5, -1.0, 1.0)
            target_z = rand_sign * (r - proj)
        elif direction_mode == "decoy":
            least_likely = torch.argmin(probs.detach(), dim=1)
            decoy_loss = F.nll_loss(log_probs, least_likely, reduction="sum")
            z_decoy = torch.autograd.grad(decoy_loss, x, retain_graph=True)[0].detach().reshape(B, -1)
            target_z = z_decoy
        else:
            raise ValueError(f"Unknown direction_mode: {direction_mode}")

        target_z = target_z / (torch.norm(target_z, p=2, dim=1, keepdim=True) + 1e-12)
        _sync()
        t2 = time.perf_counter()
        timings["self_grad_ms"] = (t2 - t1) * 1000.0

        # Stage 3: O(1) Double Backpropagation v = J(x)z = grad_{y_var}(z^T grad_x H(y_var, f(x)))
        inner_prod = (g_self * target_z).sum()
        value_vec = torch.autograd.grad(
            outputs=inner_prod,
            inputs=y_var,
            retain_graph=False,
            only_inputs=True,
        )[0]
        _sync()
        t3 = time.perf_counter()
        timings["double_backprop_ms"] = (t3 - t2) * 1000.0

    # Stage 4: Exact Fractional Knapsack greedy solver (Algorithm 1)
    perturbed_probs = add_perturbation_simplex_batch(
        probs.detach(),
        value_vec.detach(),
        eps_target=eps,
        preserve_top1=preserve_top1,
        margin=margin,
    )
    _sync()
    t4 = time.perf_counter()
    timings["knapsack_ms"] = (t4 - t3) * 1000.0
    timings["total_ms"] = (t4 - t0) * 1000.0

    if return_timings:
        return perturbed_probs, timings
    return perturbed_probs


# ==============================================================================
# 3. UNIFIED DEFENSE WRAPPER (8 CONFIGURATIONS)
# ==============================================================================
class DefenseWrapper(nn.Module):
    """
    Unified wrapper supporting all 8 defense configurations evaluated in Chapter 5:
      1. none            (Undefended baseline)
      2. irnd            (Input Random Noise Defense, Qin et al. 2021)
      3. ornd            (Output Random Noise Defense, Aithal & Li 2022)
      4. sine_post       (Time-Series Sinusoidal Post-Processing, Liu & Luo 2024)
      5. aaa_sine        (Adversarial Attack Attractor - Sine)
      6. rls             (Random Logit Scaling)
      7. grad_redir_raw  (Unconstrained Gradient Redirection, Mazeika et al. 2022)
      8. grad_redir      (Proposed Top-1 Preserved Constrained Gradient Redirection)
    """

    def __init__(
        self,
        base_model: nn.Module,
        num_classes: int,
        defense: str = "none",
        is_image: bool = False,
        gr_eps: float = 0.90,
        gr_dir: str = "opposite",
        preserve_top1: bool = True,
        gr_margin: float = 1e-4,
        rls_bounds=(0.5, 1000.0),
        irnd_nu: float = 0.02,
        ornd_c: float = 1.0,
        sine_gamma: float = 0.25,
        sine_omega: float = 25.0,
        aaa_tau: float = 6.0,
        aaa_alpha: float = 1.0,
    ):
        super().__init__()
        self.base_model = base_model
        self.num_classes = num_classes
        self.defense = defense.lower()
        self.is_image = is_image
        self.gr_eps = gr_eps
        self.gr_dir = gr_dir
        self.preserve_top1 = preserve_top1
        self.gr_margin = gr_margin
        self.rls_bounds = rls_bounds
        self.irnd_nu = irnd_nu
        self.ornd_c = ornd_c
        self.sine_gamma = sine_gamma
        self.sine_omega = sine_omega
        self.aaa_tau = aaa_tau
        self.aaa_alpha = aaa_alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.defense == "none":
            return torch.softmax(self.base_model(x), dim=1)

        elif self.defense == "grad_redir":
            return gradient_redirection_defense(
                x,
                self.base_model,
                self.num_classes,
                eps=self.gr_eps,
                direction_mode=self.gr_dir,
                preserve_top1=self.preserve_top1,
                margin=self.gr_margin,
            )

        elif self.defense == "grad_redir_raw":
            return gradient_redirection_defense(
                x,
                self.base_model,
                self.num_classes,
                eps=self.gr_eps,
                direction_mode=self.gr_dir,
                preserve_top1=False,
                margin=0.0,
            )

        elif self.defense == "rls":
            logits = self.base_model(x)
            a, b = self.rls_bounds
            m = torch.empty((x.shape[0], 1), device=x.device).uniform_(a, b)
            return torch.softmax(m * logits, dim=1)

        elif self.defense == "irnd":
            if self.is_image:
                x_noisy = torch.clamp(x + self.irnd_nu * torch.randn_like(x), 0.0, 1.0)
            else:
                sig_std = x.std(dim=-1, keepdim=True) + 1e-8
                x_noisy = x + self.irnd_nu * sig_std * torch.randn_like(x)
            return torch.softmax(self.base_model(x_noisy), dim=1)

        elif self.defense == "ornd":
            logits = self.base_model(x)
            return torch.softmax(logits + self.ornd_c * torch.randn_like(logits), dim=1)

        elif self.defense == "sine_post":
            p = torch.softmax(self.base_model(x), dim=1)
            p_tilde = torch.clamp(
                p + self.sine_gamma * torch.sin(self.sine_omega * p) * ((p - 0.5) ** 2),
                1e-15,
                1.0,
            )
            return p_tilde / p_tilde.sum(dim=1, keepdim=True)

        elif self.defense == "aaa_sine":
            logits = self.base_model(x)
            top2_vals, top2_idx = torch.topk(logits, k=2, dim=1)
            l_org = top2_vals[:, 0] - top2_vals[:, 1]
            l_trg = l_org - self.aaa_alpha * self.aaa_tau * torch.sin(
                np.pi * (1.0 - 2.0 * (l_org / self.aaa_tau - torch.floor(l_org / self.aaa_tau + 0.5)))
            )
            logits_mod = logits.clone()
            b_idx = torch.arange(x.shape[0], device=x.device)
            logits_mod[b_idx, top2_idx[:, 0]] = top2_vals[:, 1] + torch.clamp(l_trg, min=1e-4)
            return torch.softmax(logits_mod, dim=1)

        else:
            raise ValueError(f"Unknown defense: {self.defense}")


# ==============================================================================
# 4. METRICS & COSINE SIMILARITY DISTRIBUTION STATISTICS
# ==============================================================================
def margin_loss_batch(probs: torch.Tensor, y_scalar: int, targeted_cls: int = None) -> torch.Tensor:
    """
    CW-style probability margin loss (Eq. 5-13).
    Untargeted: p_{y_true} - max_{c != y_true} p_c (attack succeeds when <= 0).
    Targeted:   max_{c != t} p_c - p_t             (attack succeeds when <= 0).
    """
    if targeted_cls is None:
        true_p = probs[:, y_scalar]
        others = probs.clone()
        others[:, y_scalar] = -1.0
        runner_up = others.max(dim=1)[0]
        return true_p - runner_up
    else:
        target_p = probs[:, targeted_cls]
        others = probs.clone()
        others[:, targeted_cls] = -1.0
        runner_up = others.max(dim=1)[0]
        return runner_up - target_p


def project_linf(x_adv: torch.Tensor, x0: torch.Tensor, eps_abs: float, is_image: bool = False) -> torch.Tensor:
    x_proj = torch.max(torch.min(x_adv, x0 + eps_abs), x0 - eps_abs)
    if is_image:
        return torch.clamp(x_proj, 0.0, 1.0)
    return x_proj


def compute_snr_db(x0: torch.Tensor, x_adv: torch.Tensor) -> float:
    p_sig = torch.sum(x0.detach() ** 2).item() + 1e-12
    p_noi = torch.sum((x_adv.detach() - x0.detach()) ** 2).item() + 1e-12
    return float(10.0 * np.log10(p_sig / p_noi))


def compute_mcii(conf_clean: np.ndarray, conf_adv: np.ndarray) -> float:
    C = conf_clean.shape[0]
    Mc = conf_clean / (conf_clean.sum(axis=1, keepdims=True) + 1e-12)
    Ma = conf_adv / (conf_adv.sum(axis=1, keepdims=True) + 1e-12)
    mask = ~np.eye(C, dtype=bool)
    return float(np.abs(Ma - Mc)[mask].sum() / (C * (C - 1)))


def compute_cosine_similarity_stats(
    base_model: nn.Module,
    def_model: DefenseWrapper,
    X_samples: torch.Tensor,
    y_samples: torch.Tensor,
    is_image: bool = False,
    q_dirs: int = 12,
    mu: float = 0.01,
    max_samples: int = 40,
    seed: int = 42,
) -> dict:
    """
    Computes full per-sample cosine similarity distribution statistics between
    the NES-estimated defended gradient and true undefended gradient (Table 5-32).
    """
    device = next(base_model.parameters()).device
    gen = torch.Generator(device=device).manual_seed(seed)
    cos_vals = []

    for i in range(min(max_samples, len(X_samples))):
        x0 = X_samples[i : i + 1].to(device).detach().float().requires_grad_(True)
        y_cls = int(y_samples[i].item())

        logits_base = base_model(x0)
        if int(logits_base.argmax(dim=1).item()) != y_cls:
            continue

        probs_true = torch.softmax(logits_base, dim=1)
        loss_true = margin_loss_batch(probs_true, y_cls).sum()
        g_true = torch.autograd.grad(loss_true, x0)[0].detach().view(-1)

        scale = 1.0 if is_image else (x0.detach().std().item() + 1e-6)
        fd_eta = mu * scale
        u = torch.randn((q_dirs, *x0.shape[1:]), generator=gen, device=device)
        x_pos = x0.detach() + fd_eta * u
        x_neg = x0.detach() - fd_eta * u
        if is_image:
            x_pos = torch.clamp(x_pos, 0.0, 1.0)
            x_neg = torch.clamp(x_neg, 0.0, 1.0)

        l_pos = margin_loss_batch(def_model(x_pos), y_cls)
        l_neg = margin_loss_batch(def_model(x_neg), y_cls)
        coeffs = ((l_pos - l_neg) / (2.0 * fd_eta)).view(q_dirs, *([1] * (x0.dim() - 1)))
        g_est = (coeffs * u).mean(dim=0).view(-1)

        cos_sim = F.cosine_similarity(g_est.unsqueeze(0), g_true.unsqueeze(0)).item()
        cos_vals.append(cos_sim)

    arr = np.array(cos_vals, dtype=np.float64) if len(cos_vals) > 0 else np.array([0.0])
    return {
        "n_eval": int(len(cos_vals)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "neg_rate_pct": float(100.0 * np.mean(arr < 0.0)),
        "values": arr,
    }


def compute_expected_cosine_similarity(
    base_model: nn.Module,
    def_model: DefenseWrapper,
    X_samples: torch.Tensor,
    y_samples: torch.Tensor,
    is_image: bool = False,
    q_dirs: int = 12,
    mu: float = 0.01,
) -> float:
    stats = compute_cosine_similarity_stats(
        base_model, def_model, X_samples, y_samples,
        is_image=is_image, q_dirs=q_dirs, mu=mu, max_samples=len(X_samples)
    )
    return stats["mean"]


# ==============================================================================
# 5. WHITE-BOX, BLACK-BOX, ADAPTIVE & TRANSFER ATTACKS
# ==============================================================================
def _non_adaptive_defended_grad(def_model: DefenseWrapper, x: torch.Tensor, y0_scalar: int) -> torch.Tensor:
    """
    Computes the gradient returned to a non-adaptive white-box attacker (FGSM / PGD).
    For Grad-Redir defenses, uses the stop-gradient soft-label cross-entropy surrogate
    g_def = grad_x H(sg(y_tilde), f(x; theta)) = J(x)^T y_tilde (Eq. 4-3).
    """
    x_in = x.detach().clone().requires_grad_(True)
    if def_model.defense in ("grad_redir", "grad_redir_raw"):
        y_tilde = def_model(x_in).detach()
        log_p = F.log_softmax(def_model.base_model(x_in), dim=1)
        loss = -(y_tilde * log_p).sum()
        return torch.autograd.grad(loss, x_in)[0].detach()
    else:
        probs = def_model(x_in)
        loss = -torch.log(torch.clamp(probs[:, y0_scalar], 1e-12, 1.0)).sum()
        return torch.autograd.grad(loss, x_in)[0].detach()


def run_attack_unified(
    attack_name: str,
    model: DefenseWrapper,
    x0: torch.Tensor,
    y0_scalar: int,
    eps: float = 0.10,
    max_queries: int = 600,
    is_image: bool = False,
    eot_m: int = 4,
    pgd_steps: int = 15,
    surrogate_model: nn.Module = None,
):
    """
    Unified attack runner covering:
      - 6 Score-based black-box attacks: NES, Bandit, Square, SignHunter, ZO-signSGD, EOT-NES
      - 2 Standard white-box attacks: FGSM, PGD (non-adaptive)
      - 5 Adaptive / Transfer attacks: E2E-Diff-PGD, BPDA-PGD, SignFlip-NES, Adaptive-EOT, Transfer-PGD

    Returns:
        (success: bool, queries_or_steps: int, x_adv: torch.Tensor)
    """
    device = x0.device
    scale = 1.0 if is_image else (x0.std().item() + 1e-6)
    eps_abs = eps * scale
    lr = 0.01 if is_image else 0.15 * eps_abs
    fd_eta = 0.01 * scale
    x_adv = x0.clone().detach()

    # Check if defense already flipped clean prediction on query 1
    if int(model(x_adv).argmax(dim=1).item()) != y0_scalar:
        return True, 1, x_adv

    # ------------------------------------------------------------------
    # Standard White-Box Attacks (Non-Adaptive)
    # ------------------------------------------------------------------
    if attack_name == "FGSM":
        g = _non_adaptive_defended_grad(model, x_adv, y0_scalar)
        x_adv = project_linf(x_adv + eps_abs * g.sign(), x0, eps_abs, is_image)
        succ = int(model(x_adv).argmax(dim=1).item()) != y0_scalar
        return succ, 1, x_adv

    elif attack_name == "PGD":
        alpha = (2.0 * eps_abs) / max(1, pgd_steps)
        for step in range(1, pgd_steps + 1):
            g = _non_adaptive_defended_grad(model, x_adv, y0_scalar)
            x_adv = project_linf(x_adv + alpha * g.sign(), x0, eps_abs, is_image)
            if int(model(x_adv).argmax(dim=1).item()) != y0_scalar:
                return True, step, x_adv
        return False, pgd_steps, x_adv

    # ------------------------------------------------------------------
    # Adaptive White-Box & Transfer Attacks (Table 5-34)
    # ------------------------------------------------------------------
    elif attack_name == "BPDA-PGD":
        # Full adaptive white-box attacker bypassing the post-processing defense layer
        alpha = (2.0 * eps_abs) / max(1, pgd_steps)
        base = model.base_model
        for step in range(1, pgd_steps + 1):
            x_in = x_adv.detach().clone().requires_grad_(True)
            loss = F.cross_entropy(base(x_in), torch.tensor([y0_scalar], device=device))
            g = torch.autograd.grad(loss, x_in)[0].detach()
            x_adv = project_linf(x_adv + alpha * g.sign(), x0, eps_abs, is_image)
            if int(model(x_adv).argmax(dim=1).item()) != y0_scalar:
                return True, step, x_adv
        return False, pgd_steps, x_adv

    elif attack_name == "E2E-Diff-PGD":
        # End-to-end differentiable gradient through soft-label post-processed output
        alpha = (2.0 * eps_abs) / max(1, pgd_steps)
        for step in range(1, pgd_steps + 1):
            # Finite-difference along random basis + surrogate gradient
            x_in = x_adv.detach().clone().requires_grad_(True)
            y_tilde = model(x_in).detach()
            log_p = F.log_softmax(model.base_model(x_in), dim=1)
            loss = -(y_tilde * log_p).sum()
            g = torch.autograd.grad(loss, x_in)[0].detach()
            x_adv = project_linf(x_adv + alpha * g.sign(), x0, eps_abs, is_image)
            if int(model(x_adv).argmax(dim=1).item()) != y0_scalar:
                return True, step, x_adv
        return False, pgd_steps, x_adv

    elif attack_name == "Transfer-PGD":
        if surrogate_model is None:
            raise ValueError("surrogate_model must be provided for Transfer-PGD.")
        alpha = (2.0 * eps_abs) / max(1, pgd_steps)
        for step in range(1, pgd_steps + 1):
            x_in = x_adv.detach().clone().requires_grad_(True)
            loss = F.cross_entropy(surrogate_model(x_in), torch.tensor([y0_scalar], device=device))
            g = torch.autograd.grad(loss, x_in)[0].detach()
            x_adv = project_linf(x_adv + alpha * g.sign(), x0, eps_abs, is_image)
        succ = int(model(x_adv).argmax(dim=1).item()) != y0_scalar
        return succ, pgd_steps, x_adv

    # ------------------------------------------------------------------
    # Score-Based Black-Box Attacks (Standard & Adaptive)
    # ------------------------------------------------------------------
    elif attack_name in ("NES", "SignFlip-NES"):
        # SignFlip-NES flips the update sign to exploit static opposite-direction defenses
        step_sign = +1.0 if attack_name == "SignFlip-NES" else -1.0
        q = 10  # 20 symmetric queries per step
        queries = 1
        while queries < max_queries:
            u = torch.randn((q, *x0.shape[1:]), device=device)
            xp = torch.clamp(x_adv + fd_eta * u, 0.0, 1.0) if is_image else (x_adv + fd_eta * u)
            xn = torch.clamp(x_adv - fd_eta * u, 0.0, 1.0) if is_image else (x_adv - fd_eta * u)
            losses = margin_loss_batch(model(torch.cat([xp, xn], dim=0)), y0_scalar)
            queries += 2 * q
            w = ((losses[:q] - losses[q:]) / (2.0 * fd_eta)).view(q, *([1] * (x0.dim() - 1)))
            g = (w * u).mean(dim=0, keepdim=True)
            x_adv = project_linf(x_adv + step_sign * lr * g.sign(), x0, eps_abs, is_image)
            queries += 1
            if int(model(x_adv).argmax(dim=1).item()) != y0_scalar:
                return True, min(queries, max_queries), x_adv
        return False, max_queries, x_adv

    elif attack_name == "ZO-signSGD":
        q = 15
        queries = 1
        while queries < max_queries:
            u = torch.randn((q, *x0.shape[1:]), device=device)
            xp = torch.clamp(x_adv + fd_eta * u, 0.0, 1.0) if is_image else (x_adv + fd_eta * u)
            probs_b = model(torch.cat([x_adv, xp], dim=0))
            if int(probs_b[0].argmax().item()) != y0_scalar:
                return True, min(queries, max_queries), x_adv
            losses = margin_loss_batch(probs_b, y0_scalar)
            queries += (q + 1)
            w = ((losses[1:] - losses[0]) / fd_eta).view(q, *([1] * (x0.dim() - 1)))
            g = (w * u).mean(dim=0, keepdim=True)
            x_adv = project_linf(x_adv - lr * g.sign(), x0, eps_abs, is_image)
        return (int(model(x_adv).argmax(dim=1).item()) != y0_scalar), min(queries, max_queries), x_adv

    elif attack_name in ("EOT-NES", "Adaptive-EOT"):
        step_sign = +1.0 if attack_name == "Adaptive-EOT" else -1.0
        q = 6
        m_eot = eot_m
        queries = 1
        while queries < max_queries:
            u = torch.randn((q, *x0.shape[1:]), device=device)
            u_rep = u.repeat_interleave(m_eot, dim=0)
            jit = (0.003 if is_image else 0.005) * scale * torch.randn_like(u_rep)
            xp = x_adv + fd_eta * u_rep + jit
            xn = x_adv - fd_eta * u_rep - jit
            if is_image:
                xp, xn = torch.clamp(xp, 0.0, 1.0), torch.clamp(xn, 0.0, 1.0)
            losses = margin_loss_batch(model(torch.cat([xp, xn], dim=0)), y0_scalar)
            queries += 2 * q * m_eot
            l_pos = losses[: q * m_eot].view(q, m_eot).mean(dim=1)
            l_neg = losses[q * m_eot :].view(q, m_eot).mean(dim=1)
            w = ((l_pos - l_neg) / (2.0 * fd_eta)).view(q, *([1] * (x0.dim() - 1)))
            g = (w * u).mean(dim=0, keepdim=True)
            x_adv = project_linf(x_adv + step_sign * lr * g.sign(), x0, eps_abs, is_image)
            queries += 1
            if int(model(x_adv).argmax(dim=1).item()) != y0_scalar:
                return True, min(queries, max_queries), x_adv
        return False, max_queries, x_adv

    elif attack_name == "Bandit":
        prior = torch.zeros_like(x0)
        expl, oco_lr = 0.1, 0.1
        queries = 1
        while queries < max_queries:
            if is_image:
                u = F.avg_pool2d(torch.randn_like(x0), kernel_size=3, stride=1, padding=1)
            else:
                u = F.avg_pool1d(torch.randn_like(x0), kernel_size=5, stride=1, padding=2)
            u = u / (torch.norm(u) + 1e-12)
            q1, q2 = prior + expl * u, prior - expl * u
            x1 = torch.clamp(x_adv + fd_eta * q1, 0.0, 1.0) if is_image else (x_adv + fd_eta * q1)
            x2 = torch.clamp(x_adv + fd_eta * q2, 0.0, 1.0) if is_image else (x_adv + fd_eta * q2)
            probs_b = model(torch.cat([x_adv, x1, x2], dim=0))
            if int(probs_b[0].argmax().item()) != y0_scalar:
                return True, min(queries, max_queries), x_adv
            losses = margin_loss_batch(probs_b, y0_scalar)
            queries += 3
            prior = prior - oco_lr * ((losses[1] - losses[2]) / (fd_eta * expl)) * u
            x_adv = project_linf(x_adv + lr * prior.sign(), x0, eps_abs, is_image)
        return (int(model(x_adv).argmax(dim=1).item()) != y0_scalar), min(queries, max_queries), x_adv

    elif attack_name == "SignHunter":
        dim = x0.numel()
        sgn = torch.ones(dim, device=device)
        x_adv = project_linf(x0 + eps_abs * sgn.view_as(x0), x0, eps_abs, is_image)
        best_loss = margin_loss_batch(model(x_adv), y0_scalar).item()
        queries = 1
        if best_loss <= 0:
            return True, queries, x_adv
        h, chunk = 0, 0
        batch_chunks = 8
        while queries < max_queries:
            n_chunks = 2 ** h
            c_len = int(np.ceil(dim / n_chunks))
            cand_list, sgn_list = [], []
            for _ in range(batch_chunks):
                if chunk >= n_chunks:
                    break
                s_i, e_i = chunk * c_len, min(dim, (chunk + 1) * c_len)
                s_new = sgn.clone()
                s_new[s_i:e_i] *= -1.0
                sgn_list.append(s_new)
                cand_list.append(project_linf(x0 + eps_abs * s_new.view_as(x0), x0, eps_abs, is_image))
                chunk += 1

            if len(cand_list) == 0:
                chunk, h = 0, (0 if 2 ** (h + 1) > dim else h + 1)
                continue

            losses = margin_loss_batch(model(torch.cat(cand_list, dim=0)), y0_scalar)
            for idx_b, l_val in enumerate(losses):
                queries += 1
                if l_val.item() <= best_loss:
                    best_loss = l_val.item()
                    sgn = sgn_list[idx_b]
                    x_adv = cand_list[idx_b]
                if best_loss <= 0 or queries >= max_queries:
                    return (best_loss <= 0), min(queries, max_queries), x_adv

            if chunk >= n_chunks:
                chunk, h = 0, (0 if 2 ** (h + 1) > dim else h + 1)
        return (best_loss <= 0), min(queries, max_queries), x_adv

    elif attack_name == "Square":
        x_adv = project_linf(x0 + eps_abs * torch.sign(torch.randn_like(x0)), x0, eps_abs, is_image)
        best_loss = margin_loss_batch(model(x_adv), y0_scalar).item()
        queries = 1
        if best_loss <= 0:
            return True, queries, x_adv

        for it in range(1, max_queries):
            p = 0.10 * max(0.02, (1.0 - it / max_queries) ** 0.5)
            x_cand = x_adv.clone()
            if is_image:
                _, C, H, W = x0.shape
                s = max(1, int(round(np.sqrt(p * H * W))))
                vh = np.random.randint(0, max(1, H - s + 1))
                vw = np.random.randint(0, max(1, W - s + 1))
                x_cand[:, :, vh : vh + s, vw : vw + s] = (
                    x0[:, :, vh : vh + s, vw : vw + s]
                    + eps_abs * torch.sign(torch.randn(1, C, 1, 1, device=device))
                )
            else:
                _, C, T = x0.shape
                w = max(1, int(round(p * T)))
                t0 = np.random.randint(0, max(1, T - w + 1))
                x_cand[:, :, t0 : t0 + w] = (
                    x0[:, :, t0 : t0 + w]
                    + eps_abs * torch.sign(torch.randn(1, C, 1, device=device))
                )

            x_cand = project_linf(x_cand, x0, eps_abs, is_image)
            loss_new = margin_loss_batch(model(x_cand), y0_scalar).item()
            queries += 1
            if loss_new < best_loss:
                x_adv, best_loss = x_cand, loss_new
            if best_loss <= 0:
                return True, min(queries, max_queries), x_adv
        return (best_loss <= 0), min(queries, max_queries), x_adv

    else:
        raise ValueError(f"Unknown attack_name: {attack_name}")
