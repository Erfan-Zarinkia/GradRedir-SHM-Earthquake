import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as FF


# ==============================================================================
# 1. GREEDY SIMPLEX PERTURBATION + O(1) DOUBLE BACKPROPAGATION
# ==============================================================================
def add_perturbation_simplex_batch(teacher_pred, grad_pred_inner_prod, eps_target, preserve_top1=True, margin=1e-4):
    """
    Greedy Fractional Knapsack on the probability simplex under L1 budget.
    Guarantees strict Top-1 class preservation (0.00% Clean Accuracy Drop) when preserve_top1=True.
    """
    B, num_class = teacher_pred.shape
    out_probs = teacher_pred.clone().detach()

    for idx in range(B):
        c = torch.argsort(grad_pred_inner_prod[idx])  # c[0] maximizes inner product with target z
        recipient_cls = c[0].item()
        take_pointer = num_class - 1

        tmp = out_probs[idx]
        top1_cls = torch.argmax(tmp).item()
        top1_prob = tmp[top1_cls].item()

        can_give = min(1.0 - tmp[recipient_cls].item(), float(eps_target) / 2.0)

        if preserve_top1 and recipient_cls != top1_cls:
            max_safe = max(0.0, (top1_prob - tmp[recipient_cls].item() - margin) / 2.0)
            can_give = min(can_give, max_safe)

        found_to_give = 0.0
        while found_to_give < can_give and take_pointer > 0:
            donor_cls = c[take_pointer].item()
            found_here = tmp[donor_cls].item()

            if preserve_top1 and donor_cls == top1_cls:
                others = tmp.clone()
                others[top1_cls] = -1.0
                runner_up = torch.max(others).item()
                found_here = max(0.0, top1_prob - runner_up - margin)

            if found_here > 0.0:
                give = min(found_here, can_give - found_to_give)
                tmp[donor_cls] -= give
                found_to_give += give

            take_pointer -= 1
            if abs(found_to_give - can_give) < 1e-9:
                break

        tmp[recipient_cls] += found_to_give
        tmp = torch.clamp(tmp, 1e-15, 1.0)
        out_probs[idx] = tmp / tmp.sum()

    return out_probs.detach()


def gradient_redirection_defense(inputs, model, num_class=None, eps=0.9,
                                 direction_mode="opposite", preserve_top1=True):
    """
    O(1) Double-Backpropagation Gradient Redirection.
    Supports both 1D waveforms [B, C, T] and 2D images [B, C, H, W].
    """
    device = next(model.parameters()).device
    x = inputs.detach().clone().to(device).float()
    B = x.shape[0]

    with torch.enable_grad():
        x.requires_grad_(True)
        model.zero_grad()

        logits = model(x)
        if num_class is None:
            num_class = logits.shape[1]

        probs = torch.softmax(logits, dim=1)
        _, predicted = torch.max(logits.data, 1)

        one_hot_output = torch.eye(num_class, device=device)[predicted].detach()
        one_hot_output.requires_grad_(True)

        log_probs = FF.log_softmax(logits, dim=1)

        if direction_mode == "decoy":
            least_likely = torch.argmin(logits.data, 1)
            decoy_loss = FF.cross_entropy(logits, least_likely, reduction="sum")
            z_decoy = torch.autograd.grad(decoy_loss, x, retain_graph=True)[0].detach().reshape(B, -1)

        loss = -(one_hot_output * log_probs).sum()
        input_grad = torch.autograd.grad(
            outputs=loss, inputs=x, create_graph=True, retain_graph=True, only_inputs=True
        )[0]
        g_flat = input_grad.reshape(B, -1)

        if direction_mode == "opposite":
            target_z = -g_flat.detach()
        elif direction_mode == "orthogonal":
            g_det = g_flat.detach()
            r = torch.randn_like(g_det)
            proj = ((r * g_det).sum(dim=1, keepdim=True) / ((g_det * g_det).sum(dim=1, keepdim=True) + 1e-12)) * g_det
            target_z = r - proj
        elif direction_mode == "decoy":
            target_z = z_decoy
        else:
            target_z = -g_flat.detach()

        target_z = target_z / (torch.norm(target_z, p=2, dim=1, keepdim=True) + 1e-12)
        inner_prod = (g_flat * target_z).sum()

        grad_wr_pred = torch.autograd.grad(
            outputs=inner_prod, inputs=one_hot_output, retain_graph=False, only_inputs=True
        )[0]

    perturbed_probs = add_perturbation_simplex_batch(
        probs.detach(), grad_wr_pred.detach(), eps_target=eps, preserve_top1=preserve_top1
    )
    return perturbed_probs


# ==============================================================================
# 2. UNIFIED DEFENSE WRAPPER (Grad-Redir + 5 SOTA Literature Defenses)
# ==============================================================================
class DefenseWrapper(nn.Module):
    def __init__(self, base_model, num_classes, defense="none", is_image=False,
                 gr_eps=0.9, gr_dir="opposite", preserve_top1=True,
                 rls_bounds=(0.5, 1000.0), irnd_nu=0.03, ornd_c=1.0,
                 sine_gamma=0.25, sine_omega=25.0, aaa_tau=6.0, aaa_alpha=1.0):
        super().__init__()
        self.base_model = base_model
        self.num_classes = num_classes
        self.defense = defense.lower()
        self.is_image = is_image
        self.gr_eps = gr_eps
        self.gr_dir = gr_dir
        self.preserve_top1 = preserve_top1
        self.rls_bounds = rls_bounds
        self.irnd_nu = irnd_nu
        self.ornd_c = ornd_c
        self.sine_gamma = sine_gamma
        self.sine_omega = sine_omega
        self.aaa_tau = aaa_tau
        self.aaa_alpha = aaa_alpha

    def forward(self, x):
        if self.defense == "none":
            return torch.softmax(self.base_model(x), dim=1)

        elif self.defense == "grad_redir":
            return gradient_redirection_defense(
                x, self.base_model, self.num_classes,
                eps=self.gr_eps, direction_mode=self.gr_dir, preserve_top1=self.preserve_top1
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
            p_tilde = torch.clamp(p + self.sine_gamma * torch.sin(self.sine_omega * p) * ((p - 0.5) ** 2), 1e-15, 1.0)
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
# 3. METRICS & BATCHED BLACK-BOX ATTACKS (1D Waveforms & 2D Images)
# ==============================================================================
def margin_loss_batch(probs, y_scalar):
    true_p = probs[:, y_scalar]
    others = probs.clone()
    others[:, y_scalar] = -1.0
    runner_up = others.max(dim=1)[0]
    return true_p - runner_up


def project_linf(x_adv, x0, eps_abs, is_image=False):
    x_proj = torch.max(torch.min(x_adv, x0 + eps_abs), x0 - eps_abs)
    if is_image:
        return torch.clamp(x_proj, 0.0, 1.0)
    return x_proj


def compute_snr_db(x0, x_adv):
    p_sig = torch.sum(x0 ** 2).item() + 1e-12
    p_noi = torch.sum((x_adv - x0) ** 2).item() + 1e-12
    return 10.0 * np.log10(p_sig / p_noi)


def compute_mcii(conf_clean, conf_adv):
    C = conf_clean.shape[0]
    Mc = conf_clean / (conf_clean.sum(axis=1, keepdims=True) + 1e-12)
    Ma = conf_adv / (conf_adv.sum(axis=1, keepdims=True) + 1e-12)
    mask = ~np.eye(C, dtype=bool)
    return float(np.abs(Ma - Mc)[mask].sum() / (C * (C - 1)))


def compute_expected_cosine_similarity(base_model, def_model, X_samples, y_samples, is_image=False, q_dirs=20):
    device = next(base_model.parameters()).device
    cos_vals = []
    for i in range(min(25, len(X_samples))):
        x0 = X_samples[i:i+1].to(device).detach().requires_grad_(True)
        y_cls = y_samples[i].item()
        if base_model(x0).argmax(dim=1).item() != y_cls:
            continue

        probs_true = torch.softmax(base_model(x0), dim=1)
        loss_true = margin_loss_batch(probs_true, y_cls).sum()
        g_true = torch.autograd.grad(loss_true, x0)[0].detach().view(-1)

        scale = 1.0 if is_image else (x0.detach().std().item() + 1e-6)
        fd_eta = 0.01 * scale if is_image else 0.05 * scale
        u = torch.randn((q_dirs, *x0.shape[1:]), device=device)
        x_pos = x0.detach() + fd_eta * u
        x_neg = x0.detach() - fd_eta * u
        if is_image:
            x_pos = torch.clamp(x_pos, 0.0, 1.0)
            x_neg = torch.clamp(x_neg, 0.0, 1.0)

        l_pos = margin_loss_batch(def_model(x_pos), y_cls)
        l_neg = margin_loss_batch(def_model(x_neg), y_cls)
        coeffs = ((l_pos - l_neg) / (2.0 * fd_eta)).view(q_dirs, *([1] * (x0.dim() - 1)))
        g_est = (coeffs * u).mean(dim=0).view(-1)

        cos_sim = FF.cosine_similarity(g_est.unsqueeze(0), g_true.unsqueeze(0)).item()
        cos_vals.append(cos_sim)

    return float(np.mean(cos_vals)) if len(cos_vals) > 0 else 0.0


def run_attack_unified(attack_name, model, x0, y0_scalar, eps=0.12, max_queries=800, is_image=False, eot_m=4):
    device = x0.device
    scale = 1.0 if is_image else (x0.std().item() + 1e-6)
    eps_abs = eps * scale
    lr = (0.01 if is_image else 0.15 * eps_abs)
    fd_eta = (0.005 if is_image else 0.05 * scale)
    x_adv = x0.clone()

    if attack_name == "NES":
        q = 15
        queries = 0
        while queries < max_queries:
            if model(x_adv).argmax(dim=1).item() != y0_scalar:
                return True, max(1, queries), x_adv
            queries += 1
            u = torch.randn((q, *x0.shape[1:]), device=device)
            xp = torch.clamp(x_adv + fd_eta * u, 0.0, 1.0) if is_image else (x_adv + fd_eta * u)
            xn = torch.clamp(x_adv - fd_eta * u, 0.0, 1.0) if is_image else (x_adv - fd_eta * u)
            losses = margin_loss_batch(model(torch.cat([xp, xn], dim=0)), y0_scalar)
            queries += 2 * q
            w = ((losses[:q] - losses[q:]) / (2.0 * fd_eta)).view(q, *([1] * (x0.dim() - 1)))
            g = (w * u).mean(dim=0, keepdim=True)
            x_adv = project_linf(x_adv - lr * g.sign(), x0, eps_abs, is_image)
        return (model(x_adv).argmax(dim=1).item() != y0_scalar), queries, x_adv

    elif attack_name == "ZO-signSGD":
        q = 15
        queries = 0
        while queries < max_queries:
            u = torch.randn((q, *x0.shape[1:]), device=device)
            xp = torch.clamp(x_adv + fd_eta * u, 0.0, 1.0) if is_image else (x_adv + fd_eta * u)
            probs_b = model(torch.cat([x_adv, xp], dim=0))
            if probs_b[0].argmax().item() != y0_scalar:
                return True, max(1, queries + 1), x_adv
            losses = margin_loss_batch(probs_b, y0_scalar)
            queries += (q + 1)
            w = ((losses[1:] - losses[0]) / fd_eta).view(q, *([1] * (x0.dim() - 1)))
            g = (w * u).mean(dim=0, keepdim=True)
            x_adv = project_linf(x_adv - lr * g.sign(), x0, eps_abs, is_image)
        return (model(x_adv).argmax(dim=1).item() != y0_scalar), queries, x_adv

    elif attack_name == "EOT-NES":
        q = 8
        m_eot = eot_m
        queries = 0
        while queries < max_queries:
            if model(x_adv).argmax(dim=1).item() != y0_scalar:
                return True, max(1, queries), x_adv
            queries += 1
            u = torch.randn((q, *x0.shape[1:]), device=device)
            u_rep = u.repeat_interleave(m_eot, dim=0)
            jit = (0.003 if is_image else 0.005) * scale * torch.randn_like(u_rep)
            xp = x_adv + fd_eta * u_rep + jit
            xn = x_adv - fd_eta * u_rep - jit
            if is_image:
                xp, xn = torch.clamp(xp, 0.0, 1.0), torch.clamp(xn, 0.0, 1.0)
            losses = margin_loss_batch(model(torch.cat([xp, xn], dim=0)), y0_scalar)
            queries += 2 * q * m_eot
            l_pos = losses[:q * m_eot].view(q, m_eot).mean(dim=1)
            l_neg = losses[q * m_eot:].view(q, m_eot).mean(dim=1)
            w = ((l_pos - l_neg) / (2.0 * fd_eta)).view(q, *([1] * (x0.dim() - 1)))
            g = (w * u).mean(dim=0, keepdim=True)
            x_adv = project_linf(x_adv - lr * g.sign(), x0, eps_abs, is_image)
        return (model(x_adv).argmax(dim=1).item() != y0_scalar), queries, x_adv

    elif attack_name == "Bandit":
        prior = torch.zeros_like(x0)
        expl, oco_lr = 0.1, 0.1
        queries = 0
        while queries < max_queries:
            if is_image:
                u = FF.avg_pool2d(torch.randn_like(x0), kernel_size=3, stride=1, padding=1)
            else:
                u = FF.avg_pool1d(torch.randn_like(x0), kernel_size=5, stride=1, padding=2)
            u = u / (torch.norm(u) + 1e-12)
            q1, q2 = prior + expl * u, prior - expl * u
            x1 = torch.clamp(x_adv + fd_eta * q1, 0.0, 1.0) if is_image else (x_adv + fd_eta * q1)
            x2 = torch.clamp(x_adv + fd_eta * q2, 0.0, 1.0) if is_image else (x_adv + fd_eta * q2)
            probs_b = model(torch.cat([x_adv, x1, x2], dim=0))
            if probs_b[0].argmax().item() != y0_scalar:
                return True, max(1, queries + 1), x_adv
            losses = margin_loss_batch(probs_b, y0_scalar)
            queries += 3
            prior = prior - oco_lr * ((losses[1] - losses[2]) / (fd_eta * expl)) * u
            x_adv = project_linf(x_adv + lr * prior.sign(), x0, eps_abs, is_image)
        return (model(x_adv).argmax(dim=1).item() != y0_scalar), queries, x_adv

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

            losses = margin_loss_batch(model(torch.cat(cand_list, dim=0)), y0_scalar)
            for idx_b, l_val in enumerate(losses):
                queries += 1
                if l_val.item() <= best_loss:
                    best_loss = l_val.item()
                    sgn = sgn_list[idx_b]
                    x_adv = cand_list[idx_b]
                if best_loss <= 0 or queries >= max_queries:
                    return (best_loss <= 0), queries, x_adv

            if chunk >= n_chunks:
                chunk, h = 0, (0 if 2 ** (h + 1) > dim else h + 1)
        return (best_loss <= 0), queries, x_adv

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
                x_cand[:, :, vh:vh + s, vw:vw + s] = x0[:, :, vh:vh + s, vw:vw + s] + eps_abs * torch.sign(torch.randn(1, C, 1, 1, device=device))
            else:
                _, C, T = x0.shape
                w = max(1, int(round(p * T)))
                t0 = np.random.randint(0, max(1, T - w + 1))
                x_cand[:, :, t0:t0 + w] = x0[:, :, t0:t0 + w] + eps_abs * torch.sign(torch.randn(1, C, 1, device=device))

            x_cand = project_linf(x_cand, x0, eps_abs, is_image)
            loss_new = margin_loss_batch(model(x_cand), y0_scalar).item()
            queries += 1
            if loss_new < best_loss:
                x_adv, best_loss = x_cand, loss_new
            if best_loss <= 0:
                return True, queries, x_adv
        return (best_loss <= 0), queries, x_adv
