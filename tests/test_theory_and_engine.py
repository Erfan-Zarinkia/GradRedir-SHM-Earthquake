"""
Automated verification test suite for GradRedir-SHM-Earthquake (v2.0-final):
  1. Theorem 1: Valid simplex, L1 <= eps, strict Top-1 preservation with margin >= gamma
                against ALL non-winning classes, including n=2, ties, flat & sharp posteriors.
  2. Theorem 2: Strict surrogate gradient reversal cos_surr < 0 under z_opp when tau_safe > 0.
  3. Theorem 3: Exact numerical equivalence between Algorithm 1 and SciPy LP solver (Eq. 4-14).
  4. Eq. (4-18): O(1) Double Backpropagation matches explicit class-by-class Jacobian product J(x)z.
  5. Architecture & attack/defense smoke tests across Official_WDCNN, Official_QCNN,
     SAEM_1DResNet18, Official_ConvNetQuake, Karim1DFCN, and Abdeljaber1DCNN.
"""

import os
import sys
import numpy as np
import torch
from scipy.optimize import linprog

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core_engine import (
    add_perturbation_simplex_batch,
    gradient_redirection_defense,
    DefenseWrapper,
    run_attack_unified,
    compute_cosine_similarity_stats,
)
from src.shm_models_and_data import Official_WDCNN, Official_QCNN, SAEM_1DResNet18
from src.shm_civil_and_vision import Karim1DFCN, Abdeljaber1DCNN
from src.seismic_models_and_data import Official_ConvNetQuake


def test_theorem1_and_theorem3_exact_lp():
    torch.manual_seed(0)
    rng = np.random.RandomState(0)
    margin = 1e-4

    for n in [2, 3, 6, 10, 12]:
        for eps in [0.0, 0.15, 0.5, 0.9, 1.5, 2.0]:
            probs_np = rng.dirichlet(np.ones(n), size=12).astype(np.float32)
            # Inject an extreme flat-simplex case (WDCNN-like) and a tie case
            probs_np[0] = np.full(n, 0.085, dtype=np.float32)
            probs_np[0, 0] = 1.0 - 0.085 * (n - 1)
            probs_np[1] = np.full(n, 1.0 / n, dtype=np.float32)

            v_np = rng.randn(12, n).astype(np.float32)
            probs = torch.tensor(probs_np)
            v = torch.tensor(v_np)

            y_tilde = add_perturbation_simplex_batch(probs, v, eps_target=eps, preserve_top1=True, margin=margin)

            for i in range(12):
                yt = y_tilde[i].numpy()
                y0 = probs_np[i]
                vi = v_np[i]

                # Theorem 1(a): Simplex & L1 constraint
                assert np.all(yt >= -1e-7), f"Negative prob: {yt}"
                assert abs(yt.sum() - 1.0) < 1e-5, f"Sum != 1: {yt.sum()}"
                l1 = np.abs(yt - y0).sum()
                assert l1 <= eps + 1e-5, f"L1={l1} > eps={eps}"

                # Theorem 1(b)&(c): Strict Top-1 preservation
                c1 = int(np.argmax(y0))
                other_max = float(np.max(np.delete(y0, c1)))
                if y0[c1] - other_max > margin:
                    assert int(np.argmax(yt)) == c1, f"Top-1 flipped! y0={y0}, yt={yt}"
                    yt_other_max = float(np.max(np.delete(yt, c1)))
                    assert yt[c1] - yt_other_max >= margin - 1e-5, (
                        f"Margin violated: {yt[c1] - yt_other_max} < {margin}"
                    )
                else:
                    assert np.allclose(yt, y0, atol=1e-6), "Boundary/tie sample should remain unchanged"

                # Theorem 3: Compare objective with exact SciPy LP solver for single-recipient subproblem (Eq. 4-14)
                v_mask = vi.copy()
                v_mask[c1] = -np.inf
                c_star = int(np.argmax(v_mask))
                if n >= 3:
                    y_other = max(y0[c] for c in range(n) if c != c1 and c != c_star)
                    w2 = max(0.0, y0[c1] - y_other - margin)
                else:
                    w2 = np.inf
                W = min(eps / 2.0, 1.0 - y0[c_star], max(0.0, (y0[c1] - y0[c_star] - margin) / 2.0), w2)

                donors = [c for c in range(n) if c != c_star]
                # Maximize sum_{c in donors} (v_{c*} - v_c) d_c  s.t.  sum d_c <= W, 0 <= d_c <= y0[c]
                c_obj = [-(vi[c_star] - vi[c]) for c in donors]
                A_ub = [[1.0] * len(donors)]
                b_ub = [W]
                bounds = [(0.0, float(y0[c])) for c in donors]
                res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
                assert res.success
                lp_gain = -float(res.fun)
                algo_gain = float(np.dot(vi, yt - y0))
                assert abs(algo_gain - lp_gain) < 1e-4, f"LP mismatch: algo={algo_gain}, lp={lp_gain}"

    print("[PASS] Theorem 1 (Top-1 & Simplex) & Theorem 3 (Exact LP / Fractional Knapsack)")


def test_double_backprop_and_theorem2():
    torch.manual_seed(42)
    models = [
        ("Official_WDCNN", Official_WDCNN(1, 10, internal_softmax=True), torch.randn(2, 1, 2048)),
        ("Official_QCNN", Official_QCNN(1, 10, internal_softmax=True), torch.randn(2, 1, 2048)),
        ("SAEM_1DResNet18", SAEM_1DResNet18(1, 10), torch.randn(2, 1, 2048)),
        ("Official_ConvNetQuake", Official_ConvNetQuake(3, 6), torch.randn(2, 3, 1000)),
        ("Karim1DFCN", Karim1DFCN(24, 6), torch.randn(2, 24, 51)),
        ("Abdeljaber1DCNN", Abdeljaber1DCNN(1, 8), torch.randn(2, 1, 945)),
    ]

    for name, model, x in models:
        model.eval()
        n_cls = model(x).shape[1]

        # Compare O(1) Double Backpropagation against explicit Jacobian J(x)z on sample 0
        x0 = x[:1].detach().clone().requires_grad_(True)
        logits = model(x0)
        log_p = torch.log_softmax(logits, dim=1)
        probs = torch.softmax(logits, dim=1)
        c1 = int(probs.argmax(dim=1).item())

        # Explicit Jacobian J[c] = -grad_x log f_c(x)
        J_rows = []
        for c in range(n_cls):
            g_c = torch.autograd.grad(-log_p[0, c], x0, retain_graph=True)[0].detach().view(-1)
            J_rows.append(g_c)
        J = torch.stack(J_rows, dim=0)  # [n_cls, d]
        g_self = J[c1]
        z_opp = -g_self / (torch.norm(g_self, p=2) + 1e-12)
        v_explicit = (J @ z_opp).detach()

        # Implicit O(1) Double Backprop (Eq. 4-18)
        x0_b = x[:1].detach().clone().requires_grad_(True)
        log_p_b = torch.log_softmax(model(x0_b), dim=1)
        y_var = torch.nn.functional.one_hot(torch.tensor([c1]), num_classes=n_cls).float().requires_grad_(True)
        g_in = torch.autograd.grad(-(y_var * log_p_b).sum(), x0_b, create_graph=True)[0].view(-1)
        v_double = torch.autograd.grad((g_in * z_opp).sum(), y_var)[0][0].detach()

        err = float(torch.max(torch.abs(v_explicit - v_double)).item())
        assert err < 1e-4, f"{name}: Double backprop mismatch err={err}"

        # Theorem 2: Surrogate cosine similarity < 0 when tau_safe > 0
        y_tilde = gradient_redirection_defense(x[:1], model, num_class=n_cls, eps=0.90, direction_mode="opposite")
        g_surr = (J.T @ y_tilde[0]).detach()
        cos_surr = float(torch.nn.functional.cosine_similarity(g_surr.unsqueeze(0), g_self.unsqueeze(0)).item())
        if float(torch.abs(y_tilde[0] - probs[0].detach()).sum().item()) > 1e-6:
            assert cos_surr < 0.0, f"{name}: Theorem 2 violated, cos_surr={cos_surr}"

        print(f"[PASS] {name:22s} | Double-Bwd max err = {err:.2e} | Theorem 2 cos_surr = {cos_surr:+.4f}")


def test_all_defenses_and_attacks_smoke():
    torch.manual_seed(7)
    model = SAEM_1DResNet18(1, 6).eval()
    surrogate = Karim1DFCN(1, 6).eval()
    X = torch.randn(4, 1, 128)
    with torch.no_grad():
        y = model(X).argmax(dim=1)

    for d_key in ["none", "irnd", "ornd", "sine_post", "aaa_sine", "rls", "grad_redir_raw", "grad_redir"]:
        dw = DefenseWrapper(model, 6, defense=d_key, gr_eps=0.90)
        p = dw(X[:2])
        assert p.shape == (2, 6)
        assert torch.allclose(p.sum(dim=1), torch.ones(2), atol=1e-4)

    dw_ours = DefenseWrapper(model, 6, defense="grad_redir", gr_eps=0.90, gr_dir="opposite")
    dw_dyn = DefenseWrapper(model, 6, defense="grad_redir", gr_eps=0.90, gr_dir="dynamic_ortho")
    stats = compute_cosine_similarity_stats(model, dw_ours, X, y, q_dirs=6, max_samples=4)
    assert stats["n_eval"] == 4

    for atk in ["NES", "Bandit", "Square", "SignHunter", "ZO-signSGD", "EOT-NES", "FGSM", "PGD", "E2E-Diff-PGD", "BPDA-PGD"]:
        succ, q, x_adv = run_attack_unified(atk, dw_ours, X[:1], int(y[0].item()), eps=0.10, max_queries=40, pgd_steps=3)
        assert x_adv.shape == X[:1].shape and q >= 1

    for atk in ["SignFlip-NES", "Adaptive-EOT"]:
        succ, q, x_adv = run_attack_unified(atk, dw_dyn, X[:1], int(y[0].item()), eps=0.10, max_queries=40)
        assert x_adv.shape == X[:1].shape

    succ, q, x_adv = run_attack_unified("Transfer-PGD", dw_ours, X[:1], int(y[0].item()), eps=0.10, pgd_steps=3, surrogate_model=surrogate)
    assert x_adv.shape == X[:1].shape
    print("[PASS] All 8 defenses + 13 standard/adaptive/transfer attacks smoke-tested successfully.")


if __name__ == "__main__":
    test_theorem1_and_theorem3_exact_lp()
    test_double_backprop_and_theorem2()
    test_all_defenses_and_attacks_smoke()
    print("\nALL VERIFICATION TESTS PASSED!")
