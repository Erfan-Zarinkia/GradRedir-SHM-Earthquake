"""
Supplementary Evaluation Suite (Reproduces Tables 5-31 through 5-35, Appendix Table پ-۲):
  1. Sensitivity to safety margin gamma & base probability margin Delta_y bins (Table 5-31)
  2. Full per-sample cos(theta) distribution statistics (Table 5-32)
  3. 5-seed sign-reversal threshold eps_hat* with 95% bootstrap CI (B=1000) & Wilcoxon test (Table 5-33)
  4. Defense-aware adaptive attacks (E2E-Diff-PGD, BPDA-PGD, SignFlip-NES St/Dy,
     Adaptive-EOT St/Dy) and Transfer-PGD from surrogate models (Table 5-34)
  5. Per-stage runtime (ms, 20-run CUDA-synced mean) & peak VRAM (MB) profiling (Table 5-35)
"""

import os
import sys
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

from src.core_engine import (
    DefenseWrapper,
    gradient_redirection_defense,
    run_attack_unified,
    compute_cosine_similarity_stats,
)
from experiments.eval_utils import RESULTS_DIR


# ------------------------------------------------------------------------------
# 1. Gamma & Delta_y Margin Sensitivity (Table 5-31)
# ------------------------------------------------------------------------------
def evaluate_gamma_sensitivity(model_name, base_model, X_test, y_test, num_classes, device, is_image=False, n_eval=35):
    gammas = [1e-6, 1e-4, 1e-3, 1e-2, 0.05, 0.10, 0.20]
    rows = []
    with torch.no_grad():
        base_probs = torch.cat([torch.softmax(base_model(X_test[i : i + 1].to(device)), dim=1).cpu() for i in range(len(X_test))], dim=0)
        base_preds = base_probs.argmax(dim=1)
        base_acc = 100.0 * (base_preds == y_test).float().mean().item()

    for gamma in gammas:
        def_m = DefenseWrapper(base_model, num_classes, defense="grad_redir", is_image=is_image, gr_eps=0.90, gr_margin=gamma)
        def_probs = torch.cat([def_m(X_test[i : i + 1].to(device)).cpu() for i in range(len(X_test))], dim=0)
        def_acc = 100.0 * (def_probs.argmax(dim=1) == y_test).float().mean().item()
        l1_shifts = 0.5 * torch.abs(def_probs - base_probs).sum(dim=1)  # actual transferred mass tau
        shutdown_pct = 100.0 * (l1_shifts < 1e-7).float().mean().item()
        cos_stats = compute_cosine_similarity_stats(base_model, def_m, X_test, y_test, is_image=is_image, max_samples=n_eval)

        succ, tested = 0, 0
        for i in range(len(X_test)):
            if tested >= n_eval:
                break
            if int(base_preds[i].item()) != int(y_test[i].item()):
                continue
            tested += 1
            s, _, _ = run_attack_unified("NES", def_m, X_test[i : i + 1].to(device), int(y_test[i].item()), eps=0.05 if is_image else 0.10, max_queries=600, is_image=is_image)
            succ += int(s)

        rows.append({
            "Model": model_name,
            "gamma": gamma,
            "Acc Drop (%)": f"{def_acc - base_acc:+.2f}%",
            "Mean tau": round(float(l1_shifts.mean().item()), 4),
            "Safe Shutdown (%)": round(shutdown_pct, 1),
            "E[cos(theta)]": round(cos_stats["mean"], 4),
            "NES ASR (%)": round(100.0 * succ / max(1, tested), 1),
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------
# 2. Full Per-Sample Cosine Distribution Statistics (Table 5-32)
# ------------------------------------------------------------------------------
def evaluate_cosine_distribution(model_name, base_model, X_test, y_test, num_classes, device, is_image=False, n_eval=35):
    def_m = DefenseWrapper(base_model, num_classes, defense="grad_redir", is_image=is_image, gr_eps=0.90, gr_margin=1e-4)
    st = compute_cosine_similarity_stats(base_model, def_m, X_test, y_test, is_image=is_image, q_dirs=12, mu=0.01, max_samples=n_eval)
    return {
        "Model": model_name,
        "N_eval": st["n_eval"],
        "Mean +- SD": f"{st['mean']:+.4f} +- {st['std']:.4f}",
        "Median": f"{st['median']:+.4f}",
        "Min": f"{st['min']:+.4f}",
        "Max": f"{st['max']:+.4f}",
        "P(cos < 0) (%)": f"{st['neg_rate_pct']:.1f}%",
    }


# ------------------------------------------------------------------------------
# 3. 5-Seed Sign-Reversal Threshold + 95% Bootstrap CI + Wilcoxon (Table 5-33)
# ------------------------------------------------------------------------------
def estimate_sign_reversal_threshold(model_name, base_model, X_test, y_test, num_classes, device, is_image=False, seeds=(11, 22, 33, 44, 55), n_boot=1000):
    grid = np.linspace(0.35, 0.50, 16)
    zero_crossings = []
    pooled_at_050 = []

    for sd in seeds:
        means = []
        for eps_g in grid:
            def_m = DefenseWrapper(base_model, num_classes, defense="grad_redir", is_image=is_image, gr_eps=float(eps_g), gr_margin=1e-4)
            st = compute_cosine_similarity_stats(base_model, def_m, X_test, y_test, is_image=is_image, q_dirs=12, mu=0.01, max_samples=30, seed=sd)
            means.append(st["mean"])
            if abs(eps_g - 0.50) < 1e-6:
                pooled_at_050.extend(st["values"].tolist())

        # Linear interpolation for zero-crossing E[cos(eps*)] = 0
        eps_star = float(grid[-1])
        for k in range(len(grid) - 1):
            if means[k] >= 0.0 and means[k + 1] <= 0.0:
                denom = (means[k] - means[k + 1]) + 1e-12
                eps_star = float(grid[k] + (grid[k + 1] - grid[k]) * (means[k] / denom))
                break
        zero_crossings.append(eps_star)

    zc = np.array(zero_crossings, dtype=np.float64)
    rng = np.random.RandomState(42)
    boot_means = [np.mean(rng.choice(zc, size=len(zc), replace=True)) for _ in range(n_boot)]
    ci_lo, ci_hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))

    arr_050 = np.array(pooled_at_050, dtype=np.float64)
    try:
        _, p_val = wilcoxon(arr_050, alternative="less")
    except Exception:
        p_val = float("nan")

    return {
        "Model": model_name,
        "Classes (n)": num_classes,
        "Zero-Crossing Mean +- SD": f"{np.mean(zc):.4f} +- {np.std(zc):.4f}",
        "95% Bootstrap CI": f"[{ci_lo:.4f}, {ci_hi:.4f}]",
        "Wilcoxon p (eps=0.50)": f"{p_val:.2e}",
    }


# ------------------------------------------------------------------------------
# 4. Adaptive & Transfer Attacks (Table 5-34)
# ------------------------------------------------------------------------------
def evaluate_adaptive_and_transfer(
    target_name, target_model, surrogate_name, surrogate_model,
    X_test, y_test, num_classes, device, is_image=False, n_eval=35
):
    eps_atk = 0.05 if is_image else 0.10
    def_static = DefenseWrapper(target_model, num_classes, defense="grad_redir", is_image=is_image, gr_eps=0.90, gr_dir="opposite")
    def_dynamic = DefenseWrapper(target_model, num_classes, defense="grad_redir", is_image=is_image, gr_eps=0.90, gr_dir="dynamic_ortho")

    with torch.no_grad():
        base_preds = torch.tensor([int(target_model(X_test[i : i + 1].to(device)).argmax(dim=1).item()) for i in range(len(X_test))])

    def _run_asr(atk, dm, surr=None):
        succ, tested = 0, 0
        for i in range(len(X_test)):
            if tested >= n_eval:
                break
            if int(base_preds[i].item()) != int(y_test[i].item()):
                continue
            tested += 1
            s, _, _ = run_attack_unified(
                atk, dm, X_test[i : i + 1].to(device), int(y_test[i].item()),
                eps=eps_atk, max_queries=600, is_image=is_image, surrogate_model=surr,
            )
            succ += int(s)
        return 100.0 * succ / max(1, tested)

    return {
        "Target (Surrogate)": f"{target_name} ({surrogate_name})",
        "Non-Adaptive PGD": f"{_run_asr('PGD', def_static):.1f}%",
        "E2E-Diff-PGD": f"{_run_asr('E2E-Diff-PGD', def_static):.1f}%",
        "BPDA-PGD": f"{_run_asr('BPDA-PGD', def_static):.1f}%",
        "SignFlip-NES (St/Dy)": f"{_run_asr('SignFlip-NES', def_static):.1f}% / {_run_asr('SignFlip-NES', def_dynamic):.1f}%",
        "Adapt-EOT (St/Dy)": f"{_run_asr('Adaptive-EOT', def_static):.1f}% / {_run_asr('Adaptive-EOT', def_dynamic):.1f}%",
        "Transfer-PGD": f"{_run_asr('Transfer-PGD', def_static, surr=surrogate_model):.1f}%",
    }


# ------------------------------------------------------------------------------
# 5. Per-Stage Runtime & Peak VRAM Profiling (Table 5-35)
# ------------------------------------------------------------------------------
def profile_defense_overhead(model_name, base_model, sample_x, num_classes, device, n_runs=20):
    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    x = sample_x[:1].to(device).float()
    base_model = base_model.to(device).eval()

    # Warm-up
    with torch.no_grad():
        _ = base_model(x)
    _ = gradient_redirection_defense(x, base_model, num_classes, eps=0.90)

    # Base inference timing & peak VRAM
    if use_cuda:
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_runs):
            _ = base_model(x)
    if use_cuda:
        torch.cuda.synchronize(device)
    base_ms = (time.perf_counter() - t0) * 1000.0 / n_runs
    base_vram_mb = (torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if use_cuda else 0.0

    # Defended per-stage timing & peak VRAM
    if use_cuda:
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    stage_accum = {"forward_ms": 0.0, "self_grad_ms": 0.0, "double_backprop_ms": 0.0, "knapsack_ms": 0.0, "total_ms": 0.0}
    for _ in range(n_runs):
        _, tm = gradient_redirection_defense(x, base_model, num_classes, eps=0.90, return_timings=True)
        for k in stage_accum:
            stage_accum[k] += tm[k]
    for k in stage_accum:
        stage_accum[k] /= n_runs
    def_vram_mb = (torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if use_cuda else 0.0

    return {
        "Model": model_name,
        "Base Infer (ms)": round(base_ms, 2),
        "1. Forward (ms)": round(stage_accum["forward_ms"], 2),
        "2. Self-Grad (ms)": round(stage_accum["self_grad_ms"], 2),
        "3. Double-Bwd (ms)": round(stage_accum["double_backprop_ms"], 2),
        "4. Knapsack (ms)": round(stage_accum["knapsack_ms"], 2),
        "Total Defense (ms)": round(stage_accum["total_ms"], 2),
        "Overhead Ratio": f"{stage_accum['total_ms'] / max(1e-6, base_ms):.2f}x",
        "Peak VRAM Base->Def (MB)": f"{base_vram_mb:.1f} -> {def_vram_mb:.1f} (+{max(0.0, def_vram_mb - base_vram_mb):.1f})",
    }


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"[{device}] Running Supplementary Evaluation Suite (Tables 5-31 to 5-35)...")

    from src.shm_models_and_data import load_real_cwru_dataset, Official_WDCNN, SAEM_1DResNet18, train_or_load_shm_model
    X_tr, y_tr, _, _, X_te, y_te, in_c, n_cls = load_real_cwru_dataset(rpm=1797, protocol="chronological")
    wdcnn = train_or_load_shm_model(Official_WDCNN, "Official_WDCNN_chronological", X_tr, y_tr, in_c, n_cls, device)
    saem = train_or_load_shm_model(SAEM_1DResNet18, "SAEM_1DResNet18_chronological", X_tr, y_tr, in_c, n_cls, device)

    # Table 5-31
    df_gamma = pd.concat([
        evaluate_gamma_sensitivity("Official_WDCNN", wdcnn, X_te, y_te, n_cls, device),
        evaluate_gamma_sensitivity("SAEM_1DResNet18", saem, X_te, y_te, n_cls, device),
    ], ignore_index=True)
    df_gamma.to_csv(os.path.join(RESULTS_DIR, "supp_table5_31_gamma_sensitivity.csv"), index=False)

    # Table 5-32
    df_dist = pd.DataFrame([
        evaluate_cosine_distribution("Official_WDCNN (CWRU Chron.)", wdcnn, X_te, y_te, n_cls, device, n_eval=40),
        evaluate_cosine_distribution("SAEM_1DResNet18 (CWRU Chron.)", saem, X_te, y_te, n_cls, device, n_eval=40),
    ])
    df_dist.to_csv(os.path.join(RESULTS_DIR, "supp_table5_32_cosine_distribution.csv"), index=False)

    # Table 5-33
    df_thresh = pd.DataFrame([
        estimate_sign_reversal_threshold("Official_WDCNN", wdcnn, X_te, y_te, n_cls, device),
        estimate_sign_reversal_threshold("SAEM_1DResNet18", saem, X_te, y_te, n_cls, device),
    ])
    df_thresh.to_csv(os.path.join(RESULTS_DIR, "supp_table5_33_sign_reversal_5seed.csv"), index=False)

    # Table 5-34
    df_adapt = pd.DataFrame([
        evaluate_adaptive_and_transfer("Official_WDCNN", wdcnn, "SAEM_1DResNet18", saem, X_te, y_te, n_cls, device),
        evaluate_adaptive_and_transfer("SAEM_1DResNet18", saem, "Official_WDCNN", wdcnn, X_te, y_te, n_cls, device),
    ])
    df_adapt.to_csv(os.path.join(RESULTS_DIR, "supp_table5_34_adaptive_and_transfer.csv"), index=False)

    # Table 5-35
    df_prof = pd.DataFrame([
        profile_defense_overhead("Official_WDCNN (n=10)", wdcnn, X_te, n_cls, device),
        profile_defense_overhead("SAEM_1DResNet18 (n=10)", saem, X_te, n_cls, device),
    ])
    df_prof.to_csv(os.path.join(RESULTS_DIR, "supp_table5_35_runtime_vram_profiling.csv"), index=False)

    print("Supplementary evaluation complete. All CSVs saved in results/.")


if __name__ == "__main__":
    main()
