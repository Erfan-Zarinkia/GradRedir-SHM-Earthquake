"""Shared evaluation utilities for Chapter 5 benchmark tables and sweeps."""

import os
import numpy as np
import pandas as pd
import torch

from src.core_engine import (
    DefenseWrapper,
    run_attack_unified,
    compute_snr_db,
    compute_mcii,
    compute_expected_cosine_similarity,
)

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

STANDARD_ATTACKS = ["NES", "Bandit", "Square", "SignHunter", "ZO-signSGD", "EOT-NES", "FGSM", "PGD"]
BUDGET_SWEEP_15 = [0.00, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00, 1.20, 1.50, 2.00]


def get_standard_defenses(is_image: bool = False):
    return [
        ("None",                   {"defense": "none"}),
        ("iRND (nu=0.02)",         {"defense": "irnd", "irnd_nu": 0.02}),
        ("oRND (c=1.0)",           {"defense": "ornd", "ornd_c": 1.0}),
        ("Sine-Post",              {"defense": "sine_post", "sine_gamma": 0.25, "sine_omega": 25.0}),
        ("AAA-Sine",               {"defense": "aaa_sine", "aaa_tau": 6.0, "aaa_alpha": 1.0}),
        ("RLS (0.5, 1000)",        {"defense": "rls", "rls_bounds": (0.5, 1000.0)}),
        ("Grad-Redir Raw (0.90)",  {"defense": "grad_redir_raw", "gr_eps": 0.90, "gr_dir": "opposite"}),
        ("Grad-Redir Ours (0.90)", {"defense": "grad_redir", "gr_eps": 0.90, "gr_dir": "opposite", "gr_margin": 1e-4}),
    ]


def evaluate_main_benchmark_table(
    exp_title: str,
    csv_prefix: str,
    base_model,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    num_classes: int,
    device: str,
    is_image: bool = False,
    n_samples: int = 35,
    eps: float = 0.10,
    max_queries: int = 600,
):
    """
    Runs the unified 8-Defense x 8-Attack benchmark evaluation on a common clean subset S_eval
    (Section 5.2, Equations 5-14 through 5-17) and saves the result CSV to results/.
    """
    base_model.eval()
    with torch.no_grad():
        clean_preds = torch.tensor([
            int(base_model(X_test[i : i + 1].to(device)).argmax(dim=1).item())
            for i in range(len(X_test))
        ])
        base_acc = 100.0 * (clean_preds == y_test).float().mean().item()

    print(f"\n[{device}] === {exp_title} (Base Clean Acc: {base_acc:.2f}%, Classes: {num_classes}) ===")
    eval_n = min(300, len(X_test))
    base_sub_acc = 100.0 * (clean_preds[:eval_n] == y_test[:eval_n]).float().mean().item()

    rows = []
    for def_name, def_kwargs in get_standard_defenses(is_image=is_image):
        def_model = DefenseWrapper(base_model, num_classes, is_image=is_image, **def_kwargs)
        correct = 0
        conf_clean = np.zeros((num_classes, num_classes), dtype=np.float64)
        for i in range(eval_n):
            p = int(def_model(X_test[i : i + 1].to(device)).argmax(dim=1).item())
            t = int(y_test[i].item())
            conf_clean[t, p] += 1
            if p == t:
                correct += 1

        def_acc = 100.0 * correct / max(1, eval_n)
        acc_drop = def_acc - base_sub_acc
        cos_theta = compute_expected_cosine_similarity(
            base_model, def_model, X_test[:n_samples], y_test[:n_samples], is_image=is_image
        )

        row = {
            "Experiment": exp_title,
            "Defense": def_name,
            "Clean Acc (%)": f"{def_acc:.2f}%",
            "Acc. Drop": f"{acc_drop:+.2f}%",
            "E[cos(theta)]": f"{cos_theta:+.3f}",
        }

        mcii_vals, snr_vals = [], []
        for atk in STANDARD_ATTACKS:
            succ_q = []
            conf_adv = np.zeros((num_classes, num_classes), dtype=np.float64)
            tested = 0
            for i in range(len(X_test)):
                if tested >= n_samples:
                    break
                if int(clean_preds[i].item()) != int(y_test[i].item()):
                    continue
                tested += 1
                x0 = X_test[i : i + 1].to(device)
                y0_s = int(y_test[i].item())
                succ, q, x_adv = run_attack_unified(
                    atk, def_model, x0, y0_s, eps=eps, max_queries=max_queries, is_image=is_image
                )
                p_adv = int(def_model(x_adv).argmax(dim=1).item())
                conf_adv[y0_s, p_adv] += 1
                snr_vals.append(compute_snr_db(x0, x_adv))
                if succ:
                    succ_q.append(q)

            asr = 100.0 * len(succ_q) / max(1, tested)
            default_q = 1.0 if atk == "FGSM" else (15.0 if atk == "PGD" else float(max_queries))
            avg_q = float(np.mean(succ_q)) if succ_q else default_q
            mcii_vals.append(compute_mcii(conf_clean, conf_adv))
            row[atk] = f"{asr:.1f}% / {avg_q:.0f}"

        row["Mean MCII"] = f"{np.mean(mcii_vals):.4f}"
        row["Mean SNR (dB)"] = f"{np.mean(snr_vals):.1f}"
        rows.append(row)
        print(f"  [{device}] {def_name:22s} | Clean={def_acc:6.2f}% ({acc_drop:+6.2f}%) | E[cos]={cos_theta:+.3f} | PGD={row['PGD']}")

    df = pd.DataFrame(rows)
    out_csv = os.path.join(RESULTS_DIR, f"{csv_prefix}_{exp_title}.csv")
    df.to_csv(out_csv, index=False)
    print(f"[{device}] Saved -> {out_csv}")
    return df


def run_budget_sweep_15(
    model_tag: str,
    base_model,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    num_classes: int,
    device: str,
    is_image: bool = False,
    n_samples: int = 35,
    eps_atk: float = 0.10,
    max_queries: int = 600,
):
    """
    Runs the 15-point defense budget sweep eps_gr in [0.00, 2.00] comparing
    Top-1 Preserved (Ours, Eq. 4-8) vs. Unconstrained (Raw).
    """
    rows = []
    eval_n = min(300, len(X_test))
    with torch.no_grad():
        base_preds = torch.tensor([int(base_model(X_test[i : i + 1].to(device)).argmax(dim=1).item()) for i in range(eval_n)])
        base_acc = 100.0 * (base_preds == y_test[:eval_n]).float().mean().item()

    for mode_label, def_key in [("Top-1 Preserved (Ours)", "grad_redir"), ("Unconstrained (Raw)", "grad_redir_raw")]:
        for gr_eps in BUDGET_SWEEP_15:
            def_model = DefenseWrapper(base_model, num_classes, defense=def_key, is_image=is_image, gr_eps=gr_eps, gr_dir="opposite")
            correct = sum(
                int(def_model(X_test[i : i + 1].to(device)).argmax(dim=1).item()) == int(y_test[i].item())
                for i in range(eval_n)
            )
            clean_acc = 100.0 * correct / max(1, eval_n)
            cos_sim = compute_expected_cosine_similarity(
                base_model, def_model, X_test[:n_samples], y_test[:n_samples], is_image=is_image
            )
            row = {
                "Model": model_tag,
                "Mode": mode_label,
                "gr_eps": gr_eps,
                "Clean Acc (%)": round(clean_acc, 2),
                "Acc Drop (%)": round(clean_acc - base_acc, 2),
                "E[cos(theta)]": round(cos_sim, 4),
            }
            for atk in ["NES", "Bandit", "ZO-signSGD", "EOT-NES"]:
                succ_q, tested = [], 0
                for i in range(len(X_test)):
                    if tested >= n_samples:
                        break
                    x0, y0_s = X_test[i : i + 1].to(device), int(y_test[i].item())
                    if int(base_model(x0).argmax(dim=1).item()) != y0_s:
                        continue
                    tested += 1
                    succ, q, _ = run_attack_unified(atk, def_model, x0, y0_s, eps=eps_atk, max_queries=max_queries, is_image=is_image)
                    if succ:
                        succ_q.append(q)
                asr = 100.0 * len(succ_q) / max(1, tested)
                avg_q = float(np.mean(succ_q)) if succ_q else float(max_queries)
                row[f"{atk} ASR/Q"] = f"{asr:.1f}% / {avg_q:.1f}"
            rows.append(row)

    out_csv = os.path.join(RESULTS_DIR, f"sweep15_{model_tag}.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"[{device}] Saved 15-point budget sweep -> {out_csv}")
