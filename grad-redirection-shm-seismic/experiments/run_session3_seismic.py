import os
import sys
import time
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.multiprocessing as mp
import numpy as np
import pandas as pd

from src.core_engine import (
    DefenseWrapper, run_attack_unified,
    compute_mcii, compute_expected_cosine_similarity
)
from src.seismic_models_and_data import (
    QuakeScopeSpecCNN, load_pnw_quakexnet_dataset,
    PretrainedGPDClassifier, PretrainedPhaseNetWindowClassifier,
    load_3class_phase_windows, train_or_calibrate_seismic_model
)

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


def evaluate_s3_table(exp_title, base_model, X_test, y_test, num_classes,
                      device, n_samples=45, eps_rel=0.12, max_queries=800):
    base_model.eval()
    with torch.no_grad():
        clean_preds = torch.tensor([base_model(X_test[i:i+1].to(device)).argmax(dim=1).item() for i in range(len(X_test))])
        base_acc = 100.0 * (clean_preds == y_test).float().mean().item()

    print(f"\n[{device}] === Starting {exp_title} (Clean Acc: {base_acc:.2f}%, Classes: {num_classes}) ===")
    defenses = [
        ("None",               {"defense": "none"}),
        ("iRND (nu=0.03) [81]",{"defense": "irnd", "irnd_nu": 0.03}),
        ("oRND (c=1.0) [87]",  {"defense": "ornd", "ornd_c": 1.0}),
        ("Sine-Post [37]",     {"defense": "sine_post", "sine_gamma": 0.25, "sine_omega": 25.0}),
        ("AAA-Sine [88]",      {"defense": "aaa_sine"}),
        ("RLS (0.5, 1000)",    {"defense": "rls", "rls_bounds": (0.5, 1000.0)}),
        ("Grad-Redir (Ours)",  {"defense": "grad_redir", "gr_eps": 0.9, "gr_dir": "opposite"}),
    ]
    attacks = ["NES", "Bandit", "Square", "SignHunter", "ZO-signSGD", "EOT-NES"]

    rows = []
    eval_n = min(250, len(X_test))
    base_sub_acc = 100.0 * (clean_preds[:eval_n] == y_test[:eval_n]).float().mean().item()

    for def_name, def_kwargs in defenses:
        def_model = DefenseWrapper(base_model, num_classes, is_image=False, **def_kwargs)
        correct = 0
        conf_clean = np.zeros((num_classes, num_classes))
        for i in range(eval_n):
            p = def_model(X_test[i:i+1].to(device)).argmax(dim=1).item()
            t = y_test[i].item()
            conf_clean[t, p] += 1
            if p == t:
                correct += 1
        def_acc = 100.0 * correct / eval_n
        acc_drop = def_acc - base_sub_acc
        cos_theta = compute_expected_cosine_similarity(base_model, def_model, X_test[:25], y_test[:25], is_image=False)

        row = {
            "Experiment": exp_title,
            "Defense": def_name,
            "Clean Acc (%)": f"{def_acc:.2f}%",
            "Acc. Drop": f"{acc_drop:+.2f}%",
            "E[cos(theta)]": f"{cos_theta:+.3f}"
        }

        mcii_vals = []
        for atk in attacks:
            succ_q = []
            conf_adv = np.zeros((num_classes, num_classes))
            tested = 0
            for i in range(len(X_test)):
                if tested >= n_samples:
                    break
                if clean_preds[i].item() != y_test[i].item():
                    continue
                tested += 1
                x0, y0_s = X_test[i:i+1].to(device), y_test[i].item()
                succ, q, x_adv = run_attack_unified(atk, def_model, x0, y0_s, eps=eps_rel, max_queries=max_queries, is_image=False)
                conf_adv[y0_s, def_model(x_adv).argmax(dim=1).item()] += 1
                if succ:
                    succ_q.append(q)

            asr = 100.0 * len(succ_q) / max(1, tested)
            avg_q = np.mean(succ_q) if succ_q else float(max_queries)
            mcii_vals.append(compute_mcii(conf_clean, conf_adv))
            row[atk] = f"{asr:.1f}% / {avg_q:.0f}"

        row["Mean MCII"] = f"{np.mean(mcii_vals):.4f}"
        rows.append(row)

    df = pd.DataFrame(rows)
    out_csv = os.path.join(RESULTS_DIR, f"session3_{exp_title}.csv")
    df.to_csv(out_csv, index=False)
    print(f"[{device}] Saved {out_csv}")
    return df


def run_adaptive_eot_m_sweep(base_model, X_test, y_test, num_classes, device):
    defenses = [
        ("iRND (nu=0.03)",    {"defense": "irnd", "irnd_nu": 0.03}),
        ("RLS (0.5, 1000)",   {"defense": "rls", "rls_bounds": (0.5, 1000.0)}),
        ("Sine-Post [37]",    {"defense": "sine_post"}),
        ("Grad-Redir (Ours)", {"defense": "grad_redir", "gr_eps": 0.9}),
    ]
    rows = []
    for def_label, kw in defenses:
        def_m = DefenseWrapper(base_model, num_classes, is_image=False, **kw)
        row = {"Defense": def_label}
        for m_val in [1, 2, 4, 8, 12]:
            succ_q, tested = [], 0
            for i in range(len(X_test)):
                if tested >= 30:
                    break
                x0, y0_s = X_test[i:i+1].to(device), y_test[i].item()
                if base_model(x0).argmax(dim=1).item() != y0_s:
                    continue
                tested += 1
                s, q, _ = run_attack_unified("EOT-NES", def_m, x0, y0_s, eps=0.12, max_queries=1200, is_image=False, eot_m=m_val)
                if s:
                    succ_q.append(q)
            row[f"EOT_M={m_val}"] = f"{100.0 * len(succ_q) / max(1, tested):.1f}% / {np.mean(succ_q) if succ_q else 1200:.0f}"
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS_DIR, "session3_sweep_adaptive_EOT_M.csv"), index=False)


def worker_gpu0(gpu_id):
    device = f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu"
    X_tr4, y_tr4, X_te4, y_te4, _, n_c4 = load_pnw_quakexnet_dataset(num_classes=4)
    qx_model = train_or_calibrate_seismic_model(QuakeScopeSpecCNN(3, n_c4), "QuakeXNet_4Class", X_tr4, y_tr4, device, epochs=16)
    evaluate_s3_table("Table1_QuakeXNet_4Class", qx_model, X_te4, y_te4, n_c4, device)

    X_tr6, y_tr6, X_te6, y_te6, _, n_c6 = load_pnw_quakexnet_dataset(num_classes=6)
    pnw_model = train_or_calibrate_seismic_model(QuakeScopeSpecCNN(3, n_c6), "PNW_SeisConvNet_6Class", X_tr6, y_tr6, device, epochs=18)
    evaluate_s3_table("Table2_PNW_SeisConvNet_6Class", pnw_model, X_te6, y_te6, n_c6, device)


def worker_gpu1(gpu_id):
    device = f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu"
    X_tr_g, y_tr_g, X_te_g, y_te_g, _, n_cg = load_3class_phase_windows(seq_len=400)
    gpd_model = train_or_calibrate_seismic_model(PretrainedGPDClassifier("stead"), "Pretrained_GPD_STEAD_3Class", X_tr_g, y_tr_g, device, epochs=10, lr=5e-4)
    evaluate_s3_table("Table3_Pretrained_GPD_3Class", gpd_model, X_te_g, y_te_g, n_cg, device)

    X_tr_p, y_tr_p, X_te_p, y_te_p, _, n_cp = load_3class_phase_windows(seq_len=600)
    pn_model = train_or_calibrate_seismic_model(PretrainedPhaseNetWindowClassifier("stead"), "Pretrained_PhaseNet_STEAD_3Class", X_tr_p, y_tr_p, device, epochs=10, lr=5e-4)
    evaluate_s3_table("Table4_Pretrained_PhaseNet_3Class", pn_model, X_te_p, y_te_p, n_cp, device)

    run_adaptive_eot_m_sweep(gpd_model, X_te_g, y_te_g, n_cg, device)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    t0 = time.time()
    if torch.cuda.device_count() >= 2:
        p0 = mp.Process(target=worker_gpu0, args=(0,))
        p1 = mp.Process(target=worker_gpu1, args=(1,))
        p0.start(); p1.start(); p0.join(); p1.join()
    else:
        worker_gpu0(0)
        worker_gpu1(0)
    print(f"Session 3 Completed in {(time.time() - t0)/60.0:.2f} minutes!")
