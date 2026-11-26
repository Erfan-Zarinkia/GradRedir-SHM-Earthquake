import os
import sys
import time
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.multiprocessing as mp
import numpy as np
import pandas as pd

from src.core_engine import (
    DefenseWrapper, run_attack_unified, compute_snr_db,
    compute_mcii, compute_expected_cosine_similarity
)
from src.shm_models_and_data import (
    load_real_cwru_dataset, load_lanl_17class_shm,
    WDCNN, ResNet18_1D_SHM, train_or_load_shm_model
)

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


def evaluate_defense_table(exp_title, base_model, X_test, y_test, num_classes,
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
    eval_n = min(300, len(X_test))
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
                x0 = X_test[i:i+1].to(device)
                y0_s = y_test[i].item()
                succ, q, x_adv = run_attack_unified(atk, def_model, x0, y0_s, eps=eps_rel, max_queries=max_queries, is_image=False)
                p_adv = def_model(x_adv).argmax(dim=1).item()
                conf_adv[y0_s, p_adv] += 1
                if succ:
                    succ_q.append(q)

            asr = 100.0 * len(succ_q) / max(1, tested)
            avg_q = np.mean(succ_q) if succ_q else float(max_queries)
            mcii_vals.append(compute_mcii(conf_clean, conf_adv))
            row[atk] = f"{asr:.1f}% / {avg_q:.0f}"
            print(f"  [{device}] {exp_title} | {def_name:19s} | {atk:10s} -> ASR: {asr:5.1f}% | AVG Q: {avg_q:5.0f}")

        row["Mean MCII"] = f"{np.mean(mcii_vals):.4f}"
        rows.append(row)

    df = pd.DataFrame(rows)
    out_csv = os.path.join(RESULTS_DIR, f"session1_{exp_title}.csv")
    df.to_csv(out_csv, index=False)
    print(f"[{device}] Saved {out_csv}")
    return df


def run_hyperparam_sweep_gr_eps(base_model, X_test, y_test, num_classes, device):
    rows = []
    for gr_eps in [0.10, 0.25, 0.50, 0.75, 0.90, 1.20, 1.50]:
        def_model = DefenseWrapper(base_model, num_classes, defense="grad_redir", gr_eps=gr_eps, gr_dir="opposite")
        cos_sim = compute_expected_cosine_similarity(base_model, def_model, X_test[:25], y_test[:25], is_image=False)
        row = {"gr_eps": gr_eps, "E[cos(theta)]": round(cos_sim, 4)}
        for atk in ["NES", "Bandit", "ZO-signSGD", "EOT-NES"]:
            succ_q, tested = [], 0
            for i in range(len(X_test)):
                if tested >= 35:
                    break
                x0, y0_s = X_test[i:i+1].to(device), y_test[i].item()
                if base_model(x0).argmax(dim=1).item() != y0_s:
                    continue
                tested += 1
                succ, q, _ = run_attack_unified(atk, def_model, x0, y0_s, eps=0.12, max_queries=800, is_image=False)
                if succ:
                    succ_q.append(q)
            row[atk] = f"{100.0 * len(succ_q) / max(1, tested):.1f}% / {np.mean(succ_q) if succ_q else 800:.0f}"
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS_DIR, "session1_sweep_gr_eps.csv"), index=False)


def run_hyperparam_sweep_direction_and_snr(base_model, X_test, y_test, num_classes, device):
    rows = []
    for d_mode in ["opposite", "orthogonal", "decoy"]:
        for eps_rel in [0.05, 0.10, 0.15, 0.20]:
            def_model = DefenseWrapper(base_model, num_classes, defense="grad_redir", gr_eps=0.9, gr_dir=d_mode)
            cos_sim = compute_expected_cosine_similarity(base_model, def_model, X_test[:20], y_test[:20], is_image=False)
            row = {"Direction_Mode": d_mode, "Attack_eps_rel": eps_rel, "E[cos(theta)]": round(cos_sim, 4)}
            snr_all = []
            for atk in ["NES", "Bandit", "Square", "EOT-NES"]:
                succ_q, tested = [], 0
                for i in range(len(X_test)):
                    if tested >= 30:
                        break
                    x0, y0_s = X_test[i:i+1].to(device), y_test[i].item()
                    if base_model(x0).argmax(dim=1).item() != y0_s:
                        continue
                    tested += 1
                    succ, q, x_adv = run_attack_unified(atk, def_model, x0, y0_s, eps=eps_rel, max_queries=800, is_image=False)
                    snr_all.append(compute_snr_db(x0, x_adv))
                    if succ:
                        succ_q.append(q)
                row[atk] = f"{100.0 * len(succ_q) / max(1, tested):.1f}% / {np.mean(succ_q) if succ_q else 800:.0f}"
            row["Mean_SNR_dB"] = f"{np.mean(snr_all):.1f} dB"
            rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS_DIR, "session1_sweep_direction_and_snr.csv"), index=False)


def worker_gpu0(gpu_id):
    device = f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu"
    X_tr, y_tr, X_te, y_te, in_c, n_cls = load_real_cwru_dataset()
    wdcnn = train_or_load_shm_model(WDCNN, "CWRU_WDCNN_10", X_tr, y_tr, in_c, n_cls, device)
    evaluate_defense_table("Table1_Real_CWRU_WDCNN_10Class", wdcnn, X_te, y_te, n_cls, device)
    resnet1d = train_or_load_shm_model(ResNet18_1D_SHM, "CWRU_ResNet18_1D_10", X_tr, y_tr, in_c, n_cls, device)
    evaluate_defense_table("Table2_Real_CWRU_1DResNet18_10Class", resnet1d, X_te, y_te, n_cls, device)
    run_hyperparam_sweep_gr_eps(wdcnn, X_te, y_te, n_cls, device)


def worker_gpu1(gpu_id):
    device = f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu"
    X_tr_l, y_tr_l, X_te_l, y_te_l, in_c_l, n_cls_l = load_lanl_17class_shm()
    lanl_model = train_or_load_shm_model(ResNet18_1D_SHM, "LANL_ResNet18_1D_17", X_tr_l, y_tr_l, in_c_l, n_cls_l, device)
    evaluate_defense_table("Table3_LANL_3Story_SHM_17Class", lanl_model, X_te_l, y_te_l, n_cls_l, device)
    run_hyperparam_sweep_direction_and_snr(lanl_model, X_te_l, y_te_l, n_cls_l, device)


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
    print(f"Session 1 Completed in {(time.time() - t0)/60.0:.2f} minutes!")
