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
from src.shm_civil_and_vision import (
    load_codebrim_6class, ResNet18_CODEBRIM, DenseNet121_CODEBRIM,
    load_iasc_asce_9class, Abdeljaber1DCNN,
    load_qugs_30class, CGsformer_SHM,
    train_or_load_s2_model
)

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


def evaluate_s2_table(exp_title, base_model, X_test, y_test, num_classes,
                      device, is_image=False, n_samples=45, eps=0.05, max_queries=800):
    base_model.eval()
    with torch.no_grad():
        clean_preds = torch.tensor([base_model(X_test[i:i+1].to(device)).argmax(dim=1).item() for i in range(len(X_test))])
        base_acc = 100.0 * (clean_preds == y_test).float().mean().item()

    print(f"\n[{device}] === Starting {exp_title} (Clean Acc: {base_acc:.2f}%, Classes: {num_classes}) ===")
    defenses = [
        ("None",                {"defense": "none"}),
        ("iRND [81]",           {"defense": "irnd", "irnd_nu": 0.02 if is_image else 0.03}),
        ("oRND [87]",           {"defense": "ornd", "ornd_c": 1.0}),
        ("Sine-Post [37]",      {"defense": "sine_post", "sine_gamma": 0.25, "sine_omega": 25.0}),
        ("AAA-Sine [88]",       {"defense": "aaa_sine"}),
        ("RLS (0.5, 1000)",     {"defense": "rls", "rls_bounds": (0.5, 1000.0)}),
        ("Grad-Redir (Ours)",   {"defense": "grad_redir", "gr_eps": 0.9, "gr_dir": "opposite"}),
    ]
    attacks = ["NES", "Bandit", "Square", "SignHunter", "ZO-signSGD", "EOT-NES"]

    rows = []
    eval_n = min(300, len(X_test))
    base_sub_acc = 100.0 * (clean_preds[:eval_n] == y_test[:eval_n]).float().mean().item()

    for def_name, def_kwargs in defenses:
        def_model = DefenseWrapper(base_model, num_classes, is_image=is_image, **def_kwargs)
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
        cos_theta = compute_expected_cosine_similarity(base_model, def_model, X_test[:25], y_test[:25], is_image=is_image)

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
                succ, q, x_adv = run_attack_unified(atk, def_model, x0, y0_s, eps=eps, max_queries=max_queries, is_image=is_image)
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
    out_csv = os.path.join(RESULTS_DIR, f"session2_{exp_title}.csv")
    df.to_csv(out_csv, index=False)
    print(f"[{device}] Saved {out_csv}")
    return df


def worker_gpu0(gpu_id):
    device = f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu"
    X_tr, y_tr, X_te, y_te, in_c, n_cls = load_codebrim_6class()
    rn18 = train_or_load_s2_model(ResNet18_CODEBRIM, "CODEBRIM_ResNet18_6", X_tr, y_tr, in_c, n_cls, device)
    evaluate_s2_table("Table1_CODEBRIM_ResNet18_6Class", rn18, X_te, y_te, n_cls, device, is_image=True, eps=0.05)
    dn121 = train_or_load_s2_model(DenseNet121_CODEBRIM, "CODEBRIM_DenseNet121_6", X_tr, y_tr, in_c, n_cls, device)
    evaluate_s2_table("Table2_CODEBRIM_DenseNet121_6Class", dn121, X_te, y_te, n_cls, device, is_image=True, eps=0.05)


def worker_gpu1(gpu_id):
    device = f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu"
    X_tr_a, y_tr_a, X_te_a, y_te_a, in_ca, n_ca = load_iasc_asce_9class()
    abdel_cnn = train_or_load_s2_model(Abdeljaber1DCNN, "ASCE_Abdeljaber1DCNN_9", X_tr_a, y_tr_a, in_ca, n_ca, device)
    evaluate_s2_table("Table3_ASCE_Abdeljaber1DCNN_9Class", abdel_cnn, X_te_a, y_te_a, n_ca, device, is_image=False, eps=0.12)

    X_tr_q, y_tr_q, X_te_q, y_te_q, in_cq, n_cq = load_qugs_30class()
    cgsformer = train_or_load_s2_model(CGsformer_SHM, "QUGS_CGsformer_30", X_tr_q, y_tr_q, in_cq, n_cq, device)
    evaluate_s2_table("Table4_QUGS_CGsformer_30Class", cgsformer, X_te_q, y_te_q, n_cq, device, is_image=False, eps=0.12)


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
    print(f"Session 2 Completed in {(time.time() - t0)/60.0:.2f} minutes!")
