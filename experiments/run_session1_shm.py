"""
Session 1 Runner — Domain 1: CWRU Vibration-Based SHM (Tables 5-2 through 5-11).

Evaluates:
  - Official_WDCNN (1797 RPM & 1772 RPM)
  - SAEM_1DResNet18 (1797 RPM)
  - Official_QCNN (1772 RPM)
  - 15-point defense budget sweep (eps_gr in [0.0, 2.0])
  - 3-Protocol Data-Leakage Comparison (Random, Chronological Block w/ Guard Band, Cross-Load)
  - Gentle oRND (c in {0.05, 0.10, 0.25}) fairness audit on flat-simplex WDCNN
"""

import os
import sys
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import torch
import torch.multiprocessing as mp

from src.core_engine import DefenseWrapper, run_attack_unified, compute_cosine_similarity_stats
from src.shm_models_and_data import (
    load_real_cwru_dataset,
    Official_WDCNN,
    Official_QCNN,
    SAEM_1DResNet18,
    train_or_load_shm_model,
)
from experiments.eval_utils import RESULTS_DIR, evaluate_main_benchmark_table, run_budget_sweep_15


def run_cwru_leakage_protocol_comparison(device: str):
    """Reproduces Table 5-11: Data-Leakage comparison across 3 CWRU split protocols."""
    rows = []
    for model_cls, model_label in [(Official_WDCNN, "Official_WDCNN"), (SAEM_1DResNet18, "SAEM_1DResNet18")]:
        for proto in ["random", "chronological", "cross_load"]:
            X_tr, y_tr, X_va, y_va, X_te, y_te, in_c, n_cls = load_real_cwru_dataset(rpm=1797, protocol=proto)
            model = train_or_load_shm_model(
                model_cls, f"CWRU_{model_label}_{proto}", X_tr, y_tr, in_c, n_cls, device
            )
            with torch.no_grad():
                base_preds = torch.tensor([int(model(X_te[i : i + 1].to(device)).argmax(dim=1).item()) for i in range(len(X_te))])
                base_acc = 100.0 * (base_preds == y_te).float().mean().item()

            def_none = DefenseWrapper(model, n_cls, defense="none")
            def_ours = DefenseWrapper(model, n_cls, defense="grad_redir", gr_eps=0.90, gr_dir="opposite", gr_margin=1e-4)

            ours_preds = torch.tensor([int(def_ours(X_te[i : i + 1].to(device)).argmax(dim=1).item()) for i in range(len(X_te))])
            ours_acc = 100.0 * (ours_preds == y_te).float().mean().item()

            cos_stats = compute_cosine_similarity_stats(model, def_ours, X_te, y_te, max_samples=40)

            asrs = {}
            for tag, dm in [("base", def_none), ("ours", def_ours)]:
                for atk in ["NES", "PGD"]:
                    succ, tested = 0, 0
                    for i in range(len(X_te)):
                        if tested >= 40:
                            break
                        if int(base_preds[i].item()) != int(y_te[i].item()):
                            continue
                        tested += 1
                        s, _, _ = run_attack_unified(atk, dm, X_te[i : i + 1].to(device), int(y_te[i].item()), eps=0.10, max_queries=600)
                        succ += int(s)
                    asrs[f"{atk}_{tag}"] = 100.0 * succ / max(1, tested)

            rows.append({
                "Model": model_label,
                "Protocol": proto,
                "Split (Tr/Va/Te)": f"{len(X_tr)}/{len(X_va)}/{len(X_te)}",
                "Base Clean Acc (%)": f"{base_acc:.2f}%",
                "Ours Acc Drop": f"{ours_acc - base_acc:+.2f}%",
                "E[cos] (P<0%)": f"{cos_stats['mean']:+.4f} ({cos_stats['neg_rate_pct']:.1f}%)",
                "NES ASR (Base->Ours)": f"{asrs['NES_base']:.1f}% -> {asrs['NES_ours']:.1f}%",
                "PGD ASR (Base->Ours)": f"{asrs['PGD_base']:.1f}% -> {asrs['PGD_ours']:.1f}%",
            })

    out_csv = os.path.join(RESULTS_DIR, "session1_cwru_leakage_protocols_table5_11.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"[{device}] Saved CWRU leakage comparison -> {out_csv}")


def worker_gpu0(gpu_id: int):
    device = f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu"
    X_tr, y_tr, _, _, X_te, y_te, in_c, n_cls = load_real_cwru_dataset(rpm=1797, protocol="random")

    wdcnn = train_or_load_shm_model(Official_WDCNN, "Official_WDCNN_1797RPM", X_tr, y_tr, in_c, n_cls, device)
    evaluate_main_benchmark_table("Official_WDCNN_1797RPM", "session1", wdcnn, X_te, y_te, n_cls, device, n_samples=40, eps=0.10)
    run_budget_sweep_15("Official_WDCNN_1797RPM", wdcnn, X_te, y_te, n_cls, device, n_samples=40, eps_atk=0.10)

    saem = train_or_load_shm_model(SAEM_1DResNet18, "SAEM_1DResNet18_1797RPM", X_tr, y_tr, in_c, n_cls, device)
    evaluate_main_benchmark_table("SAEM_1DResNet18_1797RPM", "session1", saem, X_te, y_te, n_cls, device, n_samples=40, eps=0.10)
    run_budget_sweep_15("SAEM_1DResNet18_1797RPM", saem, X_te, y_te, n_cls, device, n_samples=40, eps_atk=0.10)

    run_cwru_leakage_protocol_comparison(device)


def worker_gpu1(gpu_id: int):
    device = f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu"
    X_tr, y_tr, _, _, X_te, y_te, in_c, n_cls = load_real_cwru_dataset(rpm=1772, protocol="random")

    qcnn = train_or_load_shm_model(Official_QCNN, "Official_QCNN_1772RPM", X_tr, y_tr, in_c, n_cls, device)
    evaluate_main_benchmark_table("Official_QCNN_1772RPM", "session1", qcnn, X_te, y_te, n_cls, device, n_samples=40, eps=0.10)
    run_budget_sweep_15("Official_QCNN_1772RPM", qcnn, X_te, y_te, n_cls, device, n_samples=40, eps_atk=0.10)

    wdcnn_1772 = train_or_load_shm_model(Official_WDCNN, "Official_WDCNN_1772RPM", X_tr, y_tr, in_c, n_cls, device)
    evaluate_main_benchmark_table("Official_WDCNN_1772RPM", "session1", wdcnn_1772, X_te, y_te, n_cls, device, n_samples=40, eps=0.10)
    run_budget_sweep_15("Official_WDCNN_1772RPM", wdcnn_1772, X_te, y_te, n_cls, device, n_samples=40, eps_atk=0.10)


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
    print(f"Session 1 completed in {(time.time() - t0) / 60.0:.2f} minutes.")
