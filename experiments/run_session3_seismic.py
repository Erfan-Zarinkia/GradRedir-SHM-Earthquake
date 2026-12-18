"""
Session 3 Runner — Domain 2: Seismology & Earthquake Early Warning (Tables 5-12 through 5-19).

Evaluates:
  - Frozen pretrained SeisBench PhaseNet ("stead" & "ethz", n=3)
  - Frozen pretrained SeisBench GPD ("stead" & "ethz", n=3)
  - Official_ConvNetQuake (6-class spatial clustering, n=6)
  - Cross-Dataset Reference Evaluation on 40 held-out SeisBench dev+test records (Table 5-19)
"""

import os
import sys
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import torch
import torch.multiprocessing as mp

from src.core_engine import DefenseWrapper, run_attack_unified, compute_cosine_similarity_stats
from src.seismic_models_and_data import (
    PretrainedPhaseNetClassifier,
    PretrainedGPDClassifier,
    Official_ConvNetQuake,
    load_seisbench_cross_dataset_windows,
    load_convnetquake_6class_dataset,
    train_or_load_seismic_model,
)
from experiments.eval_utils import RESULTS_DIR, evaluate_main_benchmark_table, run_budget_sweep_15


def run_cross_dataset_table5_19(device: str):
    """Reproduces Table 5-19: Independent Cross-Dataset Reference Evaluation (zero self-labeling)."""
    rows = []
    specs = [
        ("PhaseNet.from_pretrained('stead')", PretrainedPhaseNetClassifier, "stead", 3001),
        ("PhaseNet.from_pretrained('ethz')",  PretrainedPhaseNetClassifier, "ethz",  3001),
        ("GPD.from_pretrained('stead')",      PretrainedGPDClassifier,      "stead",  400),
        ("GPD.from_pretrained('ethz')",       PretrainedGPDClassifier,      "ethz",   400),
    ]
    for label, cls, src, wlen in specs:
        ref_name = "ETHZ" if src == "stead" else "STEAD"
        X_ev, y_ev, _, n_cls = load_seisbench_cross_dataset_windows(target_source=src, window_len=wlen, device=device)
        model = cls(pretrained_version=src).to(device).eval()

        with torch.no_grad():
            base_preds = torch.tensor([int(model(X_ev[i : i + 1].to(device)).argmax(dim=1).item()) for i in range(len(X_ev))])
            base_acc = 100.0 * (base_preds == y_ev).float().mean().item()

        def_none = DefenseWrapper(model, n_cls, defense="none")
        def_ours = DefenseWrapper(model, n_cls, defense="grad_redir", gr_eps=0.90, gr_dir="opposite", gr_margin=1e-4)

        ours_preds = torch.tensor([int(def_ours(X_ev[i : i + 1].to(device)).argmax(dim=1).item()) for i in range(len(X_ev))])
        ours_acc = 100.0 * (ours_preds == y_ev).float().mean().item()
        cos_stats = compute_cosine_similarity_stats(model, def_ours, X_ev, y_ev, max_samples=35)

        asrs = {}
        for tag, dm in [("base", def_none), ("ours", def_ours)]:
            for atk in ["NES", "PGD"]:
                succ, tested = 0, 0
                for i in range(len(X_ev)):
                    if tested >= 35:
                        break
                    if int(base_preds[i].item()) != int(y_ev[i].item()):
                        continue
                    tested += 1
                    s, _, _ = run_attack_unified(atk, dm, X_ev[i : i + 1].to(device), int(y_ev[i].item()), eps=0.10, max_queries=600)
                    succ += int(s)
                asrs[f"{atk}_{tag}"] = 100.0 * succ / max(1, tested)

        rows.append({
            "SeisBench Model": label,
            "Independent Ref (N)": f"{ref_name} (N={len(X_ev)})",
            "Cross-Dataset Base Acc": f"{base_acc:.2f}%",
            "Ours Acc Drop": f"{ours_acc - base_acc:+.2f}%",
            "E[cos] (P<0%)": f"{cos_stats['mean']:+.4f} ({cos_stats['neg_rate_pct']:.1f}%)",
            "NES ASR (Base->Ours)": f"{asrs['NES_base']:.1f}% -> {asrs['NES_ours']:.1f}%",
            "PGD ASR (Base->Ours)": f"{asrs['PGD_base']:.1f}% -> {asrs['PGD_ours']:.1f}%",
        })

    out_csv = os.path.join(RESULTS_DIR, "session3_seisbench_cross_dataset_table5_19.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"[{device}] Saved Cross-Dataset Evaluation -> {out_csv}")


def worker_gpu0(gpu_id: int):
    device = f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu"
    for src in ["stead", "ethz"]:
        X_pn, y_pn, _, n_cls = load_seisbench_cross_dataset_windows(target_source=src, window_len=3001, device=device)
        pn_model = PretrainedPhaseNetClassifier(pretrained_version=src).to(device).eval()
        evaluate_main_benchmark_table(f"Pretrained_PhaseNet_{src}", "session3", pn_model, X_pn, y_pn, n_cls, device, n_samples=35, eps=0.10)
        if src == "stead":
            run_budget_sweep_15("Pretrained_PhaseNet_stead", pn_model, X_pn, y_pn, n_cls, device, n_samples=35, eps_atk=0.10)

    X_tr, y_tr, X_te, y_te, in_c, n_c6 = load_convnetquake_6class_dataset()
    cnq = train_or_load_seismic_model(Official_ConvNetQuake(in_c, n_c6), "Official_ConvNetQuake_6Class", X_tr, y_tr, device)
    evaluate_main_benchmark_table("Official_ConvNetQuake_6Class", "session3", cnq, X_te, y_te, n_c6, device, n_samples=35, eps=0.10)
    run_budget_sweep_15("Official_ConvNetQuake_6Class", cnq, X_te, y_te, n_c6, device, n_samples=35, eps_atk=0.10)


def worker_gpu1(gpu_id: int):
    device = f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu"
    for src in ["stead", "ethz"]:
        X_gpd, y_gpd, _, n_cls = load_seisbench_cross_dataset_windows(target_source=src, window_len=400, device=device)
        gpd_model = PretrainedGPDClassifier(pretrained_version=src).to(device).eval()
        evaluate_main_benchmark_table(f"Pretrained_GPD_{src}", "session3", gpd_model, X_gpd, y_gpd, n_cls, device, n_samples=35, eps=0.10)
        if src == "stead":
            run_budget_sweep_15("Pretrained_GPD_stead", gpd_model, X_gpd, y_gpd, n_cls, device, n_samples=35, eps_atk=0.10)

    run_cross_dataset_table5_19(device)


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
    print(f"Session 3 completed in {(time.time() - t0) / 60.0:.2f} minutes.")
