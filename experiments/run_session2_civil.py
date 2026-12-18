"""
Session 2 Runner — Domain 3 (CODEBRIM Visual Bridge Inspection) & Domain 4 (UCR/UEA Sensors).
Reproduces Tables 5-20 through 5-29.

Evaluates:
  - CODEBRIM (n=6, 3x64x64 RGB): ResNet-18, DenseNet-121
  - UCR/UEA Archive:
      * NATOPS (C=24, L=51, n=6) with Karim1DFCN
      * UWaveGestureLibraryAll (C=1, L=945, n=8) with Abdeljaber1DCNN
      * CricketX (C=1, L=300, n=12) with Karim1DFCN
      * Earthquakes (C=1, L=512, n=2) with Karim1DFCN
"""

import os
import sys
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.multiprocessing as mp

from src.shm_civil_and_vision import (
    load_codebrim_6class,
    ResNet18_CODEBRIM,
    DenseNet121_CODEBRIM,
    load_ucr_dataset,
    Karim1DFCN,
    Abdeljaber1DCNN,
    train_or_load_s2_model,
)
from experiments.eval_utils import evaluate_main_benchmark_table, run_budget_sweep_15


def worker_gpu0(gpu_id: int):
    device = f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu"
    X_tr, y_tr, X_te, y_te, in_c, n_cls = load_codebrim_6class()

    rn18 = train_or_load_s2_model(ResNet18_CODEBRIM, "Real_CODEBRIM_ResNet18", X_tr, y_tr, in_c, n_cls, device, epochs=25, lr=5e-4)
    evaluate_main_benchmark_table("Real_CODEBRIM_ResNet18", "session2", rn18, X_te, y_te, n_cls, device, is_image=True, n_samples=35, eps=0.05)
    run_budget_sweep_15("Real_CODEBRIM_ResNet18", rn18, X_te, y_te, n_cls, device, is_image=True, n_samples=35, eps_atk=0.05)

    dn121 = train_or_load_s2_model(DenseNet121_CODEBRIM, "Real_CODEBRIM_DenseNet121", X_tr, y_tr, in_c, n_cls, device, epochs=25, lr=5e-4)
    evaluate_main_benchmark_table("Real_CODEBRIM_DenseNet121", "session2", dn121, X_te, y_te, n_cls, device, is_image=True, n_samples=35, eps=0.05)
    run_budget_sweep_15("Real_CODEBRIM_DenseNet121", dn121, X_te, y_te, n_cls, device, is_image=True, n_samples=35, eps_atk=0.05)


def worker_gpu1(gpu_id: int):
    device = f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu"
    ucr_specs = [
        ("NATOPS",                 Karim1DFCN,      "Real_NATOPS_Karim1DFCN_6Class"),
        ("UWaveGestureLibraryAll", Abdeljaber1DCNN, "Real_UWave_Abdeljaber1DCNN_8Class"),
        ("CricketX",               Karim1DFCN,      "Real_CricketX_Karim1DFCN_12Class"),
        ("Earthquakes",            Karim1DFCN,      "Real_UCR_Earthquakes_Karim1DFCN_2Class"),
    ]
    for ds_name, model_cls, tag in ucr_specs:
        X_tr, y_tr, X_te, y_te, in_c, n_cls = load_ucr_dataset(ds_name)
        model = train_or_load_s2_model(model_cls, tag, X_tr, y_tr, in_c, n_cls, device, epochs=30)
        evaluate_main_benchmark_table(tag, "session2", model, X_te, y_te, n_cls, device, is_image=False, n_samples=35, eps=0.10)
        run_budget_sweep_15(tag, model, X_te, y_te, n_cls, device, is_image=False, n_samples=35, eps_atk=0.10)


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
    print(f"Session 2 completed in {(time.time() - t0) / 60.0:.2f} minutes.")
