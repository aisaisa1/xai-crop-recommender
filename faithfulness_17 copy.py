# evaluate_stability_16.py
import warnings
warnings.filterwarnings("ignore")

import os
import time
import numpy as np
import torch
import pandas as pd
import openxai.experiment_utils as utils

from openxai.model import LoadModel
from openxai.dataloader import ReturnLoaders
from openxai.explainer import Explainer
from openxai.evaluator import Evaluator
from openxai.explainers.perturbation_methods import get_perturb_method


# =========================
# 0) SETUP (default fallback)
# =========================
data_name  = "crop_recommendation"
model_name = "crop_ann"
n_test     = 100

methods = ["control", "grad", "ig", "itg", "sg", "shap"]
metrics = ["RIS", "RRS", "ROS"]

seed = 42
n_jobs = 1

# =========================
# Helpers
# =========================
def get_X_train_tensor(trainloader) -> torch.FloatTensor:
    ds = trainloader.dataset
    if hasattr(ds, "tensors") and len(ds.tensors) >= 1:
        Xtr = ds.tensors[0]
    else:
        Xtr = torch.stack([ds[i][0] for i in range(len(ds))])
    return Xtr.float()

def get_feature_types_from_inputs(inputs: torch.Tensor):
    return ["c"] * inputs.shape[1]

def compute_explanations(explainer, inputs, pred_classes):
    try:
        return explainer.get_explanations(inputs, pred_classes)
    except TypeError:
        return explainer.get_explanations(inputs)

def build_param_dict_for_method(method: str, X_train_tensor: torch.Tensor, seed: int):
    param_dict = {"X_train": X_train_tensor}

    if method == "control":
        param_dict.update({"seed": seed})
    elif method == "grad":
        param_dict.update({"absolute_value": False})
    elif method == "sg":
        param_dict.update({"n_samples": 500, "standard_deviation": 0.4, "seed": seed})
    elif method == "ig":
        param_dict.update({"method": "gausslegendre", "multiply_by_inputs": False})
    elif method == "shap":
        param_dict.update({"n_samples": 200, "model_impl": "torch", "seed": seed})

    return param_dict

def sanity_check_perturb(perturb_method, x0, feature_types, std_used, n_samples=20):
    """
    Pastikan perturbation benar-benar mengubah input.
    Kita perturb ALL fitur (mask=False semua) agar perubahan pasti terlihat.
    """
    x0 = x0.detach().float()
    mask_none_static = torch.zeros(x0.numel(), dtype=torch.bool)  # perturb semua fitur
    x_pert = perturb_method.get_perturbed_inputs(
        original_sample=x0,
        feature_mask=mask_none_static,
        num_samples=n_samples,
        feature_metadata=feature_types
    )
    max_dx = (x_pert - x0).abs().max().item()
    print(f"\n===== SANITY CHECK (std={std_used}) =====")
    print("x0 shape:", tuple(x0.shape), "x_pert shape:", tuple(x_pert.shape))
    print("max |x_pert - x0| =", max_dx)
    print("========================================\n")


# =========================
# 1) LOAD CONFIG (opsional tapi recommended)
# =========================
cfg_path = "experiment_config.json"
cfg = None
if os.path.exists(cfg_path):
    cfg = utils.load_config(cfg_path)

    # ambil parameter stability dari config (kalau ada)
    try:
        stab_cfg = cfg["evaluators"]["stability_metrics"]
        std_perturb     = float(stab_cfg.get("std", 0.4))
        num_samples     = int(stab_cfg.get("n_samples", 200))
        n_perturbations = int(stab_cfg.get("n_perturbations", 50))
        p_norm          = stab_cfg.get("p_norm", 2)
        seed            = int(stab_cfg.get("seed", seed))
        n_jobs          = stab_cfg.get("n_jobs", n_jobs)
    except Exception:
        std_perturb, num_samples, n_perturbations, p_norm = 0.4, 200, 50, 2

    # kalau mau override dari config bagian atas
    try:
        data_name  = cfg["data_names"][0]
        model_name = cfg["model_names"][0]
        n_test     = int(cfg.get("n_test_samples", n_test))
        # skip lime otomatis
        methods = [m for m in cfg.get("methods", methods) if m.lower() != "lime"]
    except Exception:
        pass
else:
    # fallback manual kalau tidak ada config
    std_perturb, num_samples, n_perturbations, p_norm = 0.4, 200, 50, 2


# =========================
# 2) DATA LOADER
# =========================
trainloader, testloader = ReturnLoaders(
    data_name=data_name,
    download=False,
    batch_size=n_test,
    scaler="standard"
)

inputs, labels = next(iter(testloader))
inputs = inputs.float()
labels = labels.type(torch.int64)
print("inputs:", inputs.shape, "labels:", labels.shape)

# =========================
# 3) LOAD MODEL
# =========================
model = LoadModel(data_name=data_name, ml_model=model_name, pretrained=True)
model.eval()

with torch.no_grad():
    probs = model(inputs)
    pred_classes = probs.argmax(dim=-1)

print("pred_classes:", pred_classes.shape)

# =========================
# 4) SHARED CONTEXT
# =========================
X_train_tensor = get_X_train_tensor(trainloader)
feature_types  = get_feature_types_from_inputs(inputs)
perturb_method = get_perturb_method(std=std_perturb, data_name=data_name)

# sanity check: apakah std beneran ngaruh ke input perturbed
sanity_check_perturb(perturb_method, inputs[0], feature_types, std_perturb, n_samples=20)

# output folder ala OpenXAI
metrics_folder = f"metric_evals/{model_name}_{data_name}/"
utils.make_directory(metrics_folder)

# buat param string yang NGIKUTIN std (biar file beda per std)
param_str = f"_std_{std_perturb}_ns_{num_samples}_np_{n_perturbations}_p_{p_norm}_seed_{seed}"

# =========================
# 5) RUN ALL METHODS x METRICS
# =========================
results = []
start_time = time.time()

for method in methods:
    print(f"\n{'='*70}\nMETHOD: {method.upper()}\n{'='*70}")

    exp_params = build_param_dict_for_method(method, X_train_tensor, seed)
    explainer = Explainer(method, model, exp_params)

    # optional debug
    explanations = compute_explanations(explainer, inputs, pred_classes)
    if isinstance(explanations, np.ndarray):
        explanations = torch.from_numpy(explanations)
    explanations = explanations.detach()
    print("explanations:", tuple(explanations.shape))

    for metric in metrics:
        evaluator = Evaluator(model, metric)

        kwargs = {
            "explainer": explainer,
            "inputs": inputs.float(),
            "model": model,
            "perturb_method": perturb_method,
            "feature_metadata": feature_types,
            "metric": metric,
            "p_norm": p_norm,
            "n_samples": num_samples,
            "n_perturbations": n_perturbations,
            "seed": seed,
            "n_jobs": n_jobs
        }

        scores, mean_score = evaluator.evaluate(**kwargs)
        scores = np.asarray(scores, dtype=float)

        valid = np.isfinite(scores)
        n_valid = int(valid.sum())
        std_err = (np.nanstd(scores) / np.sqrt(n_valid)) if n_valid > 1 else 0.0

        print(f"{method:>7s} | {metric}: {mean_score:.6f} ± {std_err:.6f} (valid={n_valid}/{len(scores)})")

        # save npy per metric-method (biar kebaca kayak PGI/PGU)
        out_npy = os.path.join(metrics_folder, f"{metric}_{method}_{n_test}{param_str}.npy")
        np.save(out_npy, scores)

        results.append({
            "method": method,
            "metric": metric,
            "mean": float(mean_score) if mean_score is not None else np.nan,
            "stderr": float(std_err),
            "valid": n_valid,
            "total": int(len(scores)),
            "std": float(std_perturb),
            "n_samples": int(num_samples),
            "n_perturbations": int(n_perturbations),
            "p_norm": float(p_norm),
            "seed": int(seed)
        })

# =========================
# 6) SAVE SUMMARY CSV
# =========================
out_csv = os.path.join(metrics_folder, f"stability_summary_{n_test}{param_str}.csv")
df = pd.DataFrame(results)
df.to_csv(out_csv, index=False)

print("\n✅ Done. Saved:", out_csv)
print(df.pivot(index="method", columns="metric", values="mean"))
print(f"\nTotal time: {int(time.time()-start_time)}s")
