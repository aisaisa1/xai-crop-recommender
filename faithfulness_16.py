# evaluate_16.py
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch

from openxai.model import LoadModel
from openxai.dataloader import ReturnLoaders
from openxai.explainer import Explainer
from openxai.evaluator import Evaluator, stability_metrics
from openxai.explainers.perturbation_methods import get_perturb_method

# =========================
# 0) SETUP
# =========================
data_name  = "crop_recommendation"
model_name = "crop_ann"

# batch size yang dievaluasi (ambil 1 batch dari testloader)
n_test = 100

# methods yang kamu sudah berhasil (LIME skip)
methods = ["control", "grad", "ig", "itg", "sg", "shap"]

# metrics stability yang mau dihitung
metrics = ["RIS", "RRS", "ROS"]

# evaluator params (sesuai config kamu)
std_perturb     = 0.1
num_samples     = 200
n_perturbations = 50
seed            = 42
n_jobs          = 1   # 1 aman; kalau support parallel bisa -1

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
    # dataset kamu tabular numerik semua -> continuous
    return ["c"] * inputs.shape[1]

def compute_explanations(explainer, inputs, pred_classes):
    # beda method beda signature
    try:
        return explainer.get_explanations(inputs, pred_classes)
    except TypeError:
        return explainer.get_explanations(inputs)

def build_param_dict_for_method(method: str, X_train_tensor: torch.Tensor, seed: int):
    # OpenXAI wrapper kamu baca X_train untuk SHAP (dan bisa juga method lain)
    param_dict = {"X_train": X_train_tensor}

    if method == "control":
        param_dict.update({"seed": seed})

    elif method == "grad":
        param_dict.update({"absolute_value": False})

    elif method == "sg":
        param_dict.update({"n_samples": 500, "standard_deviation": 0.1, "seed": seed})

    elif method == "ig":
        # dibaca oleh wrapper Explainer() kamu (bukan __init__ captum)
        param_dict.update({"method": "gausslegendre", "multiply_by_inputs": False})

    elif method == "shap":
        param_dict.update({"n_samples": 200, "model_impl": "torch", "seed": seed})

    # itg biasanya cukup model saja
    return param_dict

# =========================
# 1) DATA LOADER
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
# 2) LOAD MODEL
# =========================
model = LoadModel(data_name=data_name, ml_model=model_name, pretrained=True)
model.eval()

with torch.no_grad():
    probs = model(inputs)
    pred_classes = probs.argmax(dim=-1)

print("pred_classes:", pred_classes.shape)

# =========================
# 3) SHARED CONTEXT
# =========================
X_train_tensor = get_X_train_tensor(trainloader)
feature_types  = get_feature_types_from_inputs(inputs)
perturb_method = get_perturb_method(std=std_perturb, data_name=data_name)

# =========================
# 4) RUN ALL METHODS x METRICS
# =========================
results = []  # list of dict

for method in methods:
    print(f"\n{'='*70}\nMETHOD: {method.upper()}\n{'='*70}")

    # ---- explainer
    param_dict = build_param_dict_for_method(method, X_train_tensor, seed)
    explainer = Explainer(method, model, param_dict)

    # ---- (optional) compute explanations (buat sanity check / debug)
    explanations = compute_explanations(explainer, inputs, pred_classes)
    if isinstance(explanations, np.ndarray):
        explanations = torch.from_numpy(explanations)
    explanations = explanations.detach()
    print("explanations:", tuple(explanations.shape))

    # ---- evaluate RIS/RRS/ROS
    for metric in metrics:
        evaluator = Evaluator(model, metric)

        # IMPORTANT:
        # eval_relative_stability signature:
        # (explainer, inputs, model, perturb_method, feature_metadata, metric, ...)
        kwargs = {
            "explainer": explainer,
            "inputs": inputs.float(),
            "model": model,
            "perturb_method": perturb_method,
            "feature_metadata": feature_types,  # ['c']*7 (PENTING)
            "metric": metric,
            "p_norm": 2,
            "n_samples": num_samples,
            "n_perturbations": n_perturbations,
            "seed": seed,
            "n_jobs": n_jobs
        }

        scores, mean_score = evaluator.evaluate(**kwargs)
        scores = np.array(scores, dtype=float)

        valid = np.isfinite(scores)
        n_valid = int(valid.sum())

        std_err = np.nan
        if n_valid > 1:
            std_err = np.nanstd(scores) / np.sqrt(n_valid)

        print(f"{method:>7s} | {metric}: {mean_score:.6f} ± {std_err:.6f} (valid={n_valid}/{len(scores)})")

        # simpan
        results.append({
            "method": method,
            "metric": metric,
            "mean": float(mean_score) if mean_score is not None else np.nan,
            "stderr": float(std_err) if np.isfinite(std_err) else np.nan,
            "valid": n_valid,
            "total": int(len(scores))
        })

# =========================
# 5) SAVE SUMMARY
# =========================
out_csv = "stability_summary_16.csv"
import pandas as pd
df = pd.DataFrame(results)
df.to_csv(out_csv, index=False)

print("\n✅ Done. Saved:", out_csv)
print(df.pivot(index="method", columns="metric", values="mean"))
