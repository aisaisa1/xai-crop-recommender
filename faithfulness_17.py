# evaluate_stability_multi_std.py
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
# 0) SETUP
# =========================
data_name  = "crop_recommendation"
model_name = "crop_ann"
n_test     = 100

methods = ["control", "grad", "ig", "itg", "sg", "shap"]
metrics = ["RIS", "RRS", "ROS"]

# MULTIPLE STD VALUES - INI YANG BARU!
std_values = [0.02, 0.03, 0.6, 0.2, 0.3, 0.4]

seed = 42
n_jobs = 1

# =========================
# Helpers (sama seperti sebelumnya)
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
        # DITINGKATKAN untuk stabilitas lebih baik
        param_dict.update({"n_samples": 500, "model_impl": "torch", "seed": seed})

    return param_dict

def sanity_check_perturb(perturb_method, x0, feature_types, std_used, n_samples=20):
    x0 = x0.detach().float()
    mask_none_static = torch.zeros(x0.numel(), dtype=torch.bool)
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
# 1) LOAD CONFIG (opsional)
# =========================
cfg_path = "experiment_config.json"
num_samples = 500      # Ditingkatkan untuk stabilitas
n_perturbations = 100  # Ditingkatkan untuk stabilitas
p_norm = 2

if os.path.exists(cfg_path):
    cfg = utils.load_config(cfg_path)
    try:
        stab_cfg = cfg["evaluators"]["stability_metrics"]
        num_samples     = int(stab_cfg.get("n_samples", num_samples))
        n_perturbations = int(stab_cfg.get("n_perturbations", n_perturbations))
        p_norm          = stab_cfg.get("p_norm", p_norm)
        seed            = int(stab_cfg.get("seed", seed))
        n_jobs          = stab_cfg.get("n_jobs", n_jobs)
        
        # Override std_values jika ada di config
        if "std_values" in stab_cfg:
            std_values = stab_cfg["std_values"]
    except Exception:
        pass

    try:
        data_name  = cfg["data_names"][0]
        model_name = cfg["model_names"][0]
        n_test     = int(cfg.get("n_test_samples", n_test))
        methods = [m for m in cfg.get("methods", methods) if m.lower() != "lime"]
    except Exception:
        pass


# =========================
# 2) DATA LOADER
# =========================
print(f"\n{'='*80}")
print(f"LOADING DATA: {data_name}")
print(f"{'='*80}")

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
print(f"\nLOADING MODEL: {model_name}")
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

# Output folder
metrics_folder = f"metric_evals/{model_name}_{data_name}/"
utils.make_directory(metrics_folder)


# =========================
# 5) MAIN LOOP: MULTIPLE STD VALUES
# =========================
# Dictionary untuk menyimpan hasil: {metric: {method: {std: score}}}
all_results = {metric: {method: {} for method in methods} for metric in metrics}
detailed_results = []

total_start_time = time.time()

for std_idx, std_perturb in enumerate(std_values):
    print(f"\n{'#'*80}")
    print(f"# STD VALUE: {std_perturb} ({std_idx+1}/{len(std_values)})")
    print(f"{'#'*80}")
    
    # Buat perturb method untuk std ini
    perturb_method = get_perturb_method(std=std_perturb, data_name=data_name)
    
    # Sanity check (hanya untuk std pertama agar tidak terlalu banyak output)
    if std_idx == 0:
        sanity_check_perturb(perturb_method, inputs[0], feature_types, std_perturb, n_samples=20)
    
    # Param string untuk naming file
    param_str = f"_std_{std_perturb}_ns_{num_samples}_np_{n_perturbations}_p_{p_norm}_seed_{seed}"
    
    # Loop methods
    for method_idx, method in enumerate(methods):
        print(f"\n{'-'*70}")
        print(f"METHOD: {method.upper()} [{method_idx+1}/{len(methods)}]")
        print(f"{'-'*70}")
        
        # Build explainer (sekali per method per std)
        exp_params = build_param_dict_for_method(method, X_train_tensor, seed)
        explainer = Explainer(method, model, exp_params)
        
        # Compute explanations
        explanations = compute_explanations(explainer, inputs, pred_classes)
        if isinstance(explanations, np.ndarray):
            explanations = torch.from_numpy(explanations)
        explanations = explanations.detach()
        
        # Loop metrics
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
            
            print(f"  {method:>7s} | {metric}: {mean_score:.6f} ± {std_err:.6f} (valid={n_valid}/{len(scores)})")
            
            # Save npy per metric-method-std
            out_npy = os.path.join(metrics_folder, f"{metric}_{method}_{n_test}{param_str}.npy")
            np.save(out_npy, scores)
            
            # Store hasil untuk CSV akhir
            all_results[metric][method][std_perturb] = float(mean_score) if mean_score is not None else np.nan
            
            # Store detailed results
            detailed_results.append({
                "method": method,
                "metric": metric,
                "std": float(std_perturb),
                "mean": float(mean_score) if mean_score is not None else np.nan,
                "stderr": float(std_err),
                "valid": n_valid,
                "total": int(len(scores)),
                "n_samples": int(num_samples),
                "n_perturbations": int(n_perturbations),
                "p_norm": float(p_norm),
                "seed": int(seed)
            })


# =========================
# 6) GENERATE CSV PER METRIC
# =========================
print(f"\n{'='*80}")
print("GENERATING CSV FILES PER METRIC")
print(f"{'='*80}")

csv_folder = os.path.join(metrics_folder, "stability_tables")
os.makedirs(csv_folder, exist_ok=True)

for metric in metrics:
    # Buat DataFrame dari hasil
    df = pd.DataFrame(all_results[metric]).T  # Transpose: rows=methods, cols=std_values
    
    # Urutkan kolom berdasarkan std value
    df = df[sorted(df.columns)]
    
    # Format ke scientific notation (2 desimal)
    df_formatted = df.applymap(lambda x: f"{x:.2E}" if pd.notna(x) else "N/A")
    
    # Simpan CSV
    output_file = os.path.join(csv_folder, f"{metric}_stability.csv")
    df_formatted.to_csv(output_file, index_label='Method')
    
    print(f"\n✓ Saved: {output_file}")
    print(f"\n{metric} Stability Table:")
    print(df_formatted)
    print()


# =========================
# 7) SAVE DETAILED SUMMARY
# =========================
# Save detailed results (semua kombinasi method-metric-std)
detailed_csv = os.path.join(metrics_folder, f"stability_detailed_summary.csv")
df_detailed = pd.DataFrame(detailed_results)
df_detailed.to_csv(detailed_csv, index=False)
print(f"✓ Detailed summary saved: {detailed_csv}")


# =========================
# 8) FINAL SUMMARY
# =========================
total_time = time.time() - total_start_time
print(f"\n{'='*80}")
print("FINAL SUMMARY")
print(f"{'='*80}")
print(f"Total std values tested: {len(std_values)}")
print(f"STD values: {std_values}")
print(f"Methods: {methods}")
print(f"Metrics: {metrics}")
print(f"Total time: {int(total_time)}s ({total_time/60:.2f} min)")
print(f"\nCSV files saved in: {csv_folder}")
print(f"  - {metrics[0]}_stability.csv")
print(f"  - {metrics[1]}_stability.csv")
print(f"  - {metrics[2]}_stability.csv")
print(f"\n✅ ALL DONE!")
print(f"{'='*80}\n")