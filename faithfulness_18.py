# faithfulness_18.py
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
# PATCH: torch.load dengan weights_only=False
# =========================
_original_torch_load = torch.load

def _patched_torch_load(*args, **kwargs):
    kwargs['weights_only'] = False
    return _original_torch_load(*args, **kwargs)

torch.load = _patched_torch_load

# =========================
# 0) SETUP
# =========================
data_name  = "crop_recommendation"
model_name = "crop_ann"
n_test     = 100

methods = ["control", "grad", "ig", "itg", "sg", "shap"]
metrics = ["RIS", "RRS", "ROS"]

std_values = [0.0]   # bisa ditambah jika perlu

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

    if method == "itg":
        param_dict.update({"seed": seed})
    elif method == "grad":
        param_dict.update({"absolute_value": False})
    elif method == "sg":
        param_dict.update({"n_samples": 500, "standard_deviation": 0.4, "seed": seed})
    elif method == "ig":
        param_dict.update({"method": "gausslegendre", "multiply_by_inputs": False})
    elif method == "shap":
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
# 3) LOAD MODEL (MANUAL) dengan pencarian path yang benar
# =========================
print(f"\nLOADING MODEL: {model_name}")

# Definisikan kelas CropANN
import torch.nn as nn

class CropANN(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes)
        )
    
    def forward(self, x):
        return self.net(x)

# Cari file model di beberapa kemungkinan lokasi
possible_paths = [
    f"pretrained_models/{data_name}/{model_name}.pth",
    f"pretrained_models/{data_name}/{model_name}.pt",
    f"models/pretrained/ann_{data_name}.pt",           # <-- ini yang disebut user
    f"models/pretrained/{model_name}_{data_name}.pt",
    f"models/pretrained/{data_name}_{model_name}.pt",
    f"{model_name}.pth",
    f"{model_name}.pt"
]

model_path = None
for path in possible_paths:
    if os.path.exists(path):
        model_path = path
        break

if model_path is None:
    raise FileNotFoundError(f"Model file not found. Tried: {possible_paths}")

print(f"Found model at: {model_path}")

# Hitung input_dim dan num_classes dari data (sebagai fallback)
input_dim = inputs.shape[1]
num_classes = len(torch.unique(labels))
print(f"Data dimensions: input_dim={input_dim}, num_classes={num_classes}")

# Muat checkpoint
checkpoint = torch.load(model_path, map_location=torch.device('cpu'))

# Ekstrak state_dict
if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
    state_dict = checkpoint['model_state_dict']
    # Override jika ada informasi dimensi
    input_dim = checkpoint.get('input_dim', input_dim)
    num_classes = checkpoint.get('num_classes', num_classes)
else:
    state_dict = checkpoint
    print("Checkpoint doesn't contain metadata, using data dimensions.")

print(f"Using input_dim={input_dim}, num_classes={num_classes}")

# Cek shape weight pertama untuk memastikan konsistensi
first_key = next(iter(state_dict.keys()))
print(f"First key: {first_key}, shape: {state_dict[first_key].shape}")

# Buat model
model = CropANN(input_dim, num_classes)
model.load_state_dict(state_dict)
model.eval()
print("Model loaded successfully")

# Hitung prediksi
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
all_results = {metric: {method: {} for method in methods} for metric in metrics}
detailed_results = []

total_start_time = time.time()

for std_idx, std_perturb in enumerate(std_values):
    print(f"\n{'#'*80}")
    print(f"# STD VALUE: {std_perturb} ({std_idx+1}/{len(std_values)})")
    print(f"{'#'*80}")
    
    perturb_method = get_perturb_method(std=std_perturb, data_name=data_name)
    
    if std_idx == 0:
        sanity_check_perturb(perturb_method, inputs[0], feature_types, std_perturb, n_samples=20)
    
    param_str = f"_std_{std_perturb}_ns_{num_samples}_np_{n_perturbations}_p_{p_norm}_seed_{seed}"
    
    for method_idx, method in enumerate(methods):
        print(f"\n{'-'*70}")
        print(f"METHOD: {method.upper()} [{method_idx+1}/{len(methods)}]")
        print(f"{'-'*70}")
        
        exp_params = build_param_dict_for_method(method, X_train_tensor, seed)
        explainer = Explainer(method, model, exp_params)
        
        explanations = compute_explanations(explainer, inputs, pred_classes)
        if isinstance(explanations, np.ndarray):
            explanations = torch.from_numpy(explanations)
        explanations = explanations.detach()
        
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
            
            out_npy = os.path.join(metrics_folder, f"{metric}_{method}_{n_test}{param_str}.npy")
            np.save(out_npy, scores)
            
            all_results[metric][method][std_perturb] = float(mean_score) if mean_score is not None else np.nan
            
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
    df = pd.DataFrame(all_results[metric]).T
    df = df[sorted(df.columns)]
    df_formatted = df.applymap(lambda x: f"{x:.2E}" if pd.notna(x) else "N/A")
    output_file = os.path.join(csv_folder, f"{metric}_stability.csv")
    df_formatted.to_csv(output_file, index_label='Method')
    print(f"\n✓ Saved: {output_file}")
    print(f"\n{metric} Stability Table:")
    print(df_formatted)
    print()

# =========================
# 7) SAVE DETAILED SUMMARY
# =========================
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