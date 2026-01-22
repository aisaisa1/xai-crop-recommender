# pgipgu.py
# Evaluate PGI / PGU using OpenXAI saved explanations
# (format & flow mengikuti script milikmu)

import numpy as np
import time
import copy
import warnings; warnings.filterwarnings("ignore")

import torch
import pandas as pd
import openxai.experiment_utils as utils

from openxai.model import LoadModel
from openxai.dataloader import ReturnTrainTestX
from openxai.evaluator import Evaluator, prediction_metrics
from openxai.explainers.perturbation_methods import get_perturb_method


# =========================================================
# PATCH 1: convert_k_to_int biar robust (tidak None)
# =========================================================
_old_convert_k_to_int = utils.convert_k_to_int

def convert_k_to_int_fixed(k, n_features):
    if isinstance(k, torch.Tensor):
        k = k.item()
    if isinstance(k, np.generic):  # np.int64/float64/...
        k = k.item()

    if k is None:
        raise ValueError("k is None after normalization")

    # allow fractional k
    if isinstance(k, float) and 0 < k <= 1:
        return int(np.ceil(k * n_features))

    return int(k)

utils.convert_k_to_int = convert_k_to_int_fixed


# =========================================================
# Wrapper untuk multiclass:
# output (N,1) = score(prob) pada kelas prediksi awal dari x0
# Ini bikin PGI/PGU meaningful & biasanya tidak 0.
# =========================================================
class PredClassScoreWrapper(torch.nn.Module):
    def __init__(self, base_model, cls_idx: int):
        super().__init__()
        self.base = base_model
        self.cls_idx = int(cls_idx)
        self.name  = getattr(base_model, "name", "predclass_wrapper")
        self.abbrv = getattr(base_model, "abbrv", "ann")

    def forward(self, x):
        out = self.base(x)  # expected (N,C) probs for crop_ann
        if out.dim() == 2 and out.shape[1] > 1:
            return out[:, self.cls_idx:self.cls_idx+1]  # (N,1)
        if out.dim() == 1:
            return out.unsqueeze(1)
        return out


# =========================================================
# Sanity check perturbation: memastikan perturb mengubah input & output
# =========================================================
def sanity_check_perturb(model_for_pred, perturb_method, X_test, feature_metadata, k=3, n_samples=20):
    x = X_test[0].clone().float()  # (n_feat,)
    n_feat = x.numel()

    mask = torch.zeros(n_feat, dtype=torch.bool)
    mask[:min(k, n_feat)] = True  # perturb k fitur pertama (sekadar cek)

    x_pert = perturb_method.get_perturbed_inputs(
        original_sample=x,
        feature_mask=mask,
        num_samples=n_samples,
        feature_metadata=feature_metadata
    )

    max_dx = (x_pert - x).abs().max().item()

    with torch.no_grad():
        y0 = model_for_pred(x.view(1, -1))
        y1 = model_for_pred(x_pert)

    max_dy = (y1 - y0).abs().max().item()

    print("\n===== SANITY CHECK =====")
    print("x shape:", tuple(x.shape), "x_pert shape:", tuple(x_pert.shape))
    print("max |x_pert - x| =", max_dx)
    print("y0 =", y0.flatten().cpu().numpy()[:5])
    print("y1(first5) =", y1[:5].flatten().cpu().numpy())
    print("max |y1 - y0| =", max_dy)
    print("========================\n")


def _construct_param_dict_pred(config, metric, model_name, data_name, method,
                              n_test_samples, X_test, feature_metadata):
    """
    Prediction metrics PGI/PGU:
    - load explanations dari folder 'explanations/...'
    - tambah inputs, perturb_method, feature_metadata
    - std dihapus setelah dipakai
    - k di-override agar tidak 0
    """
    p_dict = copy.deepcopy(config['evaluators']['prediction_metrics'])
    p_str  = utils.construct_param_string(p_dict)

    p_dict['inputs'] = X_test
    p_dict['explanations'] = utils.load_parameterized_file(
        f'explanations/{model_name}_{data_name}/{method}_{n_test_samples}',
        config['explainers'][method]
    )

    # perturb
    std_from_cfg = p_dict.get('std', 0.1)
    p_dict['perturb_method'] = get_perturb_method(std_from_cfg, data_name)
    p_dict['feature_metadata'] = feature_metadata
    if 'std' in p_dict:
        del p_dict['std']

    # ===== FIX: k jangan 0 =====
    k_override = 3  # <-- ubah sesuai kebutuhan
    p_dict['k'] = int(k_override)
    if p_dict['k'] <= 0:
        p_dict['k'] = 1

    # rapihin tipe
    if 'n_samples' in p_dict:
        p_dict['n_samples'] = int(p_dict['n_samples'])
    if 'seed' in p_dict:
        p_dict['seed'] = int(p_dict['seed'])
    if 'n_jobs' in p_dict and p_dict['n_jobs'] is not None:
        p_dict['n_jobs'] = int(p_dict['n_jobs'])

    return p_dict, p_str


if __name__ == '__main__':
    # =========================
    # LOAD CONFIG
    # =========================
    config = utils.load_config('experiment_config.json')

    model_names = config['model_names']
    data_names  = config['data_names']
    methods     = config['methods']
    n_test_samples = config['n_test_samples']

    # hanya PGI/PGU
    metrics = [m for m in config['metrics'] if m in ['PGI', 'PGU']]
    if len(metrics) == 0:
        metrics = ['PGI', 'PGU']

    # skip LIME (karena file explanation tidak ada)
    methods = [m for m in methods if m.lower() != "lime"]

    exp_num, num_exps = 1, len(model_names) * len(data_names) * len(methods)
    start_time = time.time()

    # penampung hasil untuk tabel gabungan
    rows = []

    # =========================
    # MAIN LOOP
    # =========================
    for model_name in model_names:
        start_time_model = time.time()

        for data_name in data_names:
            start_time_data = time.time()

            metrics_folder_name = f'metric_evals/{model_name}_{data_name}/'
            utils.make_directory(metrics_folder_name)

            # Load data
            X_train, X_test, feature_metadata = ReturnTrainTestX(
                data_name,
                n_test=n_test_samples,
                float_tensor=True,
                return_feature_metadata=True
            )

            # ===== IMPORTANT: untuk crop tabular numerik, paksa metadata continuous =====
            feature_metadata = ["c"] * X_test.shape[1]

            # Load base model
            base_model = LoadModel(data_name, model_name)
            base_model.eval()

            # Tentukan kelas referensi (kelas prediksi pada sampel pertama)
            with torch.no_grad():
                y0_full = base_model(X_test[:1].float())  # (1,C)
                cls_ref = int(torch.argmax(y0_full, dim=1).item())

            # Model wrapper untuk PGI/PGU: skor kelas prediksi awal
            model_for_pred = PredClassScoreWrapper(base_model, cls_idx=cls_ref)
            model_for_pred.eval()

            # sanity check perturbation sekali per dataset
            tmp_pm = get_perturb_method(config['evaluators']['prediction_metrics'].get('std', 0.1), data_name)
            sanity_check_perturb(model_for_pred, tmp_pm, X_test, feature_metadata, k=3, n_samples=20)

            # Loop methods
            for method in methods:
                now = time.time()
                print(
                    f"Model: {model_name}, Data: {data_name}, Explainer: {method} "
                    f"({exp_num}/{num_exps}) "
                    f"{int(now - start_time)}s total, {int(now - start_time_model)}s on model, "
                    f"{int(now - start_time_data)}s on dataset)"
                )
                exp_num += 1

                for metric in metrics:
                    if metric not in prediction_metrics:
                        continue

                    evaluator = Evaluator(model_for_pred, metric=metric)

                    param_dict, param_str = _construct_param_dict_pred(
                        config, metric, model_name, data_name, method,
                        n_test_samples, X_test, feature_metadata
                    )

                    print(f"DEBUG {metric} k={param_dict['k']}, n_samples={param_dict.get('n_samples')}, seed={param_dict.get('seed')}")

                    score, mean_score = evaluator.evaluate(**param_dict)

                    score = np.asarray(score, dtype=float)
                    std_err = np.std(score) / np.sqrt(len(score)) if len(score) > 1 else 0.0

                    print(f"{metric}: {mean_score:.6f} \u00B1 {std_err:.6f}")

                    # simpan .npy seperti biasa
                    np.save(
                        metrics_folder_name + f'{metric}_{method}_{n_test_samples}{param_str}.npy',
                        score
                    )

                    # simpan row ringkasan untuk CSV gabungan
                    rows.append({
                        "model": model_name,
                        "data": data_name,
                        "method": method,
                        "metric": metric,
                        "mean": float(mean_score),
                        "stderr": float(std_err),
                        "k": int(param_dict["k"]),
                        "n_samples": int(param_dict.get("n_samples", -1)),
                        "seed": int(param_dict.get("seed", -1)) if param_dict.get("seed", None) is not None else -1,
                        "n": int(len(score))
                    })
                    print()

            # =========================
            # BUAT TABEL GABUNGAN per (model, data)
            # =========================
            df = pd.DataFrame(rows)
            df_md = df[(df["model"] == model_name) & (df["data"] == data_name)].copy()

            # pivot mean & stderr
            mean_piv = df_md.pivot(index="method", columns="metric", values="mean").reset_index()
            se_piv   = df_md.pivot(index="method", columns="metric", values="stderr").reset_index()

            # rename kolom
            mean_piv = mean_piv.rename(columns={"PGI": "PGI_mean", "PGU": "PGU_mean"})
            se_piv   = se_piv.rename(columns={"PGI": "PGI_stderr", "PGU": "PGU_stderr"})

            # merge jadi satu tabel: method, PGI_mean, PGU_mean, PGI_stderr, PGU_stderr
            merged = pd.merge(mean_piv, se_piv, on="method", how="outer")

            # urut kolom sesuai request
            col_order = ["method", "PGI_mean", "PGU_mean", "PGI_stderr", "PGU_stderr"]
            for c in col_order:
                if c not in merged.columns:
                    merged[c] = np.nan
            merged = merged[col_order].sort_values("method").reset_index(drop=True)

            out_csv = metrics_folder_name + "pred_faithfulness_pgi_pgu_table.csv"
            merged.to_csv(out_csv, index=False)

            print("\n=== COMBINED TABLE (saved) ===")
            print(merged)
            print("✅ Saved:", out_csv)
