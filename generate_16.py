# generate_explanations.py
import os
import time
import numpy as np
import warnings; warnings.filterwarnings("ignore")

import torch
import openxai.experiment_utils as utils

from openxai.model import LoadModel
from openxai.dataloader import ReturnTrainTestX
from openxai.explainer import Explainer

# ===== FIXED SAVE PATH (SINKRON DENGAN generate_16.py) =====
PROJECT_ROOT = r"D:\semester 7\skripsi\code\xai new"

SAVE_MODEL_PATH = os.path.join(
    PROJECT_ROOT, "models", "pretrained", "ann_crop_recommendation.pt"
)

SAVE_DATA_DIR = os.path.join(
    PROJECT_ROOT, "data", "crop_recommendation"
)


def safe_get_explanations(explainer, method, X_test, predictions):
    """
    OpenXAI kadang beda signature antar method.
    Coba dengan (X_test, predictions) dulu, kalau gagal -> (X_test) saja.
    """
    try:
        return explainer.get_explanations(X_test, predictions)
    except TypeError:
        return explainer.get_explanations(X_test)


if __name__ == '__main__':
    # Load config
    config = utils.load_config('experiment_config.json')
    methods = config['methods']
    n_test_samples = config.get('n_test_samples', 100)

    # string param utk nama file (biar konsisten dgn OpenXAI)
    param_strs = {
        method: utils.construct_param_string(config['explainers'].get(method, {}))
        for method in methods
    }

    start_time = time.time()

    for data_name in config['data_names']:
        for model_name in config['model_names']:

            # Folder output
            folder_name = f'explanations/{model_name}_{data_name}'
            utils.make_directory(folder_name)

            print(f"\nData: {data_name}, Model: {model_name}")

            # Load data (OpenXAI format)
            # float_tensor=True -> return torch.FloatTensor
            X_train, X_test = ReturnTrainTestX(
                data_name,
                n_test=n_test_samples,
                float_tensor=True
            )

            # Load model dari openxai.model.LoadModel (punya kita)
            model = LoadModel(data_name, model_name, pretrained=True)

            # Pastikan model eval + CPU
            model.eval()

            # Predicted class untuk tiap sampel test (dibutuhkan beberapa explainer)
            with torch.no_grad():
                probs = model(X_test)  # forward() harus return probabilities (softmax)
                predictions = probs.argmax(dim=-1)

            # (Opsional) simpan metadata agar gampang debug
            np.save(os.path.join(folder_name, "X_test.npy"), X_test.detach().cpu().numpy())
            np.save(os.path.join(folder_name, "predictions.npy"), predictions.detach().cpu().numpy())

            # Loop methods
            # Loop methods
            for method in methods:
                print(f'Computing explanations for {method} (elapsed: {time.time() - start_time:.2f}s)')

                param_dict = utils.fill_param_dict(method, config['explainers'].get(method, {}), X_train)

                if method == "lime":
                    param_dict["data"] = X_train.detach().cpu().numpy() if torch.is_tensor(X_train) else np.array(X_train)
                    param_dict.pop("categorical_features", None)

                explainer = Explainer(method, model, param_dict)

                explanations = safe_get_explanations(explainer, method, X_test, predictions)

                if hasattr(explanations, "detach"):
                    explanations_np = explanations.detach().cpu().numpy()
                else:
                    explanations_np = np.array(explanations)

                filename = f'{folder_name}/{method}_{n_test_samples}{param_strs[method]}.npy'
                np.save(filename, explanations_np)
                print(f"  ✓ saved: {filename} | shape={explanations_np.shape}")

