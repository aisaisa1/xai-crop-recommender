# openxai/model.py  (TAMBAHKAN / UPDATE bagian ini)

import os
import pickle
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

# =========================
# Custom Crop ANN (7 fitur, multiclass)
# Format arsitektur mengikuti kode kamu:
# 7 -> 128 -> 64 -> num_classes (+ dropout)
# =========================
class CropANN(nn.Module):
    def __init__(self, input_dim: int, num_classes: int):
        super().__init__()
        self.name = "CropANN"
        self.abbrv = "crop_ann"

        self.scaler = None
        self.label_encoder = None
        self.feature_names = None

        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)  # logits
        )

    def _preprocess(self, x):
        # Kalau sudah tensor dari dataloader OpenXAI, jangan diubah jadi numpy (biar graph bisa dipakai Captum)
        if torch.is_tensor(x):
            x_t = x
        else:
            x_np = np.array(x)
            if x_np.ndim == 1:
                x_np = x_np.reshape(1, -1)
            if self.scaler is not None:
                x_np = self.scaler.transform(x_np)
            x_t = torch.tensor(x_np, dtype=torch.float32)

        return x_t.float()

    def predict_with_logits(self, x):
        self.eval()
        x_t = self._preprocess(x)

        # Penting untuk Captum (Grad/IG/SG/ITG):
        # pastikan input require grad (tanpa torch.no_grad)
        if torch.is_tensor(x_t) and not x_t.requires_grad:
            x_t = x_t.detach().clone().requires_grad_(True)

        return self.net(x_t)

    def forward(self, x):
        logits = self.predict_with_logits(x)
        return F.softmax(logits, dim=-1)

    def predict_proba(self, x):
        return self.forward(x).detach().cpu().numpy()

    def predict(self, x, argmax=False):
        probs = self.forward(x).detach().cpu().numpy()
        return probs.argmax(axis=-1) if argmax else probs

    def predict_layer(self, x, hidden_layer_idx=0, post_act=True):
        self.eval()
        x_t = self._preprocess(x)

        # Tidak perlu no_grad khusus di sini, tapi boleh (layer output saja)
        with torch.no_grad():
            if hidden_layer_idx == 0:
                end = 1 if not post_act else 2
                return self.net[:end](x_t)
            elif hidden_layer_idx == 1:
                end = 4 if not post_act else 5
                return self.net[:end](x_t)
            else:
                raise ValueError("hidden_layer_idx hanya 0 atau 1 untuk arsitektur ini.")


# =========================
# LoadModel hook (agar openxai/__init__.py tidak error)
# =========================
def LoadModel(data_name: str, ml_model, pretrained: bool = True):
    """
    Loader untuk OpenXAI. Kita dukung:
      data_name = 'crop_recommendation'
      ml_model  = 'crop_ann'
    Artifacts:
      - models/pretrained/ann_crop_recommendation.pt
      - data/crop_recommendation/scaler.pkl
      - data/crop_recommendation/label_encoder.pkl
      - data/crop_recommendation/feature_names.pkl
    """
    if not pretrained:
        raise NotImplementedError("Hanya mendukung pretrained=True.")

    if data_name != "crop_recommendation" or ml_model != "crop_ann":
        raise NotImplementedError("Hanya mendukung crop_recommendation + crop_ann.")

    # base_dir = .../openxai
    base_dir = os.path.dirname(__file__)

    # project_root = .../ (parent dari folder openxai)
    project_root = os.path.dirname(base_dir)

    # ambil dari project root agar konsisten dengan ReturnTrainTestX / dataloader
    model_path = os.path.join(project_root, "models", "pretrained", "ann_crop_recommendation.pt")
    data_dir   = os.path.join(project_root, "data", "crop_recommendation")


    scaler_path  = os.path.join(data_dir, "scaler.pkl")
    encoder_path = os.path.join(data_dir, "label_encoder.pkl")
    feat_path    = os.path.join(data_dir, "feature_names.pkl")

    for p in [model_path, scaler_path, encoder_path, feat_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"File tidak ditemukan: {p}")

    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
    with open(encoder_path, "rb") as f:
        le = pickle.load(f)
    with open(feat_path, "rb") as f:
        feature_names = pickle.load(f)

    input_dim = len(feature_names)
    num_classes = len(le.classes_)

    model = CropANN(input_dim=input_dim, num_classes=num_classes)
    state = torch.load(model_path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()

    model.scaler = scaler
    model.label_encoder = le
    model.feature_names = feature_names

    return model
