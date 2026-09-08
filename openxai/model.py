# openxai/model.py  (TAMBAHKAN / UPDATE bagian ini)

import os
import pickle
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
# =========================
# Custom Crop ANN (7 fitur, multiclass)
# Arsitektur PERSIS sama dengan training:
# 7 -> 128 -> 64 -> num_classes 
# Dropout: 0.2 -> 0.1 (SAMA PERSIS!)
# =========================
class CropANN(nn.Module):
    def __init__(self, input_dim: int, num_classes: int):
        super().__init__()
        self.name = "CropANN"
        self.abbrv = "crop_ann"

        self.scaler = None
        self.label_encoder = None
        self.feature_names = None

        # ⚠️ HARUS SAMA PERSIS dengan training!
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),      # ← SAMA: 0.2 (bukan 0.3!)
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.1),      # ← SAMA: 0.1 (bukan 0.2!)
            nn.Linear(64, num_classes)
        )

    def _preprocess(self, x):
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
        
        # Penting untuk Captum: require_grad=True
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


# =========================
# LoadModel dengan FIX PyTorch 2.6+
# =========================
def LoadModel(data_name: str, ml_model, pretrained: bool = True):
    """
    Loader untuk OpenXAI dengan support PyTorch 2.6+
    """
    if not pretrained:
        raise NotImplementedError("Hanya mendukung pretrained=True.")

    if data_name != "crop_recommendation" or ml_model != "crop_ann":
        raise NotImplementedError("Hanya mendukung crop_recommendation + crop_ann.")

    base_dir = os.path.dirname(__file__)
    project_root = os.path.dirname(base_dir)

    model_path = os.path.join(project_root, "models", "pretrained", "ann_crop_recommendation.pt")
    data_dir = os.path.join(project_root, "data", "crop_recommendation")

    scaler_path = os.path.join(data_dir, "scaler.pkl")
    encoder_path = os.path.join(data_dir, "label_encoder.pkl")
    feat_path = os.path.join(data_dir, "feature_names.pkl")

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
    
    # 🔧 FIX PYTORCH 2.6+: tambahkan weights_only=False
    try:
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    except TypeError:
        # Fallback untuk PyTorch < 2.6 yang tidak punya weights_only
        checkpoint = torch.load(model_path, map_location="cpu")
    
    # Handle both formats: checkpoint dict atau state_dict langsung
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
        
    model.eval()

    model.scaler = scaler
    model.label_encoder = le
    model.feature_names = feature_names

    return model