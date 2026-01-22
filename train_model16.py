# train.py

import os
import pickle
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score

from openxai.model import CropANN  # <-- ini sekarang valid karena LoadModel juga ada di openxai.model

# =========================
# 0) FORCE CPU
# =========================
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
device = torch.device("cpu")

# =========================
# Config
# =========================
DATASET_PATH = r"D:/semester 7/skripsi/code/xai new/data/crop_recommendation/BackupCrop_Recommendation.csv"
feature_names = ['n','p','k','temperature','humidity','ph','rainfall']
PROJECT_ROOT = r"D:\semester 7\skripsi\code\xai new"
SAVE_MODEL_PATH = r"D:\semester 7\skripsi\code\xai new\models\pretrained\ann_crop_recommendation.pt"
SAVE_DATA_DIR   = r"D:\semester 7\skripsi\code\xai new\data\crop_recommendation"

EPOCHS = 100
BATCH_SIZE = 32
LR = 1e-3
SEED = 537

# =========================
# Utils
# =========================
def save_pkl(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)

def train_with_history(model, X_tr, y_tr, X_val, y_val, epochs, batch_size, lr, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    X_tr_t = torch.tensor(X_tr, dtype=torch.float32).to(device)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long).to(device)
    X_val_t = torch.tensor(X_val, dtype=torch.float32).to(device)
    y_val_t = torch.tensor(y_val, dtype=torch.long).to(device)

    n = X_tr_t.shape[0]
    best_val_acc = -1.0
    best_state = None

    for ep in range(epochs):
        model.train()
        idx = np.random.permutation(n)

        for i in range(0, n, batch_size):
            j = idx[i:i+batch_size]
            xb, yb = X_tr_t[j], y_tr_t[j]

            optimizer.zero_grad()
            logits = model.net(xb)  # NOTE: langsung logits head (karena forward CropANN = prob)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

        # val acc
        model.eval()
        with torch.no_grad():
            val_logits = model.net(X_val_t)
            val_pred = torch.argmax(val_logits, dim=1).cpu().numpy()
            val_acc = accuracy_score(y_val, val_pred)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        print(f"Epoch {ep+1}/{epochs} | ValAcc={val_acc:.4f} | Best={best_val_acc:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, best_val_acc

# =========================
# Main
# =========================
if __name__ == "__main__":
    df = pd.read_csv(DATASET_PATH)
    df.columns = df.columns.str.strip().str.lower()

    X = df[feature_names].values.astype(np.float32)
    y = df["label"].values

    le = LabelEncoder()
    y_enc = le.fit_transform(y).astype(np.int64)

    # split holdout (raw)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.25, random_state=SEED, stratify=y_enc
    )

    # scaler fit only on train
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw).astype(np.float32)
    X_test  = scaler.transform(X_test_raw).astype(np.float32)

    # train/val
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.10, random_state=SEED, stratify=y_train
    )

    num_classes = len(np.unique(y_enc))
    input_dim = X_tr.shape[1]

    model = CropANN(input_dim=input_dim, num_classes=num_classes).to(device)

    # train
    model, best_val_acc = train_with_history(
        model, X_tr, y_tr, X_val, y_val,
        epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR, seed=SEED
    )

    # test quick
    model.eval()
    with torch.no_grad():
        X_test_t = torch.tensor(X_test, dtype=torch.float32)
        logits = model.net(X_test_t)
        preds = torch.argmax(logits, dim=1).cpu().numpy()
    test_acc = accuracy_score(y_test, preds)
    print(f"\nHold-out Test Acc: {test_acc:.4f}")

    # save weights
    os.makedirs(os.path.dirname(SAVE_MODEL_PATH), exist_ok=True)
    torch.save(model.state_dict(), SAVE_MODEL_PATH)

    # save artifacts for LoadModel
    os.makedirs(SAVE_DATA_DIR, exist_ok=True)
    save_pkl(scaler, os.path.join(SAVE_DATA_DIR, "scaler.pkl"))
    save_pkl(le,     os.path.join(SAVE_DATA_DIR, "label_encoder.pkl"))
    save_pkl(feature_names, os.path.join(SAVE_DATA_DIR, "feature_names.pkl"))

    print("\n✅ Saved:")
    print(" -", SAVE_MODEL_PATH)
    print(" -", os.path.join(SAVE_DATA_DIR, "scaler.pkl"))
    print(" -", os.path.join(SAVE_DATA_DIR, "label_encoder.pkl"))
    print(" -", os.path.join(SAVE_DATA_DIR, "feature_names.pkl"))
