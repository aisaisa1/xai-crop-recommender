# =========================
# 0) FORCE CPU
# =========================
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import warnings
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    message=".*NumPy global RNG.*"
)

import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder, label_binarize
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, roc_auc_score, confusion_matrix
)

import torch
import torch.nn as nn
import torch.optim as optim

# =========================
# 1) Load data
# =========================
DATASET_PATH = r"D:/semester 7/skripsi/code/xai new/data/crop_recommendation/BackupCrop_Recommendation.csv"
df = pd.read_csv(DATASET_PATH)

df.columns = df.columns.str.strip().str.lower()
print("Columns:", df.columns.tolist())

feature_names = ['n','p','k','temperature','humidity','ph','rainfall']
X = df[feature_names].values.astype(np.float32)
y = df['label'].values

le = LabelEncoder()
y_enc = le.fit_transform(y).astype(np.int64)



num_classes = len(np.unique(y_enc))
input_dim = X.shape[1]
device = torch.device("cpu")
softmax = nn.Softmax(dim=1)

# =========================
# 2) Define ANN (PyTorch)
# =========================
class ANN(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, num_classes)
        )
    def forward(self, x):
        return self.net(x)

# =========================
# 3) Train with history (loss + acc)
# =========================
def train_torch_model_with_history(
    X_tr, y_tr, X_val, y_val,
    epochs=500, batch_size=32, lr=1e-3, seed=537,
    patience=40
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = ANN(input_dim, num_classes).to(device)
    criterion = nn.CrossEntropyLoss()

    # 🔥 AdamW instead of Adam
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    X_tr_t = torch.tensor(X_tr, dtype=torch.float32).to(device)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long).to(device)
    X_val_t = torch.tensor(X_val, dtype=torch.float32).to(device)
    y_val_t = torch.tensor(y_val, dtype=torch.long).to(device)

    train_loss_hist, val_loss_hist = [], []
    train_acc_hist,  val_acc_hist  = [], []

    n = X_tr_t.shape[0]

    best_val_loss = np.inf
    patience_ctr = 0
    best_state = None

    # 🔥 LR Scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',
    factor=0.5,
    patience=20
)

    for ep in range(epochs):
        # ===== TRAIN =====
        model.train()
        idx = np.random.permutation(n)
        total_loss = 0.0
        correct = 0
        seen = 0

        for i in range(0, n, batch_size):
            j = idx[i:i+batch_size]
            xb, yb = X_tr_t[j], y_tr_t[j]

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            with torch.no_grad():
                pred_b = torch.argmax(logits, dim=1)
                correct += (pred_b == yb).sum().item()
                seen += yb.size(0)

        train_loss = total_loss / max(1, (n // batch_size))
        train_acc  = correct / max(1, seen)

        train_loss_hist.append(train_loss)
        train_acc_hist.append(train_acc)

        # ===== VALIDATION =====
        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_loss = criterion(val_logits, y_val_t).item()
            val_pred = torch.argmax(val_logits, dim=1)
            val_acc = (val_pred == y_val_t).float().mean().item()

        val_loss_hist.append(val_loss)
        val_acc_hist.append(val_acc)

        # 🔥 Scheduler step
        scheduler.step(val_loss)

        # ===== EARLY STOPPING =====
        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_ctr = 0
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                print(f"Early stopping at epoch {ep+1}")
                break

    # 🔥 Load best model
    if best_state is not None:
        model.load_state_dict(best_state)

    return model, train_loss_hist, val_loss_hist, train_acc_hist, val_acc_hist

def eval_metrics_multiclass(model, X_te, y_te):
    X_te_t = torch.tensor(X_te, dtype=torch.float32).to(device)
    model.eval()
    with torch.no_grad():
        logits = model(X_te_t)
        probs = softmax(logits).cpu().numpy()
        preds = np.argmax(probs, axis=1)

    acc = accuracy_score(y_te, preds)
    prec_macro = precision_score(y_te, preds, average="macro", zero_division=0)
    rec_macro  = recall_score(y_te, preds, average="macro", zero_division=0)
    f1_macro   = f1_score(y_te, preds, average="macro", zero_division=0)

    y_te_bin = label_binarize(y_te, classes=np.arange(num_classes))
    auc_macro = roc_auc_score(y_te_bin, probs, average="macro", multi_class="ovr")

    return acc, prec_macro, rec_macro, f1_macro, auc_macro, preds, probs

# =========================
# 4) Stratified K-Fold (CV)
# =========================
k = 5
skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=537)

fold_scores = []
print(f"\n=== Stratified {k}-Fold CV (macro metrics, NO leakage) ===")

for fold, (tr_idx, te_idx) in enumerate(skf.split(X, y_enc), start=1):
    # RAW split
    X_tr_raw, X_te_raw = X[tr_idx], X[te_idx]
    y_tr, y_te = y_enc[tr_idx], y_enc[te_idx]

    # FIT scaler ONLY on train fold
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr_raw).astype(np.float32)
    X_te = scaler.transform(X_te_raw).astype(np.float32)

    # Internal validation split (from TRAIN ONLY)
    X_tr2, X_val, y_tr2, y_val = train_test_split(
        X_tr, y_tr,
        test_size=0.10,
        random_state=537+fold,
        stratify=y_tr
    )

    model_cv, _, _, _, _ = train_torch_model_with_history(
        X_tr2, y_tr2, X_val, y_val,
        epochs=500, batch_size=32, lr=1e-3, seed=537+fold
    )

    acc, prec, rec, f1, auc, _, _ = eval_metrics_multiclass(model_cv, X_te, y_te)
    fold_scores.append([acc, prec, rec, f1, auc])

    print(f"[Fold {fold}/{k}] "
          f"Acc={acc:.4f} Prec={prec:.4f} Rec={rec:.4f} "
          f"F1={f1:.4f} AUC={auc:.4f}")

fold_scores = np.array(fold_scores)
mean_scores = fold_scores.mean(axis=0)
std_scores  = fold_scores.std(axis=0)

print("\n=== CV Summary (mean ± std, clean) ===")
print(f"Accuracy  : {mean_scores[0]:.6f} ± {std_scores[0]:.6f}")
print(f"Precision : {mean_scores[1]:.6f} ± {std_scores[1]:.6f}")
print(f"Recall    : {mean_scores[2]:.6f} ± {std_scores[2]:.6f}")
print(f"F1-score  : {mean_scores[3]:.6f} ± {std_scores[3]:.6f}")
print(f"ROC-AUC   : {mean_scores[4]:.6f} ± {std_scores[4]:.6f}")

# =========================
# 5) Hold-out Final Model + Learning Curves
#    Ratio: 75% train / 25% test
# =========================
# RAW split
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y_enc,
    test_size=0.25,
    random_state=537,
    stratify=y_enc
)

print("\nHold-out split ratio: 75% train, 25% test")
print("Train:", X_train_raw.shape, "Test:", X_test_raw.shape)

# FIT scaler ONLY on train
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw).astype(np.float32)
X_test  = scaler.transform(X_test_raw).astype(np.float32)

# Internal validation from TRAIN ONLY
X_tr2, X_val, y_tr2, y_val = train_test_split(
    X_train, y_train,
    test_size=0.10,
    random_state=537,
    stratify=y_train
)

model, train_loss_hist, val_loss_hist, train_acc_hist, val_acc_hist = \
    train_torch_model_with_history(
        X_tr2, y_tr2, X_val, y_val,
        epochs=500, batch_size=32, lr=1e-3, seed=537
    )

acc, prec, rec, f1, auc, preds, probs = eval_metrics_multiclass(
    model, X_test, y_test
)

print("\n=== FINAL Hold-out Evaluation (macro, clean) ===")
print(f"Accuracy   : {acc:.6f}")
print(f"Precision  : {prec:.6f}")
print(f"Recall     : {rec:.6f}")
print(f"F1-score   : {f1:.6f}")
print(f"ROC-AUC OVR: {auc:.6f}")

print("\nClassification Report:\n")
print(classification_report(y_test, preds, target_names=le.classes_))

import matplotlib.pyplot as plt
import matplotlib as mpl
import os
import shap

mpl.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
})


import matplotlib.pyplot as plt
import matplotlib as mpl

# =======================
# Global font setting
# =======================
mpl.rcParams['font.family'] = 'Times New Roman'
mpl.rcParams['font.size'] = 11
mpl.rcParams['axes.titlesize'] = 12
mpl.rcParams['axes.labelsize'] = 11
mpl.rcParams['legend.fontsize'] = 10

# =======================
# Learning curve: LOSS
# =======================
plt.figure(figsize=(6, 4))
plt.plot(train_loss_hist, label="Training Loss", color="#fb0264", linewidth=2)
plt.plot(val_loss_hist, label="Validation Loss", color="#027cf4", linewidth=2)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Learning Curve (Loss)")
plt.legend(frameon=False)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("learning_curve_loss.png", dpi=300, bbox_inches="tight")
plt.show()

# =======================
# Learning curve: ACCURACY
# =======================
plt.figure(figsize=(6, 4))
plt.plot(train_acc_hist, label="Training Accuracy", color="#fb0264", linewidth=2)
plt.plot(val_acc_hist, label="Validation Accuracy", color="#027cf4", linewidth=2)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Learning Curve (Accuracy)")
plt.legend(frameon=False)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("learning_curve_accuracy.png", dpi=300, bbox_inches="tight")
plt.show()



# =========================
# 6) Confusion Matrix (paper-ready): raw + normalized
# =========================
def plot_confusion_matrix(cm, labels, title, save_path, normalize=False):
    if normalize:
        cm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1e-12)

    plt.figure(figsize=(10, 9))
    im = plt.imshow(cm, interpolation='nearest')
    plt.title(title)
    plt.colorbar(im, fraction=0.046, pad=0.04)

    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels, rotation=90)
    plt.yticks(tick_marks, labels)

    fmt = ".2f" if normalize else "d"
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j, i, format(cm[i, j], fmt),
                ha="center", va="center",
                fontsize=7,
                color="white" if cm[i, j] > thresh else "black"
            )

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.show()

cm_raw = confusion_matrix(y_test, preds)
plot_confusion_matrix(
    cm_raw, le.classes_,
    title="Confusion Matrix (Raw Counts)",
    save_path="confusion_matrix_raw.png",
    normalize=False
)

plot_confusion_matrix(
    cm_raw, le.classes_,
    title="Confusion Matrix (Normalized)",
    save_path="confusion_matrix_normalized.png",
    normalize=True
)

# =========================
# 7) Table: CV mean ± std vs Hold-out
# =========================
results_table = pd.DataFrame({
    "Metric": ["Accuracy", "Precision(macro)", "Recall(macro)",
               "F1(macro)", "ROC-AUC(macro,OVR)"],
    "CV Mean": mean_scores,
    "CV Std": std_scores,
    "Hold-out": [acc, prec, rec, f1, auc]
})

print("\n=== Summary Table (CV vs Hold-out, clean) ===")
print(results_table)
results_table.to_csv("ann_cv_vs_holdout_summary_clean.csv", index=False)
# =========================
# 8) Permutation Importance vs SHAP (Faithfulness)
# =========================
def predict_proba_np(x_np: np.ndarray) -> np.ndarray:
    x_t = torch.tensor(x_np, dtype=torch.float32).to(device)
    with torch.no_grad():
        logits = model(x_t)
        return softmax(logits).cpu().numpy()

def permutation_importance(X, y, n_repeats=10, seed=42):
    rng = np.random.default_rng(seed)
    baseline_preds = np.argmax(predict_proba_np(X), axis=1)
    baseline_acc = accuracy_score(y, baseline_preds)

    importances = np.zeros(X.shape[1], dtype=float)
    for i in range(X.shape[1]):
        drops = []
        for _ in range(n_repeats):
            X_perm = X.copy()
            perm_idx = rng.permutation(X_perm.shape[0])
            X_perm[:, i] = X_perm[perm_idx, i]
            perm_preds = np.argmax(predict_proba_np(X_perm), axis=1)
            drops.append(baseline_acc - accuracy_score(y, perm_preds))
        importances[i] = float(np.mean(drops))
    return importances

perm_imp = permutation_importance(X_test, y_test, n_repeats=10, seed=42)
perm_df = pd.DataFrame({
    "feature": feature_names,
    "perm_importance_acc_drop": perm_imp
}).sort_values("perm_importance_acc_drop", ascending=False)

print("\n[Permutation Importance] Accuracy drop per feature:\n", perm_df)
perm_df.to_csv("permutation_importance.csv", index=False)

plt.figure(figsize=(8,4))
plt.barh(perm_df["feature"][::-1], perm_df["perm_importance_acc_drop"][::-1])
plt.xlabel("Accuracy drop after permutation")
plt.title("Permutation Importance (Faithfulness baseline)")
plt.tight_layout()
plt.savefig("permutation_importance.png", dpi=300)
plt.show()
# =========================
# 9) SHAP KernelExplainer (GLOBAL + CLASS-WISE + VIOLIN + HEATMAP)
#    - Global overall: bar + beeswarm + violin
#    - Class-wise global (50 sampel/kelas): beeswarm + bar + violin
#    - Heatmap: (1) correlation heatmap per kelas, (2) 2D binned SHAP heatmap (nonlinear pattern)
# =========================
import os
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

OUTDIR = "shap_global"
os.makedirs(OUTDIR, exist_ok=True)

# -------------------------
# Background & Explainer
# -------------------------
bg_size = 200
background = shap.sample(X_train, bg_size, random_state=42)
explainer = shap.KernelExplainer(predict_proba_np, background)

# ============================================================
# A) GLOBAL (class-wise) setup: ambil 50 sampel per kelas
# ============================================================
rng = np.random.default_rng(42)

target_class_names = ["papaya", "mungbean"]   # pastikan sama dengan label asli dataset
n_per_class = 50

# Map nama kelas -> index kelas
name_to_idx = {name: int(np.where(le.classes_ == name)[0][0]) for name in le.classes_}
target_class_idx = {c: name_to_idx[c] for c in target_class_names}

# Ambil index sampel test per kelas (berdasarkan y_test TRUE)
selected_indices = {}
for cname in target_class_names:
    cidx = target_class_idx[cname]
    idx_all = np.where(y_test == cidx)[0]
    if len(idx_all) == 0:
        raise ValueError(f"Tidak ada sampel kelas '{cname}' di test set.")
    take = min(n_per_class, len(idx_all))
    chosen = rng.choice(idx_all, size=take, replace=False)
    selected_indices[cname] = chosen

# Gabungkan jadi X_explain_global (mis. 100 sampel total)
idx_global = np.concatenate([selected_indices[c] for c in target_class_names])
X_explain_global = X_test[idx_global]
y_explain_global = y_test[idx_global]

print("X_explain_global shape:", X_explain_global.shape)
print("Class counts:", {c: len(selected_indices[c]) for c in target_class_names})

# -------------------------
# Hitung SHAP untuk GLOBAL set (sekali saja)
# -------------------------
# nsamples bisa dinaikkan bila kuat komputasi; 300 cukup umum
shap_values = explainer.shap_values(X_explain_global, nsamples=300)

# ---- unify shape -> (samples, features, classes)
if isinstance(shap_values, list):
    sv = np.stack(shap_values, axis=-1)   # (N, F, C)
else:
    sv = np.array(shap_values)
    if sv.ndim == 2:
        sv = sv[..., np.newaxis]

print("SV shape:", sv.shape)  # (N_samples, n_features, n_classes)

# ============================================================
# B) 4.1 GLOBAL OVERALL: bar + beeswarm + violin (agregat 100 sampel)
#    Rules:
#    - Font: Times New Roman (global rcParams)
#    - Global bar color: #027cf4
#    - SHAP bar plot color: #fb0264 (jika ada bar summary_plot)
#    - dpi=300 + bbox_inches="tight"
# ============================================================

import matplotlib as mpl
import matplotlib.pyplot as plt

# Pastikan font global sudah diset (kalau belum ada di atas, aktifkan ini)
mpl.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
})

COLOR_BLUE = "#dae8fc"   # untuk bar global manual (plt.barh)
COLOR_PINK = "#e1d5e7"   # untuk SHAP bar (summary_plot plot_type="bar")

# Mean(|SHAP|) across samples & classes
shap_abs_mean_global = np.mean(np.abs(sv), axis=(0, 2))  # (features,)

imp_global = pd.DataFrame({
    "feature": feature_names,
    "mean_abs_shap": shap_abs_mean_global
}).sort_values("mean_abs_shap", ascending=False)

imp_global.to_csv(os.path.join(OUTDIR, "shap_global_importance_overall.csv"), index=False)

# ---- Global bar (BLUE)
plt.figure(figsize=(8, 4))
plt.barh(
    imp_global["feature"][::-1],
    imp_global["mean_abs_shap"][::-1],
    color=COLOR_BLUE
)
plt.xlabel("Mean(|SHAP|) across samples & classes")
plt.title("Global Feature Importance (SHAP) — Overall")
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "global_importance_overall.png"), dpi=300, bbox_inches="tight")
plt.close()

# ---- Beeswarm overall multi-class:
# Agregasi mean abs antar kelas per sampel → (N,F)
sv_abs_mean_overall = np.mean(np.abs(sv), axis=2)  # (N, F)

plt.figure()
shap.summary_plot(
    sv_abs_mean_overall, X_explain_global,
    feature_names=feature_names,
    show=False
)
plt.title("SHAP Beeswarm — Overall (mean |SHAP| across classes)")
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "beeswarm_overall_meanabs.png"), dpi=300, bbox_inches="tight")
plt.close()

# ---- Violin overall
plt.figure()
shap.summary_plot(
    sv_abs_mean_overall, X_explain_global,
    feature_names=feature_names,
    plot_type="violin",
    show=False
)
plt.title("SHAP Violin — Overall (mean |SHAP| across classes)")
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "violin_overall_meanabs.png"), dpi=300, bbox_inches="tight")
plt.close()

# ============================================================
# C) 4.1 CLASS-WISE GLOBAL: papaya vs mungbean (50 sampel per kelas)
#    Output: beeswarm + bar + violin per kelas
#    Rules:
#    - Beeswarm/Violin: default color map (by feature value)
#    - Bar: color = #fb0264
# ============================================================

for cname in target_class_names:
    cidx = target_class_idx[cname]
    mask = (y_explain_global == cidx)

    X_c = X_explain_global[mask]         # (n_per_class, F)
    sv_c = sv[mask, :, cidx]             # (n_per_class, F) kontribusi untuk kelas yang sama

    # ---- Beeswarm per kelas
    plt.figure()
    shap.summary_plot(
        sv_c, X_c,
        feature_names=feature_names,
        show=False
    )
    plt.title(f"SHAP Beeswarm — Class-wise Global: {cname}")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, f"beeswarm_classwise_{cname}.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # ---- Bar per kelas (PINK)
    plt.figure()
    shap.summary_plot(
        sv_c, X_c,
        feature_names=feature_names,
        plot_type="bar",
        show=False,
        color="#b6019f"
    )
    plt.title(f"SHAP Bar — Class-wise Global: {cname}")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, f"bar_classwise_{cname}.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # ---- Violin per kelas
    plt.figure()
    shap.summary_plot(
        sv_c, X_c,
        feature_names=feature_names,
        plot_type="violin",
        show=False
    )
    plt.title(f"SHAP Violin — Class-wise Global: {cname}")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, f"violin_classwise_{cname}.png"), dpi=300, bbox_inches="tight")
    plt.close()


# ============================================================
# D) HEATMAP 1: Feature Correlation Heatmap (per kelas)
#    (Aman, cepat, menunjukkan relasi antar variabel input)
# ============================================================
for cname in target_class_names:
    cidx = target_class_idx[cname]
    mask = (y_explain_global == cidx)
    X_c = X_explain_global[mask]

    df_c = pd.DataFrame(X_c, columns=feature_names)
    corr = df_c.corr().values

    plt.figure(figsize=(7, 6))
    plt.imshow(corr, interpolation="nearest")
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.xticks(range(len(feature_names)), feature_names, rotation=45, ha="right")
    plt.yticks(range(len(feature_names)), feature_names)
    plt.title(f"Feature Correlation Heatmap — {cname} (scaled features)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, f"heatmap_corr_{cname}.png"), dpi=300)
    plt.close()

# ============================================================
# E) HEATMAP 2: 2D Binned SHAP Heatmap (nonlinear pattern)
#    Contoh: Mean SHAP(humidity) vs rainfall untuk kelas papaya
# ============================================================
def shap_2d_binned_heatmap(
    X_c: np.ndarray,
    sv_c: np.ndarray,
    feature_names: list,
    feat_x: str,
    feat_y: str,
    shap_feat: str,
    title: str,
    save_path: str,
    bins: int = 20
):
    ix = feature_names.index(feat_x)
    iy = feature_names.index(feat_y)
    ishp = feature_names.index(shap_feat)

    x = X_c[:, ix]
    y = X_c[:, iy]
    s = sv_c[:, ishp]

    xbins = np.linspace(np.min(x), np.max(x), bins + 1)
    ybins = np.linspace(np.min(y), np.max(y), bins + 1)

    H = np.full((bins, bins), np.nan, dtype=float)
    C = np.zeros((bins, bins), dtype=int)

    for i in range(bins):
        for j in range(bins):
            m = (
                (x >= xbins[i]) & (x < xbins[i+1]) &
                (y >= ybins[j]) & (y < ybins[j+1])
            )
            if np.any(m):
                H[j, i] = float(np.mean(s[m]))
                C[j, i] = int(np.sum(m))

    plt.figure(figsize=(7, 5))
    plt.imshow(
        H, origin="lower", aspect="auto",
        extent=[xbins[0], xbins[-1], ybins[0], ybins[-1]]
    )
    plt.colorbar(fraction=0.046, pad=0.04, label=f"Mean SHAP({shap_feat})")
    plt.xlabel(f"{feat_x} (scaled)")
    plt.ylabel(f"{feat_y} (scaled)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    # Optional: simpan juga count heatmap biar transparan kepadatan sampel
    plt.figure(figsize=(7, 5))
    plt.imshow(
        C, origin="lower", aspect="auto",
        extent=[xbins[0], xbins[-1], ybins[0], ybins[-1]]
    )
    plt.colorbar(fraction=0.046, pad=0.04, label="Bin sample count")
    plt.xlabel(f"{feat_x} (scaled)")
    plt.ylabel(f"{feat_y} (scaled)")
    plt.title(title + " — Bin Counts")
    plt.tight_layout()
    plt.savefig(save_path.replace(".png", "_counts.png"), dpi=300)
    plt.close()

# contoh 2D heatmap untuk papaya
cname = "papaya"
cidx = target_class_idx[cname]
mask = (y_explain_global == cidx)
X_c = X_explain_global[mask]
sv_c = sv[mask, :, cidx]

shap_2d_binned_heatmap(
    X_c=X_c,
    sv_c=sv_c,
    feature_names=feature_names,
    feat_x="humidity",
    feat_y="rainfall",
    shap_feat="humidity",  # heatmap nilai SHAP untuk humidity
    title="2D Heatmap — Mean SHAP(humidity) vs rainfall (Papaya class)",
    save_path=os.path.join(OUTDIR, "heatmap_2d_shap_humidity_vs_rainfall_papaya.png"),
    bins=20
)

print("✅ Saved: bar + beeswarm + violin + heatmaps to:", OUTDIR)
