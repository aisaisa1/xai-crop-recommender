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
import matplotlib as mpl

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
# Global matplotlib settings
# =========================
mpl.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
})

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

# ✅ TAMBAHAN: Hitung class weights (inverse frequency)
class_counts = np.bincount(y_enc)
class_weights = 1.0 / class_counts
class_weights = class_weights / class_weights.sum() * len(class_weights)
class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32)

print("\n=== Class Distribution ===")
for i, crop in enumerate(le.classes_):
    print(f"{crop}: {class_counts[i]} samples, weight: {class_weights[i]:.4f}")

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
# 3) Train with history + NOISE AUGMENTATION + CLASS WEIGHTS
# =========================
def train_torch_model_with_history(
    X_tr, y_tr, X_val, y_val,
    epochs=500, batch_size=32, lr=1e-3, seed=537,
    patience=40,
    noise_std=0.01,  # ✅ Gaussian noise std for augmentation
    class_weights=None  # ✅ Class weights
):
    """
    Train ANN with:
    - Gaussian noise augmentation (ε~N(0, noise_std²)) on training data only
    - Class weights (inverse frequency) applied to loss function
    - Early stopping with patience
    - Learning rate scheduler (ReduceLROnPlateau)
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = ANN(input_dim, num_classes).to(device)
    
    # ✅ Apply class weights to loss function
    if class_weights is not None:
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
        print(f"Using weighted CrossEntropyLoss with class weights")
    else:
        criterion = nn.CrossEntropyLoss()

    # AdamW with weight decay (L2 regularization)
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

    # LR Scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=20
    )

    print(f"Training with noise_std={noise_std}, epochs={epochs}, batch_size={batch_size}")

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

            # ✅ TAMBAHAN: Add Gaussian noise augmentation (training only)
            # ε ~ N(0, noise_std²) to improve robustness to field measurement variations
            if noise_std > 0:
                noise = torch.randn_like(xb) * noise_std
                xb = xb + noise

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

        # ===== VALIDATION (NO NOISE) =====
        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)  # ← NO noise for validation/test
            val_loss = criterion(val_logits, y_val_t).item()
            val_pred = torch.argmax(val_logits, dim=1)
            val_acc = (val_pred == y_val_t).float().mean().item()

        val_loss_hist.append(val_loss)
        val_acc_hist.append(val_acc)

        # Scheduler step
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

    # Load best model
    if best_state is not None:
        model.load_state_dict(best_state)

    return model, train_loss_hist, val_loss_hist, train_acc_hist, val_acc_hist

def eval_metrics_multiclass(model, X_te, y_te):
    """
    Evaluate model with macro-averaged metrics
    """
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
print(f"\n{'='*60}")
print(f"Stratified {k}-Fold Cross-Validation")
print(f"WITH Gaussian noise augmentation (ε~N(0,0.01²))")
print(f"WITH Class weights (inverse frequency)")
print(f"{'='*60}\n")

for fold, (tr_idx, te_idx) in enumerate(skf.split(X, y_enc), start=1):
    print(f"\n--- Fold {fold}/{k} ---")
    
    # RAW split
    X_tr_raw, X_te_raw = X[tr_idx], X[te_idx]
    y_tr, y_te = y_enc[tr_idx], y_enc[te_idx]

    # FIT scaler ONLY on train fold (prevent data leakage)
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

    # ✅ Train with noise augmentation and class weights
    model_cv, _, _, _, _ = train_torch_model_with_history(
        X_tr2, y_tr2, X_val, y_val,
        epochs=500, batch_size=32, lr=1e-3, seed=537+fold,
        noise_std=0.01,  # ✅ Gaussian noise augmentation
        class_weights=class_weights_tensor  # ✅ Class weights
    )

    acc, prec, rec, f1, auc, _, _ = eval_metrics_multiclass(model_cv, X_te, y_te)
    fold_scores.append([acc, prec, rec, f1, auc])

    print(f"[Fold {fold}] Acc={acc:.4f} Prec={prec:.4f} Rec={rec:.4f} F1={f1:.4f} AUC={auc:.4f}")

fold_scores = np.array(fold_scores)
mean_scores = fold_scores.mean(axis=0)
std_scores  = fold_scores.std(axis=0)

print(f"\n{'='*60}")
print("Cross-Validation Summary (mean ± std)")
print(f"{'='*60}")
print(f"Accuracy  : {mean_scores[0]:.6f} ± {std_scores[0]:.6f}")
print(f"Precision : {mean_scores[1]:.6f} ± {std_scores[1]:.6f}")
print(f"Recall    : {mean_scores[2]:.6f} ± {std_scores[2]:.6f}")
print(f"F1-score  : {mean_scores[3]:.6f} ± {std_scores[3]:.6f}")
print(f"ROC-AUC   : {mean_scores[4]:.6f} ± {std_scores[4]:.6f}")
print(f"{'='*60}\n")

# =========================
# 5) Hold-out Final Model + Learning Curves
# =========================
print(f"\n{'='*60}")
print("Hold-out Final Model Training (75:25)")
print(f"{'='*60}\n")

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y_enc,
    test_size=0.25,
    random_state=537,
    stratify=y_enc
)

print(f"Train samples: {X_train_raw.shape[0]}")
print(f"Test samples: {X_test_raw.shape[0]}\n")

# FIT scaler ONLY on train (prevent data leakage)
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

# ✅ Train final model with noise augmentation and class weights
model, train_loss_hist, val_loss_hist, train_acc_hist, val_acc_hist = \
    train_torch_model_with_history(
        X_tr2, y_tr2, X_val, y_val,
        epochs=500, batch_size=32, lr=1e-3, seed=537,
        noise_std=0.01,  # ✅ Gaussian noise augmentation
        class_weights=class_weights_tensor  # ✅ Class weights
    )

acc, prec, rec, f1, auc, preds, probs = eval_metrics_multiclass(
    model, X_test, y_test
)

print(f"\n{'='*60}")
print("FINAL Hold-out Test Set Evaluation")
print(f"{'='*60}")
print(f"Accuracy   : {acc:.6f}")
print(f"Precision  : {prec:.6f}")
print(f"Recall     : {rec:.6f}")
print(f"F1-score   : {f1:.6f}")
print(f"ROC-AUC OVR: {auc:.6f}")
print(f"{'='*60}\n")

print("Classification Report:\n")
print(classification_report(y_test, preds, target_names=le.classes_))

# =========================
# 6) Learning Curves (Loss & Accuracy)
# =========================
COLOR_PINK = "#fb0264"
COLOR_BLUE = "#027cf4"

# Loss curve
plt.figure(figsize=(6, 4))
plt.plot(train_loss_hist, label="Training Loss", color=COLOR_PINK, linewidth=2)
plt.plot(val_loss_hist, label="Validation Loss", color=COLOR_BLUE, linewidth=2)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Learning Curve (Loss)")
plt.legend(frameon=False)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("learning_curve_loss.png", dpi=300, bbox_inches="tight")
plt.show()

# Accuracy curve
plt.figure(figsize=(6, 4))
plt.plot(train_acc_hist, label="Training Accuracy", color=COLOR_PINK, linewidth=2)
plt.plot(val_acc_hist, label="Validation Accuracy", color=COLOR_BLUE, linewidth=2)
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Learning Curve (Accuracy)")
plt.legend(frameon=False)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("learning_curve_accuracy.png", dpi=300, bbox_inches="tight")
plt.show()

# =========================
# 7) Confusion Matrix (raw + normalized)
# =========================
def plot_confusion_matrix(cm, labels, title, save_path, normalize=False):
    if normalize:
        cm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1e-12)

    plt.figure(figsize=(10, 9))
    im = plt.imshow(cm, interpolation='nearest', cmap='Blues')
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
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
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
# 8) Summary Table: CV vs Hold-out
# =========================
results_table = pd.DataFrame({
    "Metric": ["Accuracy", "Precision(macro)", "Recall(macro)",
               "F1(macro)", "ROC-AUC(macro,OVR)"],
    "CV Mean": mean_scores,
    "CV Std": std_scores,
    "Hold-out": [acc, prec, rec, f1, auc]
})

print("\n=== Summary Table (CV vs Hold-out) ===")
print(results_table)
results_table.to_csv("ann_cv_vs_holdout_summary.csv", index=False)

# =========================
# 9) Permutation Feature Importance (Faithfulness)
# =========================
def predict_proba_np(x_np: np.ndarray) -> np.ndarray:
    """Wrapper for model prediction (for SHAP and PFI)"""
    x_t = torch.tensor(x_np, dtype=torch.float32).to(device)
    with torch.no_grad():
        logits = model(x_t)
        return softmax(logits).cpu().numpy()

def permutation_importance(X, y, n_repeats=10, seed=42):
    """
    Calculate Permutation Feature Importance
    Measures accuracy drop when each feature is permuted
    """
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

print("\n=== Computing Permutation Feature Importance ===")
perm_imp = permutation_importance(X_test, y_test, n_repeats=10, seed=42)
perm_df = pd.DataFrame({
    "feature": feature_names,
    "perm_importance_acc_drop": perm_imp
}).sort_values("perm_importance_acc_drop", ascending=False)

print("\nPermutation Importance (Accuracy drop):\n", perm_df)
perm_df.to_csv("permutation_importance.csv", index=False)

COLOR_BLUE_BAR = "#dae8fc"
plt.figure(figsize=(8,4))
plt.barh(perm_df["feature"][::-1], perm_df["perm_importance_acc_drop"][::-1], color=COLOR_BLUE_BAR)
plt.xlabel("Accuracy drop after permutation")
plt.title("Permutation Importance (Faithfulness)")
plt.tight_layout()
plt.savefig("permutation_importance.png", dpi=300, bbox_inches="tight")
plt.show()

# =========================
# 10) SHAP Analysis (GLOBAL + CLASS-WISE)
# =========================
print("\n=== SHAP Explainability Analysis ===")

OUTDIR = "shap_global"
os.makedirs(OUTDIR, exist_ok=True)

# Background dataset
bg_size = 500  # ✅ Updated to 500
background = shap.sample(X_train, bg_size, random_state=42)
print(f"Background dataset: {bg_size} samples")

# KernelSHAP explainer
explainer = shap.KernelExplainer(predict_proba_np, background)

# Class-wise analysis: 50 samples per class
rng = np.random.default_rng(42)
target_class_names = ["papaya", "mungbean"]
n_per_class = 50

name_to_idx = {name: int(np.where(le.classes_ == name)[0][0]) for name in le.classes_}
target_class_idx = {c: name_to_idx[c] for c in target_class_names}

selected_indices = {}
for cname in target_class_names:
    cidx = target_class_idx[cname]
    idx_all = np.where(y_test == cidx)[0]
    if len(idx_all) == 0:
        raise ValueError(f"No samples for class '{cname}' in test set.")
    take = min(n_per_class, len(idx_all))
    chosen = rng.choice(idx_all, size=take, replace=False)
    selected_indices[cname] = chosen

idx_global = np.concatenate([selected_indices[c] for c in target_class_names])
X_explain_global = X_test[idx_global]
y_explain_global = y_test[idx_global]

print(f"X_explain_global shape: {X_explain_global.shape}")
print(f"Class distribution: {dict(zip(target_class_names, [len(selected_indices[c]) for c in target_class_names]))}")

# Compute SHAP values
print("\nComputing SHAP values (this may take a while)...")
shap_values = explainer.shap_values(X_explain_global, nsamples=500)  # ✅ Updated to 500

# Unify shape
if isinstance(shap_values, list):
    sv = np.stack(shap_values, axis=-1)
else:
    sv = np.array(shap_values)
    if sv.ndim == 2:
        sv = sv[..., np.newaxis]

print(f"SHAP values shape: {sv.shape}")

import matplotlib
matplotlib.rcParams.update({
    'font.family': 'Times New Roman',
    'font.size': 13,
    'axes.titlesize': 15,
    'axes.labelsize': 13,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'figure.dpi': 300,
})

# =========================
# A) GLOBAL OVERALL (mean across all samples & classes)
# =========================
COLOR_BLUE_BAR = "#dae8fc"

shap_abs_mean_global = np.mean(np.abs(sv), axis=(0, 2))

imp_global = pd.DataFrame({
    "feature": feature_names,
    "mean_abs_shap": shap_abs_mean_global
}).sort_values("mean_abs_shap", ascending=False)

imp_global.to_csv(os.path.join(OUTDIR, "shap_global_importance_overall.csv"), index=False)

# Global bar
fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.barh(
    imp_global["feature"][::-1],
    imp_global["mean_abs_shap"][::-1],
    color=COLOR_BLUE_BAR,
    edgecolor='steelblue',
    linewidth=0.8,
    height=0.6
)
# Tambah nilai di ujung bar
for bar, val in zip(bars, imp_global["mean_abs_shap"][::-1]):
    ax.text(bar.get_width() + 0.0002, bar.get_y() + bar.get_height() / 2,
            f'{val:.4f}', va='center', ha='left', fontsize=11,
            fontfamily='Times New Roman')
ax.set_xlabel("Mean(|SHAP|) across samples & classes", fontsize=13,
              fontfamily='Times New Roman')
ax.set_title("Global Feature Importance (SHAP) — Overall", fontsize=15,
             fontweight='bold', fontfamily='Times New Roman')
ax.tick_params(axis='both', labelsize=12)
for label in ax.get_yticklabels() + ax.get_xticklabels():
    label.set_fontfamily('Times New Roman')
ax.grid(axis='x', linestyle='--', alpha=0.4)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "global_importance_overall.png"),
            dpi=300, bbox_inches="tight")
plt.close()

# Beeswarm overall
sv_abs_mean_overall = np.mean(np.abs(sv), axis=2)

fig, ax = plt.subplots(figsize=(12, 7))
plt.sca(ax)
shap.summary_plot(
    sv_abs_mean_overall, X_explain_global,
    feature_names=feature_names,
    show=False,
    plot_size=None,       # biarkan figure kita yang kontrol ukuran
    alpha=0.7,            # transparansi titik agar tumpukan terlihat
    max_display=len(feature_names)
)
ax = plt.gca()
ax.set_title("SHAP Beeswarm — Overall", fontsize=15, fontweight='bold',
             fontfamily='Times New Roman')
ax.set_xlabel("SHAP value (impact on model output)", fontsize=13,
              fontfamily='Times New Roman')
for label in ax.get_yticklabels() + ax.get_xticklabels():
    label.set_fontfamily('Times New Roman')
    label.set_fontsize(12)
# Perbesar titik-titik beeswarm
for coll in ax.collections:
    coll.set_sizes([30])   # default ~8, naikkan ke 30
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "beeswarm_overall.png"),
            dpi=300, bbox_inches="tight")
plt.close()

# Violin overall
fig, ax = plt.subplots(figsize=(12, 7))
plt.sca(ax)
shap.summary_plot(
    sv_abs_mean_overall, X_explain_global,
    feature_names=feature_names,
    plot_type="violin",
    show=False,
    plot_size=None,
    max_display=len(feature_names)
)
ax = plt.gca()
ax.set_title("SHAP Violin — Overall", fontsize=15, fontweight='bold',
             fontfamily='Times New Roman')
ax.set_xlabel("SHAP value (impact on model output)", fontsize=13,
              fontfamily='Times New Roman')
for label in ax.get_yticklabels() + ax.get_xticklabels():
    label.set_fontfamily('Times New Roman')
    label.set_fontsize(12)
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "violin_overall.png"),
            dpi=300, bbox_inches="tight")
plt.close()

# =========================
# B) CLASS-WISE GLOBAL (per class)
# =========================
for cname in target_class_names:
    cidx = target_class_idx[cname]
    mask = (y_explain_global == cidx)
    X_c  = X_explain_global[mask]
    sv_c = sv[mask, :, cidx]

    # Beeswarm per class
    fig, ax = plt.subplots(figsize=(12, 7))
    plt.sca(ax)
    shap.summary_plot(
        sv_c, X_c,
        feature_names=feature_names,
        show=False,
        plot_size=None,
        alpha=0.7,
        max_display=len(feature_names)
    )
    ax = plt.gca()
    ax.set_title(f"SHAP Beeswarm — Class: {cname}", fontsize=15,
                 fontweight='bold', fontfamily='Times New Roman')
    ax.set_xlabel("SHAP value (impact on model output)", fontsize=13,
                  fontfamily='Times New Roman')
    for label in ax.get_yticklabels() + ax.get_xticklabels():
        label.set_fontfamily('Times New Roman')
        label.set_fontsize(12)
    for coll in ax.collections:
        coll.set_sizes([30])
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, f"beeswarm_class_{cname}.png"),
                dpi=300, bbox_inches="tight")
    plt.close()

    # Bar per class
    fig, ax = plt.subplots(figsize=(10, 6))
    plt.sca(ax)
    shap.summary_plot(
        sv_c, X_c,
        feature_names=feature_names,
        plot_type="bar",
        show=False,
        plot_size=None,
        color="#b6019f",
        max_display=len(feature_names)
    )
    ax = plt.gca()
    ax.set_title(f"SHAP Bar — Class: {cname}", fontsize=15,
                 fontweight='bold', fontfamily='Times New Roman')
    ax.set_xlabel("Mean(|SHAP value|)", fontsize=13,
                  fontfamily='Times New Roman')
    for label in ax.get_yticklabels() + ax.get_xticklabels():
        label.set_fontfamily('Times New Roman')
        label.set_fontsize(12)
    ax.grid(axis='x', linestyle='--', alpha=0.4)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, f"bar_class_{cname}.png"),
                dpi=300, bbox_inches="tight")
    plt.close()

    # Violin per class
    fig, ax = plt.subplots(figsize=(12, 7))
    plt.sca(ax)
    shap.summary_plot(
        sv_c, X_c,
        feature_names=feature_names,
        plot_type="violin",
        show=False,
        plot_size=None,
        max_display=len(feature_names)
    )
    ax = plt.gca()
    ax.set_title(f"SHAP Violin — Class: {cname}", fontsize=15,
                 fontweight='bold', fontfamily='Times New Roman')
    ax.set_xlabel("SHAP value (impact on model output)", fontsize=13,
                  fontfamily='Times New Roman')
    for label in ax.get_yticklabels() + ax.get_xticklabels():
        label.set_fontfamily('Times New Roman')
        label.set_fontsize(12)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, f"violin_class_{cname}.png"),
                dpi=300, bbox_inches="tight")
    plt.close()

# =========================
# C) Feature Correlation Heatmap (per class)
# =========================
for cname in target_class_names:
    cidx = target_class_idx[cname]
    mask = (y_explain_global == cidx)
    X_c  = X_explain_global[mask]

    df_c = pd.DataFrame(X_c, columns=feature_names)
    corr = df_c.corr().values

    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(corr, interpolation="nearest", cmap="coolwarm",
                   vmin=-1, vmax=1)
    cbar = fig.colorbar(im, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=11)
    for t in cbar.ax.get_yticklabels():
        t.set_fontfamily('Times New Roman')

    ax.set_xticks(range(len(feature_names)))
    ax.set_yticks(range(len(feature_names)))
    ax.set_xticklabels(feature_names, rotation=45, ha="right",
                       fontsize=12, fontfamily='Times New Roman')
    ax.set_yticklabels(feature_names, fontsize=12,
                       fontfamily='Times New Roman')

    # Tambah nilai korelasi di setiap sel
    for i in range(len(feature_names)):
        for j in range(len(feature_names)):
            ax.text(j, i, f'{corr[i, j]:.2f}', ha='center', va='center',
                    fontsize=10, fontfamily='Times New Roman',
                    color='white' if abs(corr[i, j]) > 0.6 else 'black')

    ax.set_title(f"Feature Correlation Heatmap — {cname}", fontsize=15,
                 fontweight='bold', fontfamily='Times New Roman')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, f"heatmap_corr_{cname}.png"),
                dpi=300, bbox_inches="tight")
    plt.close()


print(f"\n✅ All outputs saved to: {OUTDIR}")
print(f"✅ Training complete with noise augmentation (ε~N(0,0.01²)) and class weights")
print(f"✅ SHAP analysis complete (background={bg_size}, nsamples=500)")