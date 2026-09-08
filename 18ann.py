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
plt.figure(figsize=(8, 4))
plt.barh(
    imp_global["feature"][::-1],
    imp_global["mean_abs_shap"][::-1],
    color=COLOR_BLUE_BAR
)
plt.xlabel("Mean(|SHAP|) across samples & classes")
plt.title("Global Feature Importance (SHAP) — Overall")
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "global_importance_overall.png"), dpi=300, bbox_inches="tight")
plt.close()

# Beeswarm overall
sv_abs_mean_overall = np.mean(np.abs(sv), axis=2)

plt.figure()
shap.summary_plot(
    sv_abs_mean_overall, X_explain_global,
    feature_names=feature_names,
    show=False
)
plt.title("SHAP Beeswarm — Overall")
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "beeswarm_overall.png"), dpi=300, bbox_inches="tight")
plt.close()

# Violin overall
plt.figure()
shap.summary_plot(
    sv_abs_mean_overall, X_explain_global,
    feature_names=feature_names,
    plot_type="violin",
    show=False
)
plt.title("SHAP Violin — Overall")
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "violin_overall.png"), dpi=300, bbox_inches="tight")
plt.close()

# =========================
# B) CLASS-WISE GLOBAL (per class)
# =========================
for cname in target_class_names:
    cidx = target_class_idx[cname]
    mask = (y_explain_global == cidx)

    X_c = X_explain_global[mask]
    sv_c = sv[mask, :, cidx]

    # Beeswarm
    plt.figure()
    shap.summary_plot(
        sv_c, X_c,
        feature_names=feature_names,
        show=False
    )
    plt.title(f"SHAP Beeswarm — Class: {cname}")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, f"beeswarm_class_{cname}.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # Bar
    plt.figure()
    shap.summary_plot(
        sv_c, X_c,
        feature_names=feature_names,
        plot_type="bar",
        show=False,
        color="#b6019f"
    )
    plt.title(f"SHAP Bar — Class: {cname}")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, f"bar_class_{cname}.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # Violin
    plt.figure()
    shap.summary_plot(
        sv_c, X_c,
        feature_names=feature_names,
        plot_type="violin",
        show=False
    )
    plt.title(f"SHAP Violin — Class: {cname}")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, f"violin_class_{cname}.png"), dpi=300, bbox_inches="tight")
    plt.close()

# =========================
# C) Feature Correlation Heatmap (per class)
# =========================
for cname in target_class_names:
    cidx = target_class_idx[cname]
    mask = (y_explain_global == cidx)
    X_c = X_explain_global[mask]

    df_c = pd.DataFrame(X_c, columns=feature_names)
    corr = df_c.corr().values

    plt.figure(figsize=(7, 6))
    plt.imshow(corr, interpolation="nearest", cmap="coolwarm")
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.xticks(range(len(feature_names)), feature_names, rotation=45, ha="right")
    plt.yticks(range(len(feature_names)), feature_names)
    plt.title(f"Feature Correlation Heatmap — {cname}")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, f"heatmap_corr_{cname}.png"), dpi=300, bbox_inches="tight")
    plt.close()

def plot_waterfall_for_instance(explainer, shap_values, X_instance, 
                                feature_names, class_names, instance_idx=0):
    """Waterfall plot untuk 1 tanah tertentu"""
    
    # Ambil 1 tanah
    x = X_instance[instance_idx:instance_idx+1]
    
    # Prediksi model
    probs = predict_proba_np(x)[0]
    pred_class_idx = np.argmax(probs)
    pred_class_name = class_names[pred_class_idx]
    
    # SHAP values untuk tanah ini dan kelas prediksi
    if isinstance(shap_values, list):
        shap_instance = shap_values[pred_class_idx][instance_idx]
    else:
        shap_instance = shap_values[instance_idx, :, pred_class_idx]
    
    # Baseline (expected value)
    expected_value = explainer.expected_value
    if isinstance(expected_value, list):
        base_value = expected_value[pred_class_idx]
    else:
        base_value = expected_value
    
    # Plot waterfall
    shap.plots._waterfall.waterfall_legacy(
        base_value,
        shap_instance,
        features=x[0],
        feature_names=feature_names,
        max_display=10,
        show=False
    )
print(f"\n✅ All outputs saved to: {OUTDIR}")
print(f"✅ Training complete with noise augmentation (ε~N(0,0.01²)) and class weights")
print(f"✅ SHAP analysis complete (background={bg_size}, nsamples=500)")
# =========================
# 11) SAVE TRAINED MODEL (FROZEN)
# =========================
import os
import joblib
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score

print("\n=== Saving Trained Model ===")

# Buat direktori jika belum ada
MODEL_DIR = r"D:\semester 7\skripsi\code\xai new\models\pretrained"
os.makedirs(MODEL_DIR, exist_ok=True)

# Path lengkap model
MODEL_PATH = os.path.join(MODEL_DIR, "ann_crop_recommendation.pt")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.pkl")

# Simpan model PyTorch (state dict saja, lebih ringan)
torch.save({
    'model_state_dict': model.state_dict(),
    'input_dim': input_dim,
    'num_classes': num_classes,
    'class_names': le.classes_.tolist(),
    'feature_names': feature_names,
    'model_architecture': 'ANN(128->ReLU->Dropout->64->ReLU->Dropout->22)',
    'hyperparameters': {
        'epochs': 500,
        'batch_size': 32,
        'learning_rate': 1e-3,
        'optimizer': 'AdamW',
        'weight_decay': 1e-4,
        'dropout': [0.2, 0.1],
        'noise_std_augmentation': 0.01
    },
    'performance': {
        'accuracy': acc,
        'precision_macro': prec,
        'recall_macro': rec,
        'f1_macro': f1,
        'roc_auc': auc
    },
    'cv_results': {
        'mean_accuracy': mean_scores[0],
        'std_accuracy': std_scores[0],
        'mean_f1': mean_scores[3],
        'std_f1': std_scores[3]
    }
}, MODEL_PATH)

# Simpan scaler dan label encoder untuk deployment nanti
joblib.dump(scaler, SCALER_PATH)
joblib.dump(le, ENCODER_PATH)

print(f"✅ Model saved to: {MODEL_PATH}")
print(f"✅ Scaler saved to: {SCALER_PATH}")
print(f"✅ Label encoder saved to: {ENCODER_PATH}")

# Verifikasi file tersimpan
if os.path.exists(MODEL_PATH):
    file_size = os.path.getsize(MODEL_PATH) / 1024  # KB
    print(f"✅ File size: {file_size:.2f} KB")
else:
    print("❌ Error: Model file not found!")


# =========================
# 12) KORELASI SPEARMAN SHAP vs PFI
# =========================
print("\n=== Korelasi Spearman: SHAP Global vs PFI ===")

# Hitung SHAP global (rata-rata absolut) dari data yang sudah ada
# Kita pakai shap_values yang sudah dihitung sebelumnya (50 samples, 7 fitur, 22 kelas)
# Ambil rata-rata absolut across samples dan classes
shap_global_mean = np.mean(np.abs(sv), axis=(0, 2))  # shape: (7,)
print(f"SHAP global mean abs: {shap_global_mean}")

# PFI sudah dihitung sebelumnya: perm_imp (dari permutation_importance)
print(f"PFI values: {perm_imp}")

# Buat dataframe untuk perbandingan
comparison_df = pd.DataFrame({
    'feature': feature_names,
    'shap_global': shap_global_mean,
    'pfi': perm_imp
})

# Urutkan berdasarkan SHAP
comparison_df_sorted = comparison_df.sort_values('shap_global', ascending=False)
print("\nPerbandingan SHAP vs PFI (urut berdasarkan SHAP):")
print(comparison_df_sorted.to_string(index=False))

# Hitung korelasi Spearman
spearman_corr, spearman_p = spearmanr(comparison_df['shap_global'], comparison_df['pfi'])

print(f"\n📊 Korelasi Spearman: {spearman_corr:.4f}")
print(f"   P-value: {spearman_p:.4f}")

if spearman_p < 0.05:
    print("   ✅ Korelasi signifikan secara statistik (p < 0.05)")
else:
    print("   ⚠️  Korelasi tidak signifikan (p >= 0.05)")

if spearman_corr > 0.7:
    print("   ✅ Korelasi kuat: SHAP global konsisten dengan PFI")
elif spearman_corr > 0.5:
    print("   ✅ Korelasi sedang: SHAP global cukup konsisten dengan PFI")
else:
    print("   ⚠️  Korelasi lemah: SHAP global dan PFI menunjukkan pola berbeda")

# Simpan ke CSV
comparison_df.to_csv(os.path.join(OUTDIR, "shap_vs_pfi_comparison.csv"), index=False)

# Plot perbandingan
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Bar plot SHAP
axes[0].barh(comparison_df_sorted['feature'][::-1], comparison_df_sorted['shap_global'][::-1], color='#fb0264')
axes[0].set_xlabel('Mean |SHAP|')
axes[0].set_title('SHAP Global Importance')

# Bar plot PFI
axes[1].barh(comparison_df_sorted['feature'][::-1], 
             [comparison_df[comparison_df['feature'] == f]['pfi'].values[0] 
              for f in comparison_df_sorted['feature'][::-1]], 
             color='#027cf4')
axes[1].set_xlabel('Accuracy Drop (PFI)')
axes[1].set_title('Permutation Feature Importance')

plt.suptitle(f'SHAP vs PFI Comparison (Spearman r = {spearman_corr:.3f})')
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "shap_vs_pfi_comparison.png"), dpi=300, bbox_inches="tight")
plt.show()

# Scatter plot
plt.figure(figsize=(7, 6))
plt.scatter(comparison_df['shap_global'], comparison_df['pfi'], s=100, alpha=0.7, color='#2ecc71', edgecolors='black')

# Tambah label fitur
for i, row in comparison_df.iterrows():
    plt.annotate(row['feature'], 
                 (row['shap_global'], row['pfi']),
                 xytext=(5, 5), textcoords='offset points',
                 fontsize=9, ha='left', va='bottom')

plt.xlabel('SHAP Global (Mean |SHAP|)')
plt.ylabel('PFI (Accuracy Drop)')
plt.title(f'SHAP vs PFI Correlation\nSpearman r = {spearman_corr:.3f} (p={spearman_p:.4f})')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "shap_vs_pfi_scatter.png"), dpi=300, bbox_inches="tight")
plt.show()

print(f"✅ Perbandingan SHAP vs PFI saved to: {OUTDIR}")


# =========================
# 13) EVALUASI STABILITAS (RIS, RRS, ROS)
# =========================
print("\n=== Evaluasi Stabilitas XAI dengan Noise Injection ===")

def compute_ris(phi_orig, phi_noisy, epsilon=1e-10):
    """
    Relative Input Stability
    Rumus: RIS = 1 - (1/N) * Σ ||φ(x) - φ(x')||₂ / (||φ(x)||₂ + ||φ(x')||₂ + ε)
    """
    numerator = np.linalg.norm(phi_orig - phi_noisy, axis=1)  # per sample
    denominator = np.linalg.norm(phi_orig, axis=1) + np.linalg.norm(phi_noisy, axis=1) + epsilon
    per_sample = numerator / denominator
    return 1 - np.mean(per_sample)

def compute_rrs(phi_orig, phi_noisy, k=3):
    """
    Relative Representation Stability
    RRS = 1 - (1/N) * Σ |Top-k(φ(x)) ∩ Top-k(φ(x'))| / |Top-k(φ(x)) ∪ Top-k(φ(x'))|
    """
    n_samples = phi_orig.shape[0]
    rrs_sum = 0
    
    for i in range(n_samples):
        # Ambil top-k fitur berdasarkan nilai absolut
        orig_topk = set(np.argsort(np.abs(phi_orig[i]))[-k:])
        noisy_topk = set(np.argsort(np.abs(phi_noisy[i]))[-k:])
        
        intersection = len(orig_topk & noisy_topk)
        union = len(orig_topk | noisy_topk)
        
        if union > 0:
            rrs_sum += intersection / union
        else:
            rrs_sum += 1  # jika keduanya kosong (tidak mungkin terjadi)
    
    return rrs_sum / n_samples

def compute_ros(phi_orig, phi_noisy, model, X_orig, X_noisy, epsilon=1e-10):
    """
    Relative Output Stability
    ROS = 1 - (1/N) * Σ ||φ(x) - φ(x')||₂ / (||f(x) - f(x')||₂ + ε)
    """
    # Prediksi model
    f_orig = predict_proba_np(X_orig)
    f_noisy = predict_proba_np(X_noisy)
    
    # Ambil probabilitas kelas prediksi (argmax)
    pred_orig = np.argmax(f_orig, axis=1)
    pred_noisy = np.argmax(f_noisy, axis=1)
    
    # Untuk multiclass, kita pakai selisih probabilitas kelas yang diprediksi asli
    # Ini lebih fair daripada pakai one-hot
    f_orig_scores = np.array([f_orig[i, pred_orig[i]] for i in range(len(pred_orig))])
    f_noisy_scores = np.array([f_noisy[i, pred_orig[i]] for i in range(len(pred_orig))])
    
    numerator = np.linalg.norm(phi_orig - phi_noisy, axis=1)
    denominator = np.abs(f_orig_scores - f_noisy_scores) + epsilon
    
    per_sample = numerator / denominator
    return 1 - np.mean(per_sample)

# Pilih subset samples untuk evaluasi stabilitas (biar cepat)
n_stability_samples = min(100, len(X_test))
rng = np.random.default_rng(42)
stability_idx = rng.choice(len(X_test), size=n_stability_samples, replace=False)
X_stability = X_test[stability_idx]
y_stability = y_test[stability_idx]

print(f"Evaluasi stabilitas dengan {n_stability_samples} samples")

# Definisikan sigma sesuai proposal
sigmas = [0.02, 0.03, 0.2, 0.3, 0.4, 0.6]
stability_results = []

# Hitung SHAP original sekali (untuk baseline)
print("Menghitung SHAP baseline...")
shap_baseline = explainer.shap_values(X_stability, nsamples=500)

# Unify shape
if isinstance(shap_baseline, list):
    sv_baseline = np.stack(shap_baseline, axis=-1)
    # Untuk RIS/RRS/ROS, kita perlu atribusi untuk kelas prediksi
    preds_baseline = np.argmax(predict_proba_np(X_stability), axis=1)
    phi_baseline = np.array([sv_baseline[i, :, preds_baseline[i]] for i in range(len(preds_baseline))])
else:
    sv_baseline = np.array(shap_baseline)
    if sv_baseline.ndim == 2:
        sv_baseline = sv_baseline[..., np.newaxis]
    preds_baseline = np.argmax(predict_proba_np(X_stability), axis=1)
    phi_baseline = np.array([sv_baseline[i, :, preds_baseline[i]] for i in range(len(preds_baseline))])

print(f"Shape phi_baseline: {phi_baseline.shape}")

for sigma in sigmas:
    print(f"\n--- Menguji sigma = {sigma} ---")
    
    # Inject noise
    noise = rng.normal(0, sigma, X_stability.shape)
    X_noisy = X_stability + noise
    
    # Hitung SHAP untuk data noisy
    shap_noisy = explainer.shap_values(X_noisy, nsamples=500)
    
    # Unify shape
    if isinstance(shap_noisy, list):
        sv_noisy = np.stack(shap_noisy, axis=-1)
        preds_noisy = np.argmax(predict_proba_np(X_noisy), axis=1)
        # Gunakan kelas prediksi yang SAMA dengan baseline untuk perbandingan yang fair
        phi_noisy = np.array([sv_noisy[i, :, preds_baseline[i]] for i in range(len(preds_baseline))])
    else:
        sv_noisy = np.array(shap_noisy)
        if sv_noisy.ndim == 2:
            sv_noisy = sv_noisy[..., np.newaxis]
        phi_noisy = np.array([sv_noisy[i, :, preds_baseline[i]] for i in range(len(preds_baseline))])
    
    # Hitung metrik stabilitas
    ris = compute_ris(phi_baseline, phi_noisy)
    rrs = compute_rrs(phi_baseline, phi_noisy, k=3)
    ros = compute_ros(phi_baseline, phi_noisy, model, X_stability, X_noisy)
    
    stability_results.append({
        'sigma': sigma,
        'RIS': ris,
        'RRS': rrs,
        'ROS': ros
    })
    
    print(f"  RIS = {ris:.6f}")
    print(f"  RRS = {rrs:.6f}")
    print(f"  ROS = {ros:.6f}")

# Buat dataframe hasil
stability_df = pd.DataFrame(stability_results)
print("\n=== Hasil Evaluasi Stabilitas ===")
print(stability_df.to_string(index=False))

# Simpan ke CSV
stability_df.to_csv(os.path.join(OUTDIR, "stability_results.csv"), index=False)

# Plot stabilitas vs sigma
plt.figure(figsize=(10, 6))
plt.plot(stability_df['sigma'], stability_df['RIS'], 'o-', label='RIS', linewidth=2, markersize=8, color='#fb0264')
plt.plot(stability_df['sigma'], stability_df['RRS'], 's-', label='RRS', linewidth=2, markersize=8, color='#027cf4')
plt.plot(stability_df['sigma'], stability_df['ROS'], '^-', label='ROS', linewidth=2, markersize=8, color='#2ecc71')

plt.xlabel('Noise Level (σ)')
plt.ylabel('Stability Metric (higher is better)')
plt.title('XAI Stability vs Noise Level')
plt.legend(frameon=False)
plt.grid(alpha=0.3)
plt.xscale('log')  # Karena sigma range lebar (0.02 - 0.6), pakai log scale biar keliatan

# Tambah nilai di titik
for i, row in stability_df.iterrows():
    plt.annotate(f'{row["RIS"]:.3f}', (row['sigma'], row['RIS']), 
                 xytext=(5, 5), textcoords='offset points', fontsize=8, color='#fb0264')
    plt.annotate(f'{row["RRS"]:.3f}', (row['sigma'], row['RRS']), 
                 xytext=(5, -15), textcoords='offset points', fontsize=8, color='#027cf4')
    plt.annotate(f'{row["ROS"]:.3f}', (row['sigma'], row['ROS']), 
                 xytext=(5, 5), textcoords='offset points', fontsize=8, color='#2ecc71')

plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "stability_vs_sigma.png"), dpi=300, bbox_inches="tight")
plt.show()

print(f"\n✅ Semua hasil stabilitas saved to: {OUTDIR}")


# =========================
# 14) CLEAN UP OUTPUT TERMINAL (SARAN UNTUK LAPORAN)
# =========================
print("\n=== CATATAN UNTUK LAPORAN ===")
print("""
Untuk membersihkan output terminal duplikat di laporan skripsi:

1. Jika menggunakan Jupyter Notebook:
   - Restart kernel dan run all cells dari awal
   - Pastikan tidak ada cell yang di-run berulang

2. Jika menggunakan script Python biasa:
   - Jalankan sekali saja: python script.py > output_bersih.txt
   - Output akan tersimpan rapi di file

3. Di laporan Bab 4, cukup tampilkan summary table dan hasil akhir,
   tidak perlu menampilkan seluruh log training.

Output duplikat di terminal TIDAK mempengaruhi hasil penelitian,
hanya masalah estetika pelaporan.
""")


# =========================
# 15) RINGKASAN FINAL UNTUK BAB 4
# =========================
print("\n" + "="*60)
print("RINGKASAN HASIL UNTUK BAB 4")
print("="*60)

print("\n--- Tabel 4.1: Performa Model ANN ---")
print("""
+-----------------+-------------+-------------+-------------+
| Metrik          | Cross-Validation (mean ± std) | Hold-out Test |
+-----------------+-------------+-------------+-------------+
| Accuracy        | {:.4f} ± {:.4f}           | {:.4f}       |
| Precision (macro)| {:.4f} ± {:.4f}           | {:.4f}       |
| Recall (macro)   | {:.4f} ± {:.4f}           | {:.4f}       |
| F1-score (macro) | {:.4f} ± {:.4f}           | {:.4f}       |
| ROC-AUC (macro)  | {:.4f} ± {:.4f}           | {:.4f}       |
+-----------------+-------------+-------------+-------------+
""".format(
    mean_scores[0], std_scores[0], acc,
    mean_scores[1], std_scores[1], prec,
    mean_scores[2], std_scores[2], rec,
    mean_scores[3], std_scores[3], f1,
    mean_scores[4], std_scores[4], auc
))

print("\n--- Tabel 4.2: Perbandingan SHAP vs PFI ---")
print(comparison_df_sorted.to_string(index=False))
print(f"\nKorelasi Spearman: r = {spearman_corr:.4f} (p={spearman_p:.4f})")

print("\n--- Tabel 4.3: Stabilitas XAI terhadap Noise ---")
print(stability_df.to_string(index=False))

print("\n✅ Semua output untuk Bab 4 telah disiapkan!")
print(f"✅ File-file tersimpan di: {OUTDIR}")
print(f"✅ Model tersimpan di: {MODEL_PATH}")