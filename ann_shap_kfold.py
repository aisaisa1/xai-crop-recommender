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

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X).astype(np.float32)

num_classes = len(np.unique(y_enc))
input_dim = X_scaled.shape[1]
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
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )
    def forward(self, x):
        return self.net(x)

# =========================
# 3) Train with history (loss + acc)
# =========================
def train_torch_model_with_history(
    X_tr, y_tr, X_val, y_val,
    epochs=100, batch_size=32, lr=1e-3, seed=537
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = ANN(input_dim, num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    X_tr_t = torch.tensor(X_tr, dtype=torch.float32).to(device)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long).to(device)
    X_val_t = torch.tensor(X_val, dtype=torch.float32).to(device)
    y_val_t = torch.tensor(y_val, dtype=torch.long).to(device)

    train_loss_hist, val_loss_hist = [], []
    train_acc_hist,  val_acc_hist  = [], []

    n = X_tr_t.shape[0]

    for ep in range(epochs):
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

        denom = max(1, (n // batch_size))
        train_loss_hist.append(total_loss / denom)
        train_acc_hist.append(correct / max(1, seen))

        # validation
        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_loss = criterion(val_logits, y_val_t).item()
            val_pred = torch.argmax(val_logits, dim=1)
            val_acc = (val_pred == y_val_t).float().mean().item()

        val_loss_hist.append(val_loss)
        val_acc_hist.append(val_acc)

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
print(f"\n=== Stratified {k}-Fold CV (macro metrics) ===")

for fold, (tr_idx, te_idx) in enumerate(skf.split(X_scaled, y_enc), start=1):
    X_tr, X_te = X_scaled[tr_idx], X_scaled[te_idx]
    y_tr, y_te = y_enc[tr_idx], y_enc[te_idx]

    X_tr2, X_val, y_tr2, y_val = train_test_split(
        X_tr, y_tr, test_size=0.10, random_state=537+fold, stratify=y_tr
    )

    model_cv, _, _, _, _ = train_torch_model_with_history(
        X_tr2, y_tr2, X_val, y_val,
        epochs=100, batch_size=32, lr=1e-3, seed=537+fold
    )

    acc, prec, rec, f1, auc, _, _ = eval_metrics_multiclass(model_cv, X_te, y_te)
    fold_scores.append([acc, prec, rec, f1, auc])
    print(f"[Fold {fold}/{k}] Acc={acc:.4f} Prec={prec:.4f} Rec={rec:.4f} F1={f1:.4f} AUC={auc:.4f}")

fold_scores = np.array(fold_scores)
mean_scores = fold_scores.mean(axis=0)
std_scores  = fold_scores.std(axis=0)

print("\n=== CV Summary (mean ± std) ===")
print(f"Accuracy  : {mean_scores[0]:.6f} ± {std_scores[0]:.6f}")
print(f"Precision : {mean_scores[1]:.6f} ± {std_scores[1]:.6f}")
print(f"Recall    : {mean_scores[2]:.6f} ± {std_scores[2]:.6f}")
print(f"F1-score  : {mean_scores[3]:.6f} ± {std_scores[3]:.6f}")
print(f"ROC-AUC   : {mean_scores[4]:.6f} ± {std_scores[4]:.6f}")

# =========================
# 5) Hold-out Final Model + Learning Curves
#    Ratio: 75% train / 25% test
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_enc, test_size=0.25, random_state=537, stratify=y_enc
)
print("\nHold-out split ratio: 75% train, 25% test")
print("Train:", X_train.shape, "Test:", X_test.shape)

X_tr2, X_val, y_tr2, y_val = train_test_split(
    X_train, y_train, test_size=0.10, random_state=537, stratify=y_train
)

model, train_loss_hist, val_loss_hist, train_acc_hist, val_acc_hist = train_torch_model_with_history(
    X_tr2, y_tr2, X_val, y_val,
    epochs=100, batch_size=32, lr=1e-3, seed=537
)

acc, prec, rec, f1, auc, preds, probs = eval_metrics_multiclass(model, X_test, y_test)

print("\n=== FINAL Hold-out Evaluation (macro) ===")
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
    "Metric": ["Accuracy", "Precision(macro)", "Recall(macro)", "F1(macro)", "ROC-AUC(macro,OVR)"],
    "CV Mean": mean_scores,
    "CV Std": std_scores,
    "Hold-out": [acc, prec, rec, f1, auc]
})
print("\n=== Summary Table (CV vs Hold-out) ===")
print(results_table)
results_table.to_csv("ann_cv_vs_holdout_summary.csv", index=False)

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
# 9) SHAP KernelExplainer + Visualizations
# =========================
bg_size = 200
background = shap.sample(X_train, bg_size, random_state=42)
explainer = shap.KernelExplainer(predict_proba_np, background)

explain_n = 50
X_explain = X_test[:explain_n]
shap_values = explainer.shap_values(X_explain, nsamples=300)

# shap -> 3D
if isinstance(shap_values, list):
    sv = np.stack(shap_values, axis=-1)
else:
    sv = np.array(shap_values)
    if sv.ndim == 2:
        sv = sv[..., np.newaxis]

print("\nSV shape:", sv.shape)


# Global SHAP importance (aggregated)
shap_abs_mean_global = np.mean(np.abs(sv), axis=(0, 2))
imp_global = pd.DataFrame({
    "feature": feature_names,
    "mean_abs_shap": shap_abs_mean_global
}).sort_values("mean_abs_shap", ascending=False)

print("\n[GLOBAL SHAP] mean(|SHAP|) across classes & samples:\n", imp_global)
imp_global.to_csv("shap_global_importance.csv", index=False)

# SHAP vs Permutation compare
comparison_df = imp_global.merge(perm_df, on="feature")
comparison_df.to_csv("shap_vs_permutation.csv", index=False)

plt.figure(figsize=(8,4))
x = np.arange(len(feature_names))
plt.bar(x - 0.2, comparison_df.set_index("feature").loc[feature_names, "mean_abs_shap"], width=0.4, label="Mean|SHAP|")
plt.bar(x + 0.2, comparison_df.set_index("feature").loc[feature_names, "perm_importance_acc_drop"], width=0.4, label="Perm Acc Drop")
plt.xticks(x, feature_names, rotation=30, ha="right")
plt.title("Faithfulness Check: SHAP vs Permutation Importance")
plt.tight_layout()
plt.legend()
plt.savefig("shap_vs_permutation_bar.png", dpi=300)
plt.show()

# Class to plot = predicted class of first explained sample
probs0 = predict_proba_np(X_explain[0:1])[0]
class_to_plot = int(np.argmax(probs0))
class_name = le.classes_[class_to_plot]
print("Class to plot:", class_to_plot, "-", class_name)

sv_class = sv[:, :, class_to_plot]
ev = explainer.expected_value
base_value = ev[class_to_plot] if isinstance(ev, (list, np.ndarray)) else ev

# =========================
# SHAP PLOTS (TNR + COLORS)
# =========================
import os
import matplotlib.pyplot as plt
import matplotlib as mpl

# Global font: Times New Roman
mpl.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
})

OUTDIR = "shap_outputs2"
os.makedirs(OUTDIR, exist_ok=True)

# --- color palette
COLOR_BLUE = "#027cf4"   # global importance
COLOR_PINK = "#fb0264"   # bar plot

# Global importance plot (BLUE)
plt.figure(figsize=(8, 4))
plt.barh(
    imp_global["feature"][::-1],
    imp_global["mean_abs_shap"][::-1],
    color=COLOR_BLUE
)
plt.xlabel("Mean(|SHAP|) across classes & samples")
plt.title("Global Feature Importance (SHAP, aggregated)")
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "global_importance_aggregated.png"), dpi=300, bbox_inches="tight")
plt.close()

# Beeswarm (default coloring by feature value; keep it)
plt.figure()
shap.summary_plot(sv_class, X_explain, feature_names=feature_names, show=False)
plt.title(f"SHAP Summary (Beeswarm) — Class: {class_name}")
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, f"summary_beeswarm_class_{class_to_plot}.png"), dpi=300, bbox_inches="tight")
plt.close()

# Bar (PINK)
plt.figure()
shap.summary_plot(
    sv_class,
    X_explain,
    feature_names=feature_names,
    plot_type="bar",
    show=False,
    color=COLOR_PINK
)
plt.title(f"SHAP Summary (Bar) — Class: {class_name}")
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, f"summary_bar_class_{class_to_plot}.png"), dpi=300, bbox_inches="tight")
plt.close()

# Violin (default coloring by feature value; keep it)
plt.figure()
shap.summary_plot(sv_class, X_explain, feature_names=feature_names, plot_type="violin", show=False)
plt.title(f"SHAP Violin — Class: {class_name}")
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, f"violin_class_{class_to_plot}.png"), dpi=300, bbox_inches="tight")
plt.close()

# Dependence (top 5 global)
top_features = imp_global["feature"].head(5).tolist()
for f in top_features:
    plt.figure()
    shap.dependence_plot(
        f, sv_class, X_explain,
        feature_names=feature_names,
        interaction_index="auto",
        show=False
    )
    plt.title(f"Dependence Plot: {f} (Class: {class_name})")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, f"dependence_{f}_class_{class_to_plot}.png"), dpi=300, bbox_inches="tight")
    plt.close()

# Waterfall (sample 0)
i = 0
x_i = X_explain[i]
sv_i = sv_class[i]
exp_i = shap.Explanation(values=sv_i, base_values=base_value, data=x_i, feature_names=feature_names)

plt.figure()
shap.plots.waterfall(exp_i, show=False)
plt.title(f"Waterfall (sample {i}) — Class: {class_name}")
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, f"waterfall_sample_{i}_class_{class_to_plot}.png"), dpi=300, bbox_inches="tight")
plt.close()

# Force plot HTML
force = shap.force_plot(base_value, sv_i, x_i, feature_names=feature_names)
shap.save_html(os.path.join(OUTDIR, f"force_sample_{i}_class_{class_to_plot}.html"), force)

# Decision plot
ns = min(20, X_explain.shape[0])
plt.figure()
shap.decision_plot(base_value, sv_class[:ns], X_explain[:ns], feature_names=feature_names, show=False)
plt.title(f"Decision Plot (first {ns} samples) — Class: {class_name}")
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, f"decision_plot_class_{class_to_plot}.png"), dpi=300, bbox_inches="tight")
plt.close()

# Heatmap
exp_all = shap.Explanation(
    values=sv_class,
    base_values=np.repeat(base_value, X_explain.shape[0]),
    data=X_explain,
    feature_names=feature_names
)
plt.figure()
shap.plots.heatmap(exp_all, show=False)
plt.title(f"SHAP Heatmap — Class: {class_name}")
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, f"heatmap_class_{class_to_plot}.png"), dpi=300, bbox_inches="tight")
plt.close()

print("\n✅ Done. Outputs saved:")
print(" - learning_curve_loss.png")
print(" - learning_curve_accuracy.png")
print(" - confusion_matrix_raw.png")
print(" - confusion_matrix_normalized.png")
print(" - ann_cv_vs_holdout_summary.csv")
print(" - permutation_importance.csv + permutation_importance.png")
print(" - shap_global_importance.csv")
print(" - shap_vs_permutation.csv + shap_vs_permutation_bar.png")
print(f" - SHAP plots in folder: {OUTDIR} (PNG + HTML)")
