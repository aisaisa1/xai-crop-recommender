# =========================
# 0) FORCE CPU + IMPORTS
# =========================
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import warnings
warnings.filterwarnings("ignore")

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
# 1) Load data (RAW, NOT SCALED YET)
# =========================
DATASET_PATH = r"D:/semester 7/skripsi/code/xai new/data/crop_recommendation/BackupCrop_Recommendation.csv"
df = pd.read_csv(DATASET_PATH)

df.columns = df.columns.str.strip().str.lower()
feature_names = ['n','p','k','temperature','humidity','ph','rainfall']

X_raw = df[feature_names].values.astype(np.float32)
y = df['label'].values

le = LabelEncoder()
y_enc = le.fit_transform(y).astype(np.int64)

num_classes = len(np.unique(y_enc))
input_dim = X_raw.shape[1]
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
# 3) Train (history)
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

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_loss = criterion(val_logits, y_val_t).item()
            val_pred = torch.argmax(val_logits, dim=1)
            val_acc = (val_pred == y_val_t).float().mean().item()

        val_loss_hist.append(val_loss)
        val_acc_hist.append(val_acc)

    return model, train_loss_hist, val_loss_hist, train_acc_hist, val_acc_hist


def predict_proba_torch(model, X_np):
    X_t = torch.tensor(X_np, dtype=torch.float32).to(device)
    model.eval()
    with torch.no_grad():
        logits = model(X_t)
        probs = softmax(logits).cpu().numpy()
    return probs


def eval_metrics_multiclass(model, X_te, y_te):
    probs = predict_proba_torch(model, X_te)
    preds = np.argmax(probs, axis=1)

    acc = accuracy_score(y_te, preds)
    prec_macro = precision_score(y_te, preds, average="macro", zero_division=0)
    rec_macro  = recall_score(y_te, preds, average="macro", zero_division=0)
    f1_macro   = f1_score(y_te, preds, average="macro", zero_division=0)

    y_te_bin = label_binarize(y_te, classes=np.arange(num_classes))
    auc_macro = roc_auc_score(y_te_bin, probs, average="macro", multi_class="ovr")

    return acc, prec_macro, rec_macro, f1_macro, auc_macro, preds, probs


# =========================
# 4) Stratified K-Fold CV (NO LEAKAGE: scaler fit per fold-train)
# =========================
k = 5
skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=537)

fold_scores = []
print(f"\n=== Stratified {k}-Fold CV (macro metrics) ===")

for fold, (tr_idx, te_idx) in enumerate(skf.split(X_raw, y_enc), start=1):
    X_tr_raw, X_te_raw = X_raw[tr_idx], X_raw[te_idx]
    y_tr, y_te = y_enc[tr_idx], y_enc[te_idx]

    # scaler fit on fold-train only
    scaler_fold = StandardScaler()
    X_tr_scaled = scaler_fold.fit_transform(X_tr_raw).astype(np.float32)
    X_te_scaled = scaler_fold.transform(X_te_raw).astype(np.float32)

    # train/val split on fold-train
    X_tr2, X_val, y_tr2, y_val = train_test_split(
        X_tr_scaled, y_tr, test_size=0.10, random_state=537+fold, stratify=y_tr
    )

    model_cv, _, _, _, _ = train_torch_model_with_history(
        X_tr2, y_tr2, X_val, y_val,
        epochs=100, batch_size=32, lr=1e-3, seed=537+fold
    )

    acc, prec, rec, f1, auc, _, _ = eval_metrics_multiclass(model_cv, X_te_scaled, y_te)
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
# 5) Hold-out final model (NO LEAKAGE: scaler fit on train only)
# =========================
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_raw, y_enc, test_size=0.25, random_state=537, stratify=y_enc
)
print("\nHold-out split ratio: 75% train, 25% test")
print("Train:", X_train_raw.shape, "Test:", X_test_raw.shape)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw).astype(np.float32)
X_test  = scaler.transform(X_test_raw).astype(np.float32)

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


# =========================
# 6) Learning curves (Section 4.1)
# =========================
plt.figure(figsize=(6,4))
plt.plot(train_loss_hist, label="Training Loss")
plt.plot(val_loss_hist, label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Learning Curve (Loss)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("learning_curve_loss.png", dpi=300)
plt.show()

plt.figure(figsize=(6,4))
plt.plot(train_acc_hist, label="Training Accuracy")
plt.plot(val_acc_hist, label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Learning Curve (Accuracy)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("learning_curve_accuracy.png", dpi=300)
plt.show()


# =========================
# 7) Confusion matrix (Section 4.1)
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
plot_confusion_matrix(cm_raw, le.classes_, "Confusion Matrix (Raw Counts)", "confusion_matrix_raw.png", normalize=False)
plot_confusion_matrix(cm_raw, le.classes_, "Confusion Matrix (Normalized)", "confusion_matrix_normalized.png", normalize=True)


# =========================
# 8) Table: CV vs Hold-out (Section 4.1)
# =========================
results_table = pd.DataFrame({
    "Metric": ["Accuracy", "Precision(macro)", "Recall(macro)", "F1(macro)", "ROC-AUC(macro,OVR)"],
    "CV Mean": mean_scores,
    "CV Std": std_scores,
    "Hold-out": [acc, prec, rec, f1, auc]
})
results_table.to_csv("ann_cv_vs_holdout_summary.csv", index=False)


# =========================
# 9) Pick "nice" instances for SHAP (moderate confidence + close top2)
# =========================
# confidence = top1 prob; margin = top1 - top2
confidence = probs.max(axis=1)
top2 = np.partition(probs, -2, axis=1)[:, -2:]   # two largest (unordered)
top1 = top2.max(axis=1)
top2v = top2.min(axis=1)
margin = top1 - top2v

# Criteria (feel free to tune)
CONF_LOW, CONF_HIGH = 0.55, 0.75
MARGIN_MAX = 0.35   # "top-2 dekat" (0.60 vs 0.30 => margin 0.30)

candidate_idx = np.where(
    (confidence >= CONF_LOW) &
    (confidence <= CONF_HIGH) &
    (margin <= MARGIN_MAX)
)[0]

print(f"\nCandidate instances for SHAP (moderate confidence & close top2): {len(candidate_idx)}")

# Optional: focus on confusion-prone predicted/true classes (rice/jute/lentil)
confusion_focus = {"rice", "jute", "lentil"}
focus_class_ids = [i for i, c in enumerate(le.classes_) if c in confusion_focus]

if len(focus_class_ids) > 0:
    mask_focus = np.isin(preds, focus_class_ids) | np.isin(y_test, focus_class_ids)
    candidate_idx = candidate_idx[np.where(mask_focus[candidate_idx])[0]]
    print(f"Candidate instances after confusion-focus filter: {len(candidate_idx)}")

# Fallback if too few
if len(candidate_idx) < 50:
    # broaden criteria safely
    candidate_idx = np.where((confidence >= 0.50) & (confidence <= 0.85))[0]
    print(f"Fallback candidate instances: {len(candidate_idx)}")


# =========================
# 10) Permutation Importance with CI (Section 4.3 Validation)
# =========================
def predict_proba_np(x_np: np.ndarray) -> np.ndarray:
    return predict_proba_torch(model, x_np)

def permutation_importance_with_ci(X, y, n_repeats=30, seed=42):
    rng = np.random.default_rng(seed)
    baseline_preds = np.argmax(predict_proba_np(X), axis=1)
    baseline_acc = accuracy_score(y, baseline_preds)

    drops_all = np.zeros((X.shape[1], n_repeats), dtype=float)

    for i in range(X.shape[1]):
        for r in range(n_repeats):
            X_perm = X.copy()
            perm_idx = rng.permutation(X_perm.shape[0])
            X_perm[:, i] = X_perm[perm_idx, i]
            perm_preds = np.argmax(predict_proba_np(X_perm), axis=1)
            drops_all[i, r] = baseline_acc - accuracy_score(y, perm_preds)

    mean_drop = drops_all.mean(axis=1)
    std_drop = drops_all.std(axis=1, ddof=1)
    # 95% CI with normal approx
    ci95 = 1.96 * (std_drop / np.sqrt(n_repeats))
    return mean_drop, ci95, drops_all

perm_mean, perm_ci95, perm_all = permutation_importance_with_ci(X_test, y_test, n_repeats=30, seed=42)

perm_df = pd.DataFrame({
    "feature": feature_names,
    "perm_importance_acc_drop": perm_mean,
    "ci95": perm_ci95
}).sort_values("perm_importance_acc_drop", ascending=False)

perm_df.to_csv("permutation_importance.csv", index=False)

plt.figure(figsize=(8.5, 4.8))
plt.barh(perm_df["feature"][::-1], perm_df["perm_importance_acc_drop"][::-1], xerr=perm_df["ci95"][::-1])
plt.xlabel("Accuracy drop after permutation (mean ± 95% CI)")
plt.title("Permutation Importance with Confidence Interval")
plt.tight_layout()
plt.savefig("permutation_importance_ci.png", dpi=300)
plt.show()


# =========================
# 11) SHAP KernelExplainer (use selected candidates) (Section 4.2)
# =========================
bg_size = 200
background = shap.sample(X_train, bg_size, random_state=42)
explainer = shap.KernelExplainer(predict_proba_np, background)

# pick explain instances from candidates
explain_n = min(120, len(candidate_idx))
X_explain = X_test[candidate_idx[:explain_n]]

# nsamples: trade-off time vs quality
shap_values = explainer.shap_values(X_explain, nsamples=300)

# shape unify
if isinstance(shap_values, list):
    sv = np.stack(shap_values, axis=-1)  # (samples, features, classes)
else:
    sv = np.array(shap_values)
    if sv.ndim == 2:
        sv = sv[..., np.newaxis]

print("\nSV shape:", sv.shape)

# Global SHAP importance aggregated across classes & samples (Section 4.2.1)
shap_abs_mean_global = np.mean(np.abs(sv), axis=(0, 2))
imp_global = pd.DataFrame({
    "feature": feature_names,
    "mean_abs_shap": shap_abs_mean_global
}).sort_values("mean_abs_shap", ascending=False)
imp_global.to_csv("shap_global_importance.csv", index=False)

plt.figure(figsize=(8.5, 4.8))
plt.barh(imp_global["feature"][::-1], imp_global["mean_abs_shap"][::-1])
plt.xlabel("Mean(|SHAP|) aggregated across classes & samples")
plt.title("Global Feature Importance (SHAP, aggregated)")
plt.tight_layout()
plt.savefig("shap_global_importance_aggregated.png", dpi=300)
plt.show()


# =========================
# 12) SHAP vs Permutation validation (Section 4.3)
# =========================
comparison_df = imp_global.merge(perm_df, on="feature", how="inner")
comparison_df.to_csv("shap_vs_permutation.csv", index=False)

# Scatter (lebih “Q1” untuk konsistensi)
x_sc = comparison_df["mean_abs_shap"].values
y_sc = comparison_df["perm_importance_acc_drop"].values
plt.figure(figsize=(6.2, 5.2))
plt.scatter(x_sc, y_sc)
for _, row in comparison_df.iterrows():
    plt.text(row["mean_abs_shap"], row["perm_importance_acc_drop"], row["feature"], fontsize=9)
plt.xlabel("Mean(|SHAP|) (aggregated)")
plt.ylabel("Permutation importance (Accuracy drop)")
plt.title("Consistency Check: SHAP vs Permutation")
plt.tight_layout()
plt.savefig("shap_vs_permutation_scatter.png", dpi=300)
plt.show()


# =========================
# 13) SHAP class-conditional plots (choose 2–3 classes only)
# =========================
OUTDIR = "shap_outputs2"
os.makedirs(OUTDIR, exist_ok=True)

# choose representative classes: top predicted in X_explain (moderate confidence zone)
preds_explain = np.argmax(predict_proba_np(X_explain), axis=1)
unique, counts = np.unique(preds_explain, return_counts=True)
top_classes = unique[np.argsort(counts)[::-1]][:3]  # top 3 classes

print("Selected classes for class-conditional SHAP:", top_classes, [le.classes_[c] for c in top_classes])

expected_value = explainer.expected_value

def get_base_value_for_class(c):
    if isinstance(expected_value, (list, np.ndarray)):
        return float(expected_value[c])
    return float(expected_value)

# For each selected class, generate: beeswarm, bar, violin, decision, heatmap, dependence, waterfall
for class_to_plot in top_classes:
    class_name = le.classes_[class_to_plot]
    base_value = get_base_value_for_class(class_to_plot)
    sv_class = sv[:, :, class_to_plot]

    # 4.2.1 / 4.2.2: Beeswarm (class-conditional)
    plt.figure()
    shap.summary_plot(sv_class, X_explain, feature_names=feature_names, show=False)
    plt.title(f"SHAP Beeswarm — Class: {class_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, f"summary_beeswarm_class_{class_to_plot}.png"), dpi=300)
    plt.close()

    # 4.2.1: Bar
    plt.figure()
    shap.summary_plot(sv_class, X_explain, feature_names=feature_names, plot_type="bar", show=False)
    plt.title(f"SHAP Bar — Class: {class_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, f"summary_bar_class_{class_to_plot}.png"), dpi=300)
    plt.close()

    # 4.2.1 (opsional 1 kelas saja): Violin
    plt.figure()
    shap.summary_plot(sv_class, X_explain, feature_names=feature_names, plot_type="violin", show=False)
    plt.title(f"SHAP Violin — Class: {class_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, f"violin_class_{class_to_plot}.png"), dpi=300)
    plt.close()

    # 4.2.2: Decision plot (limit n)
    ns = min(25, X_explain.shape[0])
    plt.figure()
    shap.decision_plot(base_value, sv_class[:ns], X_explain[:ns], feature_names=feature_names, show=False)
    plt.title(f"Decision Plot (first {ns}) — Class: {class_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, f"decision_plot_class_{class_to_plot}.png"), dpi=300)
    plt.close()

    # 4.2.2: Heatmap (all explain samples)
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
    plt.savefig(os.path.join(OUTDIR, f"heatmap_class_{class_to_plot}.png"), dpi=300)
    plt.close()

    # 4.2.2: Dependence plots (top 3 global features)
    top_feats = imp_global["feature"].head(3).tolist()
    for f in top_feats:
        plt.figure()
        shap.dependence_plot(f, sv_class, X_explain, feature_names=feature_names, interaction_index="auto", show=False)
        plt.title(f"Dependence: {f} — Class: {class_name}")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTDIR, f"dependence_{f}_class_{class_to_plot}.png"), dpi=300)
        plt.close()

    # 4.2.3: Waterfall (pick 1 “nice” sample for this class)
    # choose sample with this predicted class & moderate confidence
    probs_explain = predict_proba_np(X_explain)
    pred_explain = np.argmax(probs_explain, axis=1)
    idx_pool = np.where(pred_explain == class_to_plot)[0]
    if len(idx_pool) > 0:
        i = int(idx_pool[0])
        x_i = X_explain[i]
        sv_i = sv_class[i]
        exp_i = shap.Explanation(values=sv_i, base_values=base_value, data=x_i, feature_names=feature_names)

        plt.figure()
        shap.plots.waterfall(exp_i, show=False)
        plt.title(f"Waterfall (sample {i}) — Class: {class_name}")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTDIR, f"waterfall_sample_{i}_class_{class_to_plot}.png"), dpi=300)
        plt.close()

        # Force plot (HTML) -> Appendix/Supplementary
        force = shap.force_plot(base_value, sv_i, x_i, feature_names=feature_names)
        shap.save_html(os.path.join(OUTDIR, f"force_sample_{i}_class_{class_to_plot}.html"), force)

print("\n✅ Done. Outputs:")
print("Section 4.1:")
print(" - learning_curve_loss.png, learning_curve_accuracy.png")
print(" - confusion_matrix_raw.png, confusion_matrix_normalized.png")
print(" - ann_cv_vs_holdout_summary.csv")
print("Section 4.2:")
print(" - shap_global_importance_aggregated.png")
print(f" - SHAP plots folder: {OUTDIR}")
print("Section 4.3:")
print(" - permutation_importance_ci.png")
print(" - shap_vs_permutation_scatter.png")
