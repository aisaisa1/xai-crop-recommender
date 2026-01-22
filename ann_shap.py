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
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from mpl_toolkits.mplot3d import Axes3D
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.io as pio
from scipy import stats

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder, label_binarize
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, roc_auc_score, confusion_matrix, roc_curve, auc
)
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

import torch
import torch.nn as nn
import torch.optim as optim

# =========================
# SET PALETTE WARNA
# =========================
CUSTOM_COLORS = ['#360185', '#8F0177', '#DE1A58', '#F4B342']
CUSTOM_COLORS_RGBA = [
    'rgba(54, 1, 133, 0.8)',    # #360185 dengan alpha 0.8
    'rgba(143, 1, 119, 0.8)',   # #8F0177 dengan alpha 0.8
    'rgba(222, 26, 88, 0.8)',   # #DE1A58 dengan alpha 0.8
    'rgba(244, 179, 66, 0.8)'   # #F4B342 dengan alpha 0.8
]
CUSTOM_CMAP = LinearSegmentedColormap.from_list('custom_cmap', CUSTOM_COLORS)

# Set style untuk matplotlib
plt.style.use('default')
sns.set_palette(CUSTOM_COLORS)
sns.set_style("whitegrid")

# Set style untuk plotly
pio.templates["custom"] = go.layout.Template(
    layout=go.Layout(
        plot_bgcolor='white',
        paper_bgcolor='white',
        font=dict(family="Arial, sans-serif", size=12, color="#2c3e50"),
        title=dict(font=dict(size=16, color="#2c3e50")),
        xaxis=dict(showgrid=True, gridcolor='rgba(0,0,0,0.1)', linecolor='black'),
        yaxis=dict(showgrid=True, gridcolor='rgba(0,0,0,0.1)', linecolor='black'),
        colorway=CUSTOM_COLORS
    )
)
pio.templates.default = "plotly_white+custom"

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

# =========================
# ADVANCED VISUALIZATION SECTION
# =========================

# ---- 3D Learning Curve dengan Area Confidence
fig, axes = plt.subplots(1, 2, figsize=(16, 6), subplot_kw={'projection': '3d'})

# Loss 3D
ax1 = axes[0]
epochs = np.arange(len(train_loss_hist))
smooth_train = np.convolve(train_loss_hist, np.ones(5)/5, mode='same')
smooth_val = np.convolve(val_loss_hist, np.ones(5)/5, mode='same')

ax1.plot(epochs, smooth_train, zs=0, zdir='y', color=CUSTOM_COLORS[0], linewidth=2, label='Training')
ax1.plot(epochs, smooth_val, zs=1, zdir='y', color=CUSTOM_COLORS[1], linewidth=2, label='Validation')
ax1.scatter(epochs[::5], train_loss_hist[::5], zs=0, zdir='y', color=CUSTOM_COLORS[0], alpha=0.6, s=20)
ax1.scatter(epochs[::5], val_loss_hist[::5], zs=1, zdir='y', color=CUSTOM_COLORS[1], alpha=0.6, s=20)

ax1.set_xlabel('Epoch')
ax1.set_ylabel('Dataset')
ax1.set_zlabel('Loss')
ax1.set_title('3D Learning Curve - Loss', fontsize=14, fontweight='bold')
ax1.legend()
ax1.view_init(elev=25, azim=-60)

# Accuracy 3D
ax2 = axes[1]
smooth_train_acc = np.convolve(train_acc_hist, np.ones(5)/5, mode='same')
smooth_val_acc = np.convolve(val_acc_hist, np.ones(5)/5, mode='same')

ax2.plot(epochs, smooth_train_acc, zs=0, zdir='y', color=CUSTOM_COLORS[2], linewidth=2, label='Training')
ax2.plot(epochs, smooth_val_acc, zs=1, zdir='y', color=CUSTOM_COLORS[3], linewidth=2, label='Validation')
ax2.scatter(epochs[::5], train_acc_hist[::5], zs=0, zdir='y', color=CUSTOM_COLORS[2], alpha=0.6, s=20)
ax2.scatter(epochs[::5], val_acc_hist[::5], zs=1, zdir='y', color=CUSTOM_COLORS[3], alpha=0.6, s=20)

ax2.set_xlabel('Epoch')
ax2.set_ylabel('Dataset')
ax2.set_zlabel('Accuracy')
ax2.set_title('3D Learning Curve - Accuracy', fontsize=14, fontweight='bold')
ax2.legend()
ax2.view_init(elev=25, azim=-60)

plt.tight_layout()
plt.savefig("3d_learning_curves.png", dpi=300, bbox_inches='tight')
plt.show()

# ---- Taylor Diagram untuk Performa Model
fig = plt.figure(figsize=(12, 10))
ax = fig.add_subplot(111, projection='polar')

# Hitung metrics untuk Taylor diagram
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC']
values = [acc, prec, rec, f1, auc]
angles = np.linspace(0, 2*np.pi, len(metrics), endpoint=False)
values = np.concatenate((values, [values[0]]))
angles = np.concatenate((angles, [angles[0]]))

ax.plot(angles, values, 'o-', linewidth=3, markersize=10, color=CUSTOM_COLORS[0])
ax.fill(angles, values, alpha=0.25, color=CUSTOM_COLORS[0])
ax.set_xticks(angles[:-1])
ax.set_xticklabels(metrics, fontsize=12, fontweight='bold')
ax.set_ylim(0, 1)
ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_title('Taylor Diagram - Model Performance Metrics', fontsize=16, fontweight='bold', pad=20)

plt.tight_layout()
plt.savefig("taylor_diagram.png", dpi=300, bbox_inches='tight')
plt.show()

# ---- Radar Chart untuk Comparison (DIPERBAIKI)
fig = go.Figure()

fig.add_trace(go.Scatterpolar(
    r=values[:-1],
    theta=metrics,
    fill='toself',
    name='Hold-out Performance',
    line_color=CUSTOM_COLORS[0],
    fillcolor='rgba(54, 1, 133, 0.5)'  # #360185 dengan alpha 0.5
))

fig.update_layout(
    polar=dict(
        radialaxis=dict(
            visible=True,
            range=[0, 1]
        )),
    showlegend=True,
    title='Radar Chart - Model Performance',
    font=dict(size=12),
    width=600,
    height=500
)

fig.write_image("radar_chart.png", scale=2)
fig.show()

# ---- 2D Learning Curve dengan Confidence Band
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# Loss dengan smoothing
ax1 = axes[0, 0]
window = 5
train_smooth = pd.Series(train_loss_hist).rolling(window, center=True).mean()
val_smooth = pd.Series(val_loss_hist).rolling(window, center=True).mean()
train_std = pd.Series(train_loss_hist).rolling(window, center=True).std()
val_std = pd.Series(val_loss_hist).rolling(window, center=True).std()

ax1.plot(train_smooth.index, train_smooth, label='Training Loss', color=CUSTOM_COLORS[0], linewidth=2)
ax1.fill_between(train_smooth.index, 
                 train_smooth - train_std, 
                 train_smooth + train_std, 
                 alpha=0.3, color=CUSTOM_COLORS[0])
ax1.plot(val_smooth.index, val_smooth, label='Validation Loss', color=CUSTOM_COLORS[1], linewidth=2)
ax1.fill_between(val_smooth.index, 
                 val_smooth - val_std, 
                 val_smooth + val_std, 
                 alpha=0.3, color=CUSTOM_COLORS[1])
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.set_title('Loss Curve with Confidence Band', fontsize=12, fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Accuracy dengan smoothing
ax2 = axes[0, 1]
train_acc_smooth = pd.Series(train_acc_hist).rolling(window, center=True).mean()
val_acc_smooth = pd.Series(val_acc_hist).rolling(window, center=True).mean()
train_acc_std = pd.Series(train_acc_hist).rolling(window, center=True).std()
val_acc_std = pd.Series(val_acc_hist).rolling(window, center=True).std()

ax2.plot(train_acc_smooth.index, train_acc_smooth, label='Training Accuracy', color=CUSTOM_COLORS[2], linewidth=2)
ax2.fill_between(train_acc_smooth.index, 
                 train_acc_smooth - train_acc_std, 
                 train_acc_smooth + train_acc_std, 
                 alpha=0.3, color=CUSTOM_COLORS[2])
ax2.plot(val_acc_smooth.index, val_acc_smooth, label='Validation Accuracy', color=CUSTOM_COLORS[3], linewidth=2)
ax2.fill_between(val_acc_smooth.index, 
                 val_acc_smooth - val_acc_std, 
                 val_acc_smooth + val_acc_std, 
                 alpha=0.3, color=CUSTOM_COLORS[3])
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy')
ax2.set_title('Accuracy Curve with Confidence Band', fontsize=12, fontweight='bold')
ax2.legend()
ax2.grid(True, alpha=0.3)

# Phase Portrait (Loss vs Accuracy)
ax3 = axes[1, 0]
scatter = ax3.scatter(train_loss_hist, train_acc_hist, 
                      c=np.arange(len(train_loss_hist)), 
                      cmap=CUSTOM_CMAP, 
                      alpha=0.6, 
                      s=50,
                      edgecolors='white')
ax3.set_xlabel('Loss')
ax3.set_ylabel('Accuracy')
ax3.set_title('Phase Portrait: Loss vs Accuracy', fontsize=12, fontweight='bold')
plt.colorbar(scatter, ax=ax3, label='Epoch')
ax3.grid(True, alpha=0.3)

# Gradient Flow
ax4 = axes[1, 1]
gradients = np.abs(np.diff(train_loss_hist))
ax4.plot(gradients, color=CUSTOM_COLORS[0], linewidth=2, label='Loss Gradient')
ax4.fill_between(range(len(gradients)), 0, gradients, alpha=0.3, color=CUSTOM_COLORS[0])
ax4.axhline(y=np.mean(gradients), color='red', linestyle='--', label=f'Mean: {np.mean(gradients):.4f}')
ax4.set_xlabel('Epoch')
ax4.set_ylabel('|ΔLoss|')
ax4.set_title('Gradient Flow Analysis', fontsize=12, fontweight='bold')
ax4.legend()
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("advanced_learning_curves.png", dpi=300, bbox_inches='tight')
plt.show()

# =========================
# 6) Confusion Matrix Modern
# =========================
def plot_confusion_matrix_modern(cm, labels, title, save_path, normalize=False):
    if normalize:
        cm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1e-12)
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Create heatmap with custom colors
    im = ax.imshow(cm, cmap=CUSTOM_CMAP, interpolation='nearest', aspect='auto')
    
    # Add text annotations with improved styling
    fmt = ".2f" if normalize else "d"
    thresh = cm.max() / 1.5
    
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            text_color = "white" if cm[i, j] > thresh else "black"
            ax.text(j, i, format(cm[i, j], fmt),
                    ha="center", va="center",
                    color=text_color,
                    fontsize=8,
                    fontweight='bold' if cm[i, j] == cm[i].max() else 'normal',
                    bbox=dict(boxstyle="round,pad=0.3", 
                             facecolor=f'{CUSTOM_COLORS[0]}20' if cm[i, j] > thresh else 'white',
                             edgecolor='none',
                             alpha=0.7))
    
    # Customize ticks
    tick_marks = np.arange(len(labels))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    
    # Labels and title
    ax.set_xlabel('Predicted Label', fontsize=11, fontweight='bold')
    ax.set_ylabel('True Label', fontsize=11, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    
    # Add colorbar with custom styling
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=9)
    
    # Add grid for better readability
    ax.set_xticks(np.arange(cm.shape[1]+1)-0.5, minor=True)
    ax.set_yticks(np.arange(cm.shape[0]+1)-0.5, minor=True)
    ax.grid(which="minor", color="gray", linestyle='-', linewidth=0.5, alpha=0.3)
    ax.tick_params(which="minor", size=0)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

cm_raw = confusion_matrix(y_test, preds)
plot_confusion_matrix_modern(
    cm_raw, le.classes_,
    title="Confusion Matrix (Raw Counts)",
    save_path="confusion_matrix_raw_modern.png",
    normalize=False
)

plot_confusion_matrix_modern(
    cm_raw, le.classes_,
    title="Confusion Matrix (Normalized)",
    save_path="confusion_matrix_normalized_modern.png",
    normalize=True
)

# =========================
# 7) Table: CV mean ± std vs Hold-out dengan Visualisasi
# =========================
results_table = pd.DataFrame({
    "Metric": ["Accuracy", "Precision(macro)", "Recall(macro)", "F1(macro)", "ROC-AUC(macro,OVR)"],
    "CV Mean": mean_scores,
    "CV Std": std_scores,
    "Hold-out": [acc, prec, rec, f1, auc]
})

# Visualisasi tabel sebagai grouped bar chart (DIPERBAIKI)
fig = go.Figure()

x_vals = results_table["Metric"]
fig.add_trace(go.Bar(
    name='CV Mean',
    x=x_vals,
    y=results_table["CV Mean"],
    error_y=dict(type='data', array=results_table["CV Std"], visible=True),
    marker_color=CUSTOM_COLORS[0],
    opacity=0.8
))

fig.add_trace(go.Bar(
    name='Hold-out',
    x=x_vals,
    y=results_table["Hold-out"],
    marker_color=CUSTOM_COLORS[1],
    opacity=0.8
))

fig.update_layout(
    title='CV vs Hold-out Performance Comparison',
    xaxis_title='Metric',
    yaxis_title='Score',
    barmode='group',
    template='plotly_white',
    font=dict(size=12),
    width=800,
    height=500
)

fig.write_image("cv_vs_holdout_comparison.png", scale=2)
fig.show()

print("\n=== Summary Table (CV vs Hold-out) ===")
print(results_table)
results_table.to_csv("ann_cv_vs_holdout_summary.csv", index=False)

# =========================
# 8) Permutation Importance dengan Visualisasi Modern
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
    std_importances = np.zeros(X.shape[1], dtype=float)
    
    for i in range(X.shape[1]):
        drops = []
        for _ in range(n_repeats):
            X_perm = X.copy()
            perm_idx = rng.permutation(X_perm.shape[0])
            X_perm[:, i] = X_perm[perm_idx, i]
            perm_preds = np.argmax(predict_proba_np(X_perm), axis=1)
            drops.append(baseline_acc - accuracy_score(y, perm_preds))
        importances[i] = float(np.mean(drops))
        std_importances[i] = float(np.std(drops))
    
    return importances, std_importances

perm_imp, perm_std = permutation_importance(X_test, y_test, n_repeats=10, seed=42)
perm_df = pd.DataFrame({
    "feature": feature_names,
    "perm_importance_acc_drop": perm_imp,
    "perm_importance_std": perm_std
}).sort_values("perm_importance_acc_drop", ascending=False)

print("\n[Permutation Importance] Accuracy drop per feature:\n", perm_df)
perm_df.to_csv("permutation_importance.csv", index=False)

# Visualisasi Permutation Importance dengan error bars
fig, ax = plt.subplots(figsize=(10, 6))
y_pos = np.arange(len(perm_df))
bars = ax.barh(y_pos, perm_df["perm_importance_acc_drop"], 
               xerr=perm_df["perm_importance_std"],
               color=CUSTOM_COLORS[0], 
               alpha=0.8,
               error_kw=dict(ecolor='black', lw=1, capsize=3))

ax.set_yticks(y_pos)
ax.set_yticklabels(perm_df["feature"][::-1])
ax.set_xlabel('Accuracy Drop after Permutation', fontsize=11, fontweight='bold')
ax.set_title('Permutation Importance with Confidence Intervals', fontsize=14, fontweight='bold')
ax.invert_yaxis()

# Add value labels
for i, (v, std) in enumerate(zip(perm_df["perm_importance_acc_drop"], perm_df["perm_importance_std"])):
    ax.text(v + std + 0.002, i, f'{v:.4f} ± {std:.4f}', 
            va='center', fontsize=9, fontweight='bold')

plt.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig("permutation_importance_modern.png", dpi=300, bbox_inches='tight')
plt.show()

# =========================
# 9) SHAP dengan Visualisasi Modern
# =========================
bg_size = 200
background = shap.sample(X_train, bg_size, random_state=42)
explainer = shap.KernelExplainer(predict_proba_np, background)

explain_n = 50
X_explain = X_test[:explain_n]
shap_values = explainer.shap_values(X_explain, nsamples=300)

if isinstance(shap_values, list):
    sv = np.stack(shap_values, axis=-1)
else:
    sv = np.array(shap_values)
    if sv.ndim == 2:
        sv = sv[..., np.newaxis]

# Global SHAP importance
shap_abs_mean_global = np.mean(np.abs(sv), axis=(0, 2))
imp_global = pd.DataFrame({
    "feature": feature_names,
    "mean_abs_shap": shap_abs_mean_global
}).sort_values("mean_abs_shap", ascending=False)

print("\n[GLOBAL SHAP] mean(|SHAP|) across classes & samples:\n", imp_global)
imp_global.to_csv("shap_global_importance.csv", index=False)

# SHAP vs Permutation Comparison
comparison_df = imp_global.merge(perm_df, on="feature")

# Parallel Coordinates Plot (DIPERBAIKI)
fig = go.Figure(data=
    go.Parcoords(
        line=dict(color=comparison_df.index,
                 colorscale=CUSTOM_COLORS,
                 showscale=False),
        dimensions=list([
            dict(range=[0, comparison_df['mean_abs_shap'].max()],
                 label='SHAP Value', 
                 values=comparison_df['mean_abs_shap']),
            dict(range=[0, comparison_df['perm_importance_acc_drop'].max()],
                 label='Permutation Importance', 
                 values=comparison_df['perm_importance_acc_drop']),
            dict(tickvals=list(range(len(comparison_df))),
                 ticktext=comparison_df['feature'].tolist(),
                 label='Features', 
                 values=list(range(len(comparison_df))))
        ])
    )
)

fig.update_layout(
    title='Parallel Coordinates: SHAP vs Permutation Importance',
    font=dict(size=12),
    width=800,
    height=500
)

fig.write_image("shap_vs_perm_parallel.png", scale=2)
fig.show()

# 3D Scatter Plot: SHAP vs Permutation vs Feature Importance
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')

for i, row in comparison_df.iterrows():
    ax.scatter(row['mean_abs_shap'], 
               row['perm_importance_acc_drop'], 
               i,
               s=200,
               color=CUSTOM_COLORS[i % len(CUSTOM_COLORS)],
               alpha=0.8,
               edgecolors='black',
               label=row['feature'])

ax.set_xlabel('SHAP Importance', fontsize=11, fontweight='bold')
ax.set_ylabel('Permutation Importance', fontsize=11, fontweight='bold')
ax.set_zlabel('Feature Rank', fontsize=11, fontweight='bold')
ax.set_title('3D Feature Importance Comparison', fontsize=14, fontweight='bold')
ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
ax.view_init(elev=20, azim=45)

plt.tight_layout()
plt.savefig("3d_feature_importance.png", dpi=300, bbox_inches='tight')
plt.show()

# Save comparison
comparison_df.to_csv("shap_vs_permutation.csv", index=False)

# Class to plot
probs0 = predict_proba_np(X_explain[0:1])[0]
class_to_plot = int(np.argmax(probs0))
class_name = le.classes_[class_to_plot]
print("Class to plot:", class_to_plot, "-", class_name)

sv_class = sv[:, :, class_to_plot]
ev = explainer.expected_value
base_value = ev[class_to_plot] if isinstance(ev, (list, np.ndarray)) else ev

OUTDIR = "shap_outputs_modern"
os.makedirs(OUTDIR, exist_ok=True)

# Advanced SHAP Summary Plot
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 1. Beeswarm dengan custom colors
ax1 = axes[0, 0]
shap.summary_plot(sv_class, X_explain, feature_names=feature_names, 
                  show=False, plot_size=None, color_bar=True, cmap=CUSTOM_CMAP)
ax1.set_title(f'SHAP Beeswarm - {class_name}', fontsize=12, fontweight='bold')
ax1.grid(True, alpha=0.3)

# 2. Violin plot
ax2 = axes[0, 1]
shap.summary_plot(sv_class, X_explain, feature_names=feature_names, 
                  plot_type="violin", show=False, color=CUSTOM_COLORS[0])
ax2.set_title(f'SHAP Violin - {class_name}', fontsize=12, fontweight='bold')
ax2.grid(True, alpha=0.3)

# 3. Bar plot dengan error bars
ax3 = axes[1, 0]
mean_shap = np.abs(sv_class).mean(axis=0)
std_shap = np.abs(sv_class).std(axis=0)
y_pos = np.arange(len(feature_names))
ax3.barh(y_pos, mean_shap, xerr=std_shap, 
         color=CUSTOM_COLORS, alpha=0.8, error_kw=dict(ecolor='black', lw=1, capsize=3))
ax3.set_yticks(y_pos)
ax3.set_yticklabels(feature_names)
ax3.set_xlabel('Mean(|SHAP Value|)', fontsize=11, fontweight='bold')
ax3.set_title(f'SHAP Feature Importance - {class_name}', fontsize=12, fontweight='bold')
ax3.invert_yaxis()
ax3.grid(True, alpha=0.3)

# 4. Heatmap
ax4 = axes[1, 1]
sorted_idx = np.argsort(mean_shap)[::-1]
heatmap_data = sv_class[:, sorted_idx].T
im = ax4.imshow(heatmap_data, aspect='auto', cmap=CUSTOM_CMAP, interpolation='nearest')
ax4.set_xticks([])
ax4.set_yticks(np.arange(len(feature_names)))
ax4.set_yticklabels([feature_names[i] for i in sorted_idx])
ax4.set_title(f'SHAP Value Heatmap - {class_name}', fontsize=12, fontweight='bold')
plt.colorbar(im, ax=ax4, fraction=0.046, pad=0.04)

plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, f"shap_summary_comprehensive_{class_name}.png"), dpi=300, bbox_inches='tight')
plt.show()

# Interactive SHAP Force Plot dengan Plotly
fig = go.Figure()

for i in range(min(10, len(X_explain))):
    fig.add_trace(go.Scatter(
        x=feature_names,
        y=sv_class[i],
        mode='lines+markers',
        name=f'Sample {i}',
        line=dict(width=2, color=CUSTOM_COLORS[i % len(CUSTOM_COLORS)]),
        marker=dict(size=8),
        opacity=0.7
    ))

fig.update_layout(
    title=f'SHAP Values Across Samples - {class_name}',
    xaxis_title='Features',
    yaxis_title='SHAP Value',
    hovermode='x unified',
    template='plotly_white',
    font=dict(size=12),
    width=800,
    height=500
)

fig.write_html(os.path.join(OUTDIR, f"shap_interactive_{class_name}.html"))
fig.write_image(os.path.join(OUTDIR, f"shap_interactive_{class_name}.png"), scale=2)

# SHAP Dependence Plot 3D
fig = plt.figure(figsize=(14, 10))
for idx, feature in enumerate(feature_names[:4]):
    ax = fig.add_subplot(2, 2, idx + 1, projection='3d')
    
    feature_idx = feature_names.index(feature)
    interaction_idx = np.argmax(np.abs(np.corrcoef(X_explain[:, feature_idx], sv_class.T)[0, 1:]))
    
    scatter = ax.scatter(X_explain[:, feature_idx], 
                         X_explain[:, interaction_idx], 
                         sv_class[:, feature_idx],
                         c=sv_class[:, feature_idx],
                         cmap=CUSTOM_CMAP,
                         s=50,
                         alpha=0.7,
                         edgecolors='black')
    
    ax.set_xlabel(feature, fontsize=10)
    ax.set_ylabel(feature_names[interaction_idx], fontsize=10)
    ax.set_zlabel('SHAP Value', fontsize=10)
    ax.set_title(f'3D Dependence: {feature} vs {feature_names[interaction_idx]}', fontsize=11, fontweight='bold')
    ax.view_init(elev=25, azim=45)

plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, f"shap_3d_dependence_{class_name}.png"), dpi=300, bbox_inches='tight')
plt.show()

print("\n✅ Advanced Visualizations Done. Outputs saved:")
print(" - 3d_learning_curves.png")
print(" - taylor_diagram.png")
print(" - radar_chart.png")
print(" - advanced_learning_curves.png")
print(" - confusion_matrix_raw_modern.png")
print(" - confusion_matrix_normalized_modern.png")
print(" - cv_vs_holdout_comparison.png")
print(" - permutation_importance_modern.png")
print(" - shap_vs_perm_parallel.png")
print(" - 3d_feature_importance.png")
print(" - ann_cv_vs_holdout_summary.csv")
print(" - permutation_importance.csv")
print(" - shap_global_importance.csv")
print(" - shap_vs_permutation.csv")
print(f" - Advanced SHAP plots in folder: {OUTDIR}")