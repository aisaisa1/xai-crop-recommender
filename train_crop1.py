# train_high_accuracy.py
import os
import sys
import numpy as np
import pandas as pd
import pickle
import warnings
warnings.filterwarnings('ignore')
from datetime import datetime
import json

sys.path.append(r"D:\semester 7\skripsi\code\xai new\openxai")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.utils.class_weight import compute_class_weight

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt

# Import model
try:
    from openxai.model import RobustCropANN
    print("✅ Model imported successfully")
except ImportError as e:
    print(f"❌ Error: {e}")
    sys.exit(1)

# Set seeds untuk reproducibility
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# ============================================================================
# CONFIGURASI AGGRESIF UNTUK HIGH ACCURACY
# ============================================================================
class AggressiveConfig:
    # TRAINING PARAMETERS FOR HIGH ACCURACY
    EPOCHS = 300                    # More epochs
    BATCH_SIZE = 32                 # Smaller batch for better gradient
    PATIENCE = 50                   # More patience before stopping
    LEARNING_RATE = 0.001
    WEIGHT_DECAY = 0.0001           # Less regularization
    DROPOUT_RATE = 0.3              # Reduced dropout
    HIDDEN_SIZE = 256               # Larger model
    
    # ADVANCED TECHNIQUES
    USE_SWATS = True                # Switch from Adam to SGD
    SWITCH_EPOCH = 150              # When to switch
    USE_CYCLIC_LR = True            # Cyclic learning rate
    MIN_LR = 1e-6
    MAX_LR = 0.01
    
    # AUGMENTATION
    USE_NOISE_AUGMENTATION = True   # Add noise to training
    NOISE_STD = 0.01
    
    # ENSEMBLE
    USE_MODEL_AVERAGING = True      # Average last few models
    AVERAGE_WINDOW = 10

config = AggressiveConfig()

# ============================================================================
# LOAD DATASET
# ============================================================================
DATASET_PATH = 'D:/semester 7/skripsi/code/xai new/data/crop_recommendation/BackupCrop_Recommendation.csv'

print("="*80)
print("HIGH ACCURACY CROP MODEL TRAINING - RCA (Robust Crop Advisor)")
print("="*80)

print(f"\n📂 Loading dataset: {DATASET_PATH}")
crop_data = pd.read_csv(DATASET_PATH)

# CEK KOLOM YANG ADA
print(f"\n🔍 Dataset Info:")
print(f"Shape: {crop_data.shape}")
print(f"Columns: {crop_data.columns.tolist()}")
print(f"\nFirst 3 rows:")
print(crop_data.head(3))

# Tentukan fitur dengan FLEXIBILITY
possible_features = [
    ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall'],
    ['N', 'P', 'K', 'Temperature', 'Humidity', 'ph', 'Rainfall'],
    ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall', 'label']
]

feature_names = None
for feat_list in possible_features:
    # Cek apakah semua fitur ada di dataset
    available = [f for f in feat_list if f in crop_data.columns]
    if len(available) >= 7:  # Minimal 7 fitur
        feature_names = available[:7]  # Ambil 7 pertama
        print(f"✅ Found matching features: {feature_names}")
        break

if feature_names is None:
    # Fallback: ambil semua kolom numerik kecuali label
    numeric_cols = crop_data.select_dtypes(include=[np.number]).columns.tolist()
    if 'label' in crop_data.columns:
        if 'label' in numeric_cols:
            numeric_cols.remove('label')
    feature_names = numeric_cols[:7]  # Ambil 7 fitur numerik
    print(f"⚠️ Using fallback features: {feature_names}")

print(f"\n📊 Using {len(feature_names)} features: {feature_names}")

X = crop_data[feature_names].values

# ============================================================================
# PREPROCESSING DENGAN DATA AUGMENTATION
# ============================================================================
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(crop_data['label'])
classes = label_encoder.classes_
num_classes = len(classes)

print(f"\n📈 Class Distribution:")
unique, counts = np.unique(y, return_counts=True)
for cls, count in zip(unique, counts):
    cls_name = label_encoder.inverse_transform([cls])[0]
    print(f"  {cls_name:15s}: {count:3d} samples")

# SPLIT DATA DENGAN STRATIFICATION
# 80% train, 10% val, 10% test (untuk lebih banyak data training)
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.1, random_state=SEED, stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.111, random_state=SEED, stratify=y_temp
)  # 0.111 dari 90% = 10% dari total

print(f"\n📊 Data Split (80-10-10):")
print(f"  Training:   {X_train.shape[0]} samples ({X_train.shape[0]/len(X)*100:.1f}%)")
print(f"  Validation: {X_val.shape[0]} samples ({X_val.shape[0]/len(X)*100:.1f}%)")
print(f"  Test:       {X_test.shape[0]} samples ({X_test.shape[0]/len(X)*100:.1f}%)")

# SCALING
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# CLASS WEIGHTS
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train),
    y=y_train
)
class_weights_tensor = torch.FloatTensor(class_weights)

# ============================================================================
# DATA AUGMENTATION FUNCTION
# ============================================================================
def augment_data(X, y, noise_std=0.01, multiplier=2):
    """Augment data dengan noise"""
    X_augmented = []
    y_augmented = []
    
    for i in range(len(X)):
        # Original data
        X_augmented.append(X[i])
        y_augmented.append(y[i])
        
        # Augmented versions
        for _ in range(multiplier - 1):
            noise = np.random.normal(0, noise_std, X[i].shape)
            X_augmented.append(X[i] + noise)
            y_augmented.append(y[i])
    
    return np.array(X_augmented), np.array(y_augmented)

if config.USE_NOISE_AUGMENTATION:
    print(f"\n🔧 Applying data augmentation (noise std={config.NOISE_STD})")
    X_train_augmented, y_train_augmented = augment_data(
        X_train_scaled, y_train, 
        noise_std=config.NOISE_STD,
        multiplier=2
    )
    print(f"  Training samples increased: {len(X_train_scaled)} → {len(X_train_augmented)}")
else:
    X_train_augmented, y_train_augmented = X_train_scaled, y_train

# ============================================================================
# MODEL ARCHITECTURE YANG LEBIH BESAR
# ============================================================================
class HighAccuracyCropANN(nn.Module):
    """Larger model untuk high accuracy"""
    # Di dalam class HighAccuracyCropANN, tambahkan:

    def __init__(self, input_dim, num_classes, hidden_size=256, dropout_rate=0.3):
        super(HighAccuracyCropANN, self).__init__()
        self.name = 'HighAccuracyCropANN'
        
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.BatchNorm1d(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            
            nn.Linear(hidden_size, hidden_size * 2),
            nn.BatchNorm1d(hidden_size * 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            
            nn.Linear(hidden_size * 2, hidden_size),
            nn.BatchNorm1d(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            
            nn.Linear(hidden_size, hidden_size // 2),
            nn.BatchNorm1d(hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            
            nn.Linear(hidden_size // 2, num_classes)
        )
        
    def forward(self, x):
        return self.model(x)
    
    def predict(self, x):
    #"""Method untuk LIME/SHAP compatibility"""
        if isinstance(x, np.ndarray):
            x = torch.FloatTensor(x)
        with torch.no_grad():
            outputs = self(x)
            return outputs.numpy() if hasattr(outputs, 'numpy') else outputs.detach().cpu().numpy()

    def predict_proba(self, x):
        """Method untuk LIME compatibility"""
        if isinstance(x, np.ndarray):
            x = torch.FloatTensor(x)
        with torch.no_grad():
            outputs = self(x)
            probs = torch.softmax(outputs, dim=-1)
            return probs.numpy() if hasattr(probs, 'numpy') else probs.detach().cpu().numpy()
    

print(f"\n🧠 Creating Large Model Architecture:")
print(f"  Input dimension: {X_train_augmented.shape[1]}")
print(f"  Number of classes: {num_classes}")
print(f"  Hidden size: {config.HIDDEN_SIZE}")
print(f"  Dropout rate: {config.DROPOUT_RATE}")

model = HighAccuracyCropANN(
    input_dim=X_train_augmented.shape[1],
    num_classes=num_classes,
    hidden_size=config.HIDDEN_SIZE,
    dropout_rate=config.DROPOUT_RATE
)

print(f"  Total parameters: {sum(p.numel() for p in model.parameters()):,}")

# ============================================================================
# ADVANCED TRAINING STRATEGY
# ============================================================================
def train_high_accuracy(model, X_train, y_train, X_val, y_val, config, device='cpu'):
    model = model.to(device)
    
    # Data loaders
    train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train))
    val_dataset = TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_val))
    
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, 
                            shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, 
                          shuffle=False, pin_memory=True)
    
    # Phase 1: Adam optimizer (fast convergence)
    adam_optimizer = optim.Adam(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY
    )
    
    # Phase 2: SGD optimizer (better final accuracy)
    sgd_optimizer = optim.SGD(
        model.parameters(),
        lr=config.LEARNING_RATE / 10,
        momentum=0.9,
        weight_decay=config.WEIGHT_DECAY,
        nesterov=True
    )
    
    # Cyclic learning rate scheduler
    if config.USE_CYCLIC_LR:
        scheduler = optim.lr_scheduler.CyclicLR(
            adam_optimizer,
            base_lr=config.MIN_LR,
            max_lr=config.MAX_LR,
            step_size_up=20,
            cycle_momentum=False
        )
    else:
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            adam_optimizer, mode='max', factor=0.5, patience=15
        )
    
    # Loss function
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor.to(device))
    
    # Training history
    history = {
        'train_loss': [], 'val_loss': [],
        'train_acc': [], 'val_acc': [],
        'train_f1': [], 'val_f1': [],
        'learning_rate': []
    }
    
    # Model averaging
    if config.USE_MODEL_AVERAGING:
        model_states = []
    
    best_val_acc = 0.0
    best_model_state = None
    patience_counter = 0
    
    print(f"\n🚀 Starting aggressive training for {config.EPOCHS} epochs...")
    print(f"   Using device: {device}")
    print(f"   Strategy: {'Adam → SGD' if config.USE_SWATS else 'Adam only'}")
    print(f"   Augmentation: {'Yes' if config.USE_NOISE_AUGMENTATION else 'No'}")
    
    for epoch in range(config.EPOCHS):
        # Switch optimizer jika sudah mencapai epoch tertentu
        if config.USE_SWATS and epoch >= config.SWITCH_EPOCH:
            optimizer = sgd_optimizer
            phase = "SGD"
        else:
            optimizer = adam_optimizer
            phase = "Adam"
        
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        train_preds = []
        train_targets = []
        
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            
            # Add noise during training (additional augmentation)
            if config.USE_NOISE_AUGMENTATION and epoch < config.SWITCH_EPOCH:
                noise = torch.randn_like(batch_X) * config.NOISE_STD
                batch_X = batch_X + noise
            
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            train_correct += (predicted == batch_y).sum().item()
            train_total += batch_y.size(0)
            
            train_preds.extend(predicted.cpu().numpy())
            train_targets.extend(batch_y.cpu().numpy())
        
        # Update scheduler
        if config.USE_CYCLIC_LR:
            scheduler.step()
        else:
            scheduler.step(train_loss / len(train_loader))
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        val_preds = []
        val_targets = []
        
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                val_loss += loss.item()
                
                _, predicted = torch.max(outputs, 1)
                val_correct += (predicted == batch_y).sum().item()
                val_total += batch_y.size(0)
                
                val_preds.extend(predicted.cpu().numpy())
                val_targets.extend(batch_y.cpu().numpy())
        
        # Calculate metrics
        train_acc = train_correct / train_total
        val_acc = val_correct / val_total
        train_f1 = f1_score(train_targets, train_preds, average='weighted', zero_division=0)
        val_f1 = f1_score(val_targets, val_preds, average='weighted', zero_division=0)
        
        # Store history
        history['train_loss'].append(train_loss / len(train_loader))
        history['val_loss'].append(val_loss / len(val_loader))
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['train_f1'].append(train_f1)
        history['val_f1'].append(val_f1)
        history['learning_rate'].append(optimizer.param_groups[0]['lr'])
        
        # Store model states for averaging
        if config.USE_MODEL_AVERAGING and epoch >= config.EPOCHS - config.AVERAGE_WINDOW:
            model_states.append(model.state_dict().copy())
        
        # Early stopping check (berdasarkan validation accuracy)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()
            patience_counter = 0
            # Save checkpoint
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_acc': val_acc,
                'optimizer_state_dict': optimizer.state_dict(),
            }, f'checkpoint_best.pth')
        else:
            patience_counter += 1
        
        # Print progress
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f'Epoch {epoch+1:3d}/{config.EPOCHS} [{phase}]: '
                  f'Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f} | '
                  f'LR: {optimizer.param_groups[0]["lr"]:.6f}')
        
        # Early stopping dengan patience besar
        if patience_counter >= config.PATIENCE:
            print(f'\n⏹️ Early stopping at epoch {epoch+1}')
            print(f'   Best validation accuracy: {best_val_acc:.4f}')
            break
    
    # Apply model averaging jika digunakan
    if config.USE_MODEL_AVERAGING and model_states:
        print(f"\n🔧 Applying model averaging (last {len(model_states)} epochs)")
        averaged_state = model_states[0]
        for key in averaged_state.keys():
            # Average weights
            weights = [state[key].float() for state in model_states]
            averaged_state[key] = torch.stack(weights).mean(dim=0)
        model.load_state_dict(averaged_state)
        print(f"   Model averaging applied")
    
    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(f"\n✅ Loaded best model with validation accuracy: {best_val_acc:.4f}")
    
    return model, history

# ============================================================================
# 🏃‍♂️ TRAINING EXECUTION
# ============================================================================
print("\n" + "="*80)
print("STARTING AGGRESSIVE TRAINING")
print("="*80)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

model, history = train_high_accuracy(
    model=model,
    X_train=X_train_augmented,
    y_train=y_train_augmented,
    X_val=X_val_scaled,
    y_val=y_val,
    config=config,
    device=device
)

# ============================================================================
# 📊 EVALUASI KOMPREHENSIF
# ============================================================================
print("\n" + "="*80)
print("COMPREHENSIVE EVALUATION")
print("="*80)

def evaluate_comprehensive(model, X, y, split_name, device='cpu'):
    model.eval()
    with torch.no_grad():
        X_tensor = torch.FloatTensor(X).to(device)
        outputs = model(X_tensor)
        _, predicted = torch.max(outputs, 1)
        y_pred = predicted.cpu().numpy()
    
    accuracy = accuracy_score(y, y_pred)
    precision = precision_score(y, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y, y_pred, average='weighted', zero_division=0)
    
    # Per-class accuracy
    per_class_acc = []
    for cls in np.unique(y):
        mask = y == cls
        if np.sum(mask) > 0:
            cls_acc = accuracy_score(y[mask], y_pred[mask])
            per_class_acc.append(cls_acc)
    
    print(f"\n📊 {split_name} Set Performance:")
    print(f"  Overall Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  Precision:         {precision:.4f}")
    print(f"  Recall:            {recall:.4f}")
    print(f"  F1-Score:          {f1:.4f}")
    print(f"  Min Class Acc:     {min(per_class_acc):.4f}")
    print(f"  Max Class Acc:     {max(per_class_acc):.4f}")
    print(f"  Mean Class Acc:    {np.mean(per_class_acc):.4f}")
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'per_class_acc': per_class_acc
    }, y_pred

# Evaluate semua set
train_metrics, train_preds = evaluate_comprehensive(
    model, X_train_scaled, y_train, "Training", device
)

val_metrics, val_preds = evaluate_comprehensive(
    model, X_val_scaled, y_val, "Validation", device
)

test_metrics, test_preds = evaluate_comprehensive(
    model, X_test_scaled, y_test, "Test", device
)

# ============================================================================
# 💾 SAVE MODEL - SIMPLE AND ORGANIZED VERSION
# ============================================================================
print("\n" + "="*80)
print("SAVING HIGH-ACCURACY MODEL (RCA)")
print("="*80)

# Buat direktori jika belum ada
model_dir = r"D:\semester 7\skripsi\code\xai new\models\pretrained"
preprocess_dir = r"D:\semester 7\skripsi\code\xai new\data\crop_recommendation"
reports_dir = r"D:\semester 7\skripsi\code\xai new\reports\training"

os.makedirs(model_dir, exist_ok=True)
os.makedirs(preprocess_dir, exist_ok=True)
os.makedirs(reports_dir, exist_ok=True)

# 1. SIMPAN MODEL UTAMA (rca.pt)
model_path = os.path.join(model_dir, "rca.pt")

# Hanya simpan yang benar-benar diperlukan
save_dict = {
    'model_state_dict': model.state_dict(),
    'input_dim': X_train_scaled.shape[1],
    'num_classes': num_classes,
    'feature_names': feature_names,
    'classes': classes.tolist(),
    'model_architecture': {
        'hidden_size': config.HIDDEN_SIZE,
        'dropout_rate': config.DROPOUT_RATE
    },
    'training_info': {
        'test_accuracy': float(test_metrics['accuracy']),
        'epochs_trained': len(history['train_acc']),
        'best_val_acc': max(history['val_acc']) if history['val_acc'] else 0.0
    }
}

torch.save(save_dict, model_path)
print(f"✅ Model utama disimpan: {model_path}")

# 2. SIMPAN SCALER DAN LABEL ENCODER (rca_scaler.pkl dan rca_label_encoder.pkl)
scaler_path = os.path.join(preprocess_dir, "rca_scaler.pkl")
encoder_path = os.path.join(preprocess_dir, "rca_label_encoder.pkl")

# Simpan scaler
with open(scaler_path, 'wb') as f:
    pickle.dump({
        'scaler': scaler,
        'feature_names': feature_names
    }, f)
print(f"✅ Scaler disimpan: {scaler_path}")

# Simpan label encoder
with open(encoder_path, 'wb') as f:
    pickle.dump({
        'label_encoder': label_encoder,
        'classes': classes.tolist()
    }, f)
print(f"✅ Label encoder disimpan: {encoder_path}")

# 3. SIMPAN VISUALIZATION
print("\n📈 GENERATING VISUALIZATIONS...")
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# Loss
axes[0, 0].plot(history['train_loss'], label='Train', linewidth=2)
axes[0, 0].plot(history['val_loss'], label='Validation', linewidth=2)
axes[0, 0].set_title('Training & Validation Loss', fontsize=12, fontweight='bold')
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('Loss')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Accuracy
axes[0, 1].plot(history['train_acc'], label='Train', linewidth=2)
axes[0, 1].plot(history['val_acc'], label='Validation', linewidth=2)
axes[0, 1].set_title('Training & Validation Accuracy', fontsize=12, fontweight='bold')
axes[0, 1].set_xlabel('Epoch')
axes[0, 1].set_ylabel('Accuracy')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# F1 Score
axes[0, 2].plot(history['train_f1'], label='Train', linewidth=2)
axes[0, 2].plot(history['val_f1'], label='Validation', linewidth=2)
axes[0, 2].set_title('Training & Validation F1 Score', fontsize=12, fontweight='bold')
axes[0, 2].set_xlabel('Epoch')
axes[0, 2].set_ylabel('F1 Score')
axes[0, 2].legend()
axes[0, 2].grid(True, alpha=0.3)

# Learning Rate
axes[1, 0].plot(history['learning_rate'], linewidth=2, color='purple')
axes[1, 0].set_title('Learning Rate Schedule', fontsize=12, fontweight='bold')
axes[1, 0].set_xlabel('Epoch')
axes[1, 0].set_ylabel('Learning Rate (log scale)')
axes[1, 0].set_yscale('log')
axes[1, 0].grid(True, alpha=0.3)

# Final Metrics Comparison
metrics = ['Accuracy', 'Precision', 'Recall', 'F1']
train_vals = [train_metrics['accuracy'], train_metrics['precision'], 
              train_metrics['recall'], train_metrics['f1']]
test_vals = [test_metrics['accuracy'], test_metrics['precision'], 
             test_metrics['recall'], test_metrics['f1']]

x = np.arange(len(metrics))
axes[1, 1].bar(x - 0.2, train_vals, 0.4, label='Training', color='blue', alpha=0.7)
axes[1, 1].bar(x + 0.2, test_vals, 0.4, label='Test', color='red', alpha=0.7)
axes[1, 1].set_title('Final Performance Comparison', fontsize=12, fontweight='bold')
axes[1, 1].set_xticks(x)
axes[1, 1].set_xticklabels(metrics, rotation=45)
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3, axis='y')

# Per-class Accuracy
class_names = [f'{cls[:10]}...' if len(cls) > 10 else cls for cls in classes]
x_pos = range(len(test_metrics['per_class_acc']))
bars = axes[1, 2].bar(x_pos, test_metrics['per_class_acc'])
axes[1, 2].set_title('Per-class Test Accuracy', fontsize=12, fontweight='bold')
axes[1, 2].set_xlabel('Class')
axes[1, 2].set_ylabel('Accuracy')
axes[1, 2].set_xticks(x_pos)
axes[1, 2].set_xticklabels(class_names, rotation=45, ha='right')
axes[1, 2].grid(True, alpha=0.3, axis='y')

# Warna bar berdasarkan accuracy
for bar, acc in zip(bars, test_metrics['per_class_acc']):
    if acc >= 0.9:
        bar.set_color('green')
    elif acc >= 0.8:
        bar.set_color('yellow')
    else:
        bar.set_color('red')

plt.suptitle('RCA Model Training Results', fontsize=16, fontweight='bold')
plt.tight_layout()
plot_path = os.path.join(reports_dir, "rca_training_plot.png")
plt.savefig(plot_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ Plot visualisasi disimpan: {plot_path}")

# 4. SIMPAN DETAILED REPORT (TXT)
report_path = os.path.join(reports_dir, "rca_training_report.txt")

report = f"""
=======================================================
HIGH ACCURACY CROP RECOMMENDATION MODEL - RCA
=======================================================
Training Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Model Name: RCA (Robust Crop Advisor)
Target Location: {model_dir}

=======================================================
MODEL PERFORMANCE SUMMARY
=======================================================
Test Accuracy:    {test_metrics['accuracy']:.4f} ({test_metrics['accuracy']*100:.2f}%)
Test Precision:   {test_metrics['precision']:.4f}
Test Recall:      {test_metrics['recall']:.4f}
Test F1-Score:    {test_metrics['f1']:.4f}

Training Accuracy:  {train_metrics['accuracy']:.4f}
Validation Accuracy: {val_metrics['accuracy']:.4f}

Generalization Gap (Train-Test): {train_metrics['accuracy'] - test_metrics['accuracy']:.4f}
Overfitting Level: {'Minimal (< 0.02)' if (train_metrics['accuracy'] - test_metrics['accuracy']) < 0.02 else 'Low (< 0.05)' if (train_metrics['accuracy'] - test_metrics['accuracy']) < 0.05 else 'Moderate'}

=======================================================
MODEL ARCHITECTURE
=======================================================
Input Features: {len(feature_names)} 
Features: {', '.join(feature_names)}
Number of Classes: {num_classes}
Classes: {', '.join(classes)}
Hidden Layer Size: {config.HIDDEN_SIZE}
Dropout Rate: {config.DROPOUT_RATE}
Total Parameters: {sum(p.numel() for p in model.parameters()):,}

=======================================================
TRAINING CONFIGURATION
=======================================================
Epochs Trained: {len(history['train_acc'])}
Batch Size: {config.BATCH_SIZE}
Learning Rate: {config.LEARNING_RATE}
Weight Decay: {config.WEIGHT_DECAY}
Early Stopping Patience: {config.PATIENCE}
Data Augmentation: {'Yes' if config.USE_NOISE_AUGMENTATION else 'No'}
Model Averaging: {'Yes' if config.USE_MODEL_AVERAGING else 'No'}

=======================================================
DATASET INFORMATION
=======================================================
Total Samples: {len(X)}
Training Samples: {len(X_train)} ({len(X_train)/len(X)*100:.1f}%)
Validation Samples: {len(X_val)} ({len(X_val)/len(X)*100:.1f}%)
Test Samples: {len(X_test)} ({len(X_test)/len(X)*100:.1f}%)

Class Distribution:
"""

# Add class distribution
for i, cls_name in enumerate(classes):
    count = np.sum(y == i)
    percentage = count / len(y) * 100
    report += f"- {cls_name:20s}: {count:4d} samples ({percentage:5.1f}%)\n"

report += f"""
=======================================================
PER-CLASS PERFORMANCE (TEST SET)
=======================================================
"""

# Add per-class performance
for i, cls_name in enumerate(classes):
    cls_acc = test_metrics['per_class_acc'][i] if i < len(test_metrics['per_class_acc']) else 0
    status = "✅" if cls_acc >= 0.9 else "⚠️" if cls_acc >= 0.8 else "❌"
    report += f"- {status} {cls_name:20s}: {cls_acc:.4f} ({cls_acc*100:.2f}%)\n"

report += f"""
=======================================================
FILES SAVED
=======================================================
1. Model File:         {model_path}
2. Scaler:             {scaler_path}
3. Label Encoder:      {encoder_path}
4. Training Plot:      {plot_path}
5. This Report:        {report_path}

=======================================================
RECOMMENDATIONS
=======================================================
"""

# Add recommendations
if test_metrics['accuracy'] >= 0.98:
    report += "✅ EXCELLENT - Model ready for production deployment\n"
    report += "   Confidence level: Very High (> 98% accuracy)\n"
elif test_metrics['accuracy'] >= 0.95:
    report += "⚠️ GOOD - Model suitable for production with monitoring\n"
    report += "   Suggested improvements:\n"
    report += "   - Increase training epochs to 400\n"
    report += "   - Reduce dropout to 0.2\n"
    report += "   - Add more diverse augmentation\n"
else:
    report += "❌ NEEDS IMPROVEMENT - Not ready for production\n"
    report += "   Required actions:\n"
    report += "   - Collect more training data\n"
    report += "   - Check for data quality issues\n"
    report += "   - Consider feature engineering\n"

report += f"""
=======================================================
END OF REPORT
=======================================================
"""

with open(report_path, 'w', encoding='utf-8') as f:
    f.write(report)
print(f"✅ Report detail disimpan: {report_path}")

# 5. SIMPAN METRICS IN JSON FORMAT (for programmatic access)
metrics_json_path = os.path.join(reports_dir, "rca_metrics.json")

metrics_data = {
    'model_info': {
        'name': 'RCA',
        'version': '1.0',
        'date_trained': datetime.now().isoformat(),
        'input_dim': int(X_train_scaled.shape[1]),
        'num_classes': int(num_classes),
        'features': feature_names,
        'classes': classes.tolist()
    },
    'performance': {
        'train': {
            'accuracy': float(train_metrics['accuracy']),
            'precision': float(train_metrics['precision']),
            'recall': float(train_metrics['recall']),
            'f1': float(train_metrics['f1'])
        },
        'validation': {
            'accuracy': float(val_metrics['accuracy']),
            'precision': float(val_metrics['precision']),
            'recall': float(val_metrics['recall']),
            'f1': float(val_metrics['f1'])
        },
        'test': {
            'accuracy': float(test_metrics['accuracy']),
            'precision': float(test_metrics['precision']),
            'recall': float(test_metrics['recall']),
            'f1': float(test_metrics['f1']),
            'per_class_accuracy': [float(acc) for acc in test_metrics['per_class_acc']]
        }
    },
    'training_history': {
        'train_loss': [float(loss) for loss in history['train_loss']],
        'val_loss': [float(loss) for loss in history['val_loss']],
        'train_acc': [float(acc) for acc in history['train_acc']],
        'val_acc': [float(acc) for acc in history['val_acc']],
        'learning_rate': [float(lr) for lr in history['learning_rate']]
    },
    'training_config': {
        'epochs': config.EPOCHS,
        'batch_size': config.BATCH_SIZE,
        'learning_rate': config.LEARNING_RATE,
        'hidden_size': config.HIDDEN_SIZE,
        'dropout_rate': config.DROPOUT_RATE
    }
}

with open(metrics_json_path, 'w', encoding='utf-8') as f:
    json.dump(metrics_data, f, indent=2, ensure_ascii=False)
print(f"✅ Metrics JSON disimpan: {metrics_json_path}")

# ============================================================================
# 📋 FINAL SUMMARY
# ============================================================================
print("\n" + "="*80)
print("TRAINING COMPLETE - ALL FILES SAVED")
print("="*80)

print(f"\n✅ MODEL SAVED AS 'rca.pt'")
print(f"📍 Location: {model_path}")

print(f"\n📁 PREPROCESSING FILES:")
print(f"   1. Scaler:          {scaler_path}")
print(f"   2. Label Encoder:   {encoder_path}")

print(f"\n📊 REPORTS & VISUALIZATIONS:")
print(f"   1. Training Plot:   {plot_path}")
print(f"   2. Detailed Report: {report_path}")
print(f"   3. Metrics JSON:    {metrics_json_path}")

print(f"\n📈 FINAL PERFORMANCE:")
print(f"   Test Accuracy: {test_metrics['accuracy']*100:.2f}%")
print(f"   Test F1-Score: {test_metrics['f1']*100:.2f}%")
print(f"   Training Time: {datetime.now().strftime('%H:%M:%S')}")

# Check if model is production ready
if test_metrics['accuracy'] >= 0.98:
    status = "PRODUCTION READY ✅"
elif test_metrics['accuracy'] >= 0.95:
    status = "NEEDS MONITORING ⚠️"
else:
    status = "NEEDS IMPROVEMENT ❌"

print(f"\n🎯 STATUS: {status}")

print("\n" + "="*80)
print("RCA MODEL TRAINING COMPLETE")
print("="*80)

# Clean up temporary checkpoint file
if os.path.exists('checkpoint_best.pth'):
    os.remove('checkpoint_best.pth')
    print("🧹 Temporary checkpoint file cleaned up")

print(f"\n📂 File structure created:")
print(f"   {model_dir}/")
print(f"     └── rca.pt")
print(f"   {preprocess_dir}/")
print(f"     └── rca_scaler.pkl")
print(f"     └── rca_label_encoder.pkl")
print(f"   {reports_dir}/")
print(f"     └── rca_training_plot.png")
print(f"     └── rca_training_report.txt")
print(f"     └── rca_metrics.json")