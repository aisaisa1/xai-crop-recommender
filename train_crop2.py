# train_crop_model.py - REVISI
# Script Kustom untuk Melatih Model Crop Recommendation TANPA FEATURE ENGINEERING

import os
import numpy as np
import pandas as pd
import pickle
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import StratifiedShuffleSplit, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

import torch
import torch.nn as nn
import torch.nn.functional as F 
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import ReduceLROnPlateau

# Set random seeds
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# ============================================================================
# 🎯 KONFIGURASI PATH DAN OUTPUT
# ============================================================================
DATASET_PATH = 'D:/semester 7/skripsi/code/xai new/data/crop_recommendation/BackupCrop_Recommendation.csv'

# DIREKTORI MODEL
TARGET_BASE_DIR = r"D:\semester 7\skripsi\code\xai new\openxai\models\pretrained"
MODEL_NAME_FILE = "ann_crop_recommendation.pt"
 
# DIREKTORI PREPROCESSING
PREPROCESS_NAME = "crop_recommendation"
OUTPUT_PREPROCESS_DIR = r"D:\semester 7\skripsi\code\xai new\data\crop_recommendation"

print("="*80)
print("FINAL CROP RECOMMENDATION MODEL TRAINING START")
print("="*80)

# ============================================================================
# LOAD DATASET & HANYA 7 FITUR ASLI
# ============================================================================
print(f"\n📂 Loading dataset from: {DATASET_PATH}")
crop_data = pd.read_csv(DATASET_PATH)

# HANYA 7 FITUR ASLI - TANPA FEATURE ENGINEERING
original_features = ['N', 'P', 'K', 'Temperature', 'Humidity', 'ph', 'Rainfall']
X = crop_data[original_features].copy()

# TIDAK ADA FEATURE ENGINEERING LAGI!
# X['nutrient_balance'] = X['N'] / (X['P'] + X['K'] + 1e-5)  # HAPUS
# X['temp_humidity_idx'] = (X['Temperature'] * X['Humidity']) / 100  # HAPUS  
# X['rain_requirement'] = X['Rainfall'] / (X['Temperature'] + 1e-5)  # HAPUS

feature_names = list(X.columns)
print(f"✅ Menggunakan {len(feature_names)} fitur asli: {feature_names}")


# ============================================================================
# PREPROCESSING & SPLIT DATA
# ============================================================================
print("\n" + "="*80)
print("PREPROCESSING & SPLIT DATA")
print("="*80)

# Encode labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(crop_data['label'])

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Stratified Split
sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)

for train_idx, test_idx in sss.split(X_scaled, y_encoded):
    X_train = X_scaled[train_idx]
    y_train = y_encoded[train_idx]
    X_test = X_scaled[test_idx]  # Simpan untuk testing nanti
    y_test = y_encoded[test_idx]

# Validation split
X_train_sub, X_val, y_train_sub, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=SEED, stratify=y_train
)

# Class weights
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train_sub),
    y=y_train_sub
)
class_weights_tensor = torch.FloatTensor(class_weights)

print(f"  Training (Sub):  {X_train_sub.shape[0]} samples")
print(f"  Validation:      {X_val.shape[0]} samples")
print(f"  Test (holdout):  {X_test.shape[0]} samples")


# ============================================================================
# DEFINE MODEL ARCHITECTURE
# ============================================================================
class RobustCropANN(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(RobustCropANN, self).__init__()
        self.name = 'RobustCropANN'
        self.abbrv = 'rca' 
        self.model = nn.Sequential(
            nn.Linear(input_dim, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(128, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(128, num_classes)
        )
    def forward(self, x):
        return self.model(x) # return logits untuk training
    
    def predict(self, x):
        return F.softmax(self.forward(x), dim=-1)

# Initialize model
input_dim = X_train_sub.shape[1]  # Sekarang akan 7, bukan 10
num_classes = len(label_encoder.classes_)
model = RobustCropANN(input_dim, num_classes)

print(f"\n📊 Model Architecture:")
print(f"  - Input dimension: {input_dim}")
print(f"  - Number of classes: {num_classes}")
print(f"  - Classes: {list(label_encoder.classes_)}")


# ============================================================================
# TRAIN MODEL FUNCTION
# ============================================================================
def train_model_simple(model, X_train, y_train, X_val, y_val, class_weights, epochs=80, lr=0.001):
    # Convert to tensors
    X_train_tensor = torch.FloatTensor(X_train)
    X_val_tensor = torch.FloatTensor(X_val)
    y_train_tensor = torch.LongTensor(y_train)
    y_val_tensor = torch.LongTensor(y_val)
    
    # Data loaders
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=8)
    
    best_val_acc = 0.0
    best_epoch = 0
    best_model_state = None
    
    print(f"\nTraining for {epochs} epochs (LR={lr})...")
    
    for epoch in range(epochs):
        model.train()
        # Training
        train_loss, train_correct, train_total = 0.0, 0, 0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += batch_y.size(0)
            train_correct += (predicted == batch_y).sum().item()
        
        # Validation
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += batch_y.size(0)
                val_correct += (predicted == batch_y).sum().item()
        
        val_acc = val_correct / val_total
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()
            best_epoch = epoch
        
        scheduler.step(val_loss / len(val_loader))
        
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f'Epoch {epoch+1:3d}/{epochs}: Val Acc: {val_acc*100:.2f}%')
    
    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(f"\n✅ Best model loaded from epoch {best_epoch+1} with val accuracy: {best_val_acc*100:.2f}%")
        
    return model, best_val_acc, best_epoch

# ============================================================================
# EXECUTE TRAINING
# ============================================================================
print("\n" + "="*80)
print("TRAINING MODEL EXECUTION")
print("="*80)

model, best_val_acc, best_epoch = train_model_simple(
    model, X_train_sub, y_train_sub, X_val, y_val, class_weights_tensor, epochs=80, lr=0.001
)

# Test evaluation
model.eval()
with torch.no_grad():
    X_test_tensor = torch.FloatTensor(X_test)
    outputs = model(X_test_tensor)
    _, predicted = torch.max(outputs.data, 1)
    test_acc = (predicted == torch.LongTensor(y_test)).float().mean().item()

print(f"\n📈 Test Accuracy: {test_acc*100:.2f}%")

# ============================================================================
# 💾 SIMPAN MODEL DAN PREPROCESSING UNTUK OPENXAI
# ============================================================================
print("\n" + "="*80)
print("SAVING MODEL AND PREPROCESSING OBJECTS FOR OPENXAI")
print("="*80)

# 1. Pastikan direktori ada
os.makedirs(TARGET_BASE_DIR, exist_ok=True)
os.makedirs(OUTPUT_PREPROCESS_DIR, exist_ok=True)

# 2. Menyimpan Model (.pt)
model_save_path_pt = os.path.join(TARGET_BASE_DIR, MODEL_NAME_FILE)
torch.save(model.state_dict(), model_save_path_pt)
print(f"\n💾 Model PyTorch (.pt) saved to: {model_save_path_pt}")

# 3. Menyimpan Preprocessing Objects (.pkl)
with open(os.path.join(OUTPUT_PREPROCESS_DIR, 'scaler.pkl'), 'wb') as f:
    pickle.dump(scaler, f)

with open(os.path.join(OUTPUT_PREPROCESS_DIR, 'label_encoder.pkl'), 'wb') as f:
    pickle.dump(label_encoder, f)

with open(os.path.join(OUTPUT_PREPROCESS_DIR, 'feature_names.pkl'), 'wb') as f:
    pickle.dump(feature_names, f)

# 4. Simpan juga info tambahan
additional_info = {
    'input_dim': input_dim,
    'num_classes': num_classes,
    'classes': list(label_encoder.classes_),
    'val_accuracy': best_val_acc,
    'test_accuracy': test_acc,
    'best_epoch': best_epoch
}

with open(os.path.join(OUTPUT_PREPROCESS_DIR, 'model_info.pkl'), 'wb') as f:
    pickle.dump(additional_info, f)

print(f"📁 Preprocessing objects (.pkl) saved to: {OUTPUT_PREPROCESS_DIR}/")
print(f"📊 Model info: {input_dim} features, {num_classes} classes")
print(f"🎯 Validation Accuracy: {best_val_acc*100:.2f}%, Test Accuracy: {test_acc*100:.2f}%")

print("\n" + "="*80)
print("TRAINING AND SAVING COMPLETE! READY FOR OpenXAI GENERATION.")
print("="*80)