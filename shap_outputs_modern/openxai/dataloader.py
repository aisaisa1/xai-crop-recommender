# openxai/dataloader.py - VERSI KUSTOM LENGKAP
import os
import torch
import pandas as pd
import numpy as np
import pickle
import torch.utils.data as data
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedShuffleSplit
from openxai.model import LoadModel as LoadModelOriginal
# =============================================
# KONFIGURASI KUSTOM
# =============================================
CUSTOM_DATA_NAME = 'crop_recommendation'
CUSTOM_LABEL = 'label'
CUSTOM_DATA_PATH = r'D:\semester 7\skripsi\code\xai new\data\crop_recommendation\BackupCrop_Recommendation.csv'
CUSTOM_PREPROCESS_DIR = r"D:\semester 7\skripsi\code\xai new\\data\crop_recommendation"

# =============================================
# DICTIONARY LABELS - WAJIB ADA
# =============================================
labels = {
    'crop_recommendation': 'label',
    'adult': 'income', 
    'compas': 'risk', 
    'gaussian': 'target', 
    'german': 'credit-risk',
    'gmsc': 'SeriousDlqin2yrs', 
    'heart': 'TenYearCHD', 
    'heloc': 'RiskPerformance', 
    'pima': 'Outcome'
}

# =============================================
# CLASS TabularDataLoader
# =============================================
class TabularDataLoader(data.Dataset):
    def __init__(self, path, filename, label, download=False, scale='minmax'):
        
        self.data_name = filename.split('.')[0].split('-')[0]
        self.target = label
        
        print(f"DEBUG: Creating TabularDataLoader for {self.data_name}")
        
        if self.data_name == CUSTOM_DATA_NAME:
            print(f"DEBUG: Processing custom dataset {CUSTOM_DATA_NAME}")
            
            # 1. Load CSV
            if not os.path.isfile(CUSTOM_DATA_PATH):
                raise FileNotFoundError(f"File not found: {CUSTOM_DATA_PATH}")
            
            self.dataset = pd.read_csv(CUSTOM_DATA_PATH)
            print(f"DEBUG: Loaded dataset with shape: {self.dataset.shape}")
            
            # 2. Load preprocessing files
            scaler_path = os.path.join(CUSTOM_PREPROCESS_DIR, 'scaler.pkl')
            label_encoder_path = os.path.join(CUSTOM_PREPROCESS_DIR, 'label_encoder.pkl')
            feature_names_path = os.path.join(CUSTOM_PREPROCESS_DIR, 'feature_names.pkl')
            
            print(f"DEBUG: Looking for preprocessing files...")
            print(f"  - scaler.pkl: {os.path.exists(scaler_path)}")
            print(f"  - label_encoder.pkl: {os.path.exists(label_encoder_path)}")
            print(f"  - feature_names.pkl: {os.path.exists(feature_names_path)}")
            
            if not os.path.exists(scaler_path):
                raise FileNotFoundError(f"scaler.pkl not found at {scaler_path}")
            if not os.path.exists(label_encoder_path):
                raise FileNotFoundError(f"label_encoder.pkl not found at {label_encoder_path}")
            if not os.path.exists(feature_names_path):
                raise FileNotFoundError(f"feature_names.pkl not found at {feature_names_path}")
            
            with open(scaler_path, 'rb') as f:
                self.scaler = pickle.load(f)
            with open(label_encoder_path, 'rb') as f:
                self.label_encoder = pickle.load(f)
            with open(feature_names_path, 'rb') as f:
                self.feature_names_pkl = pickle.load(f)
            
            print(f"DEBUG: Loaded {len(self.feature_names_pkl)} features")
            
            # 3. Prepare features
            if self.target not in self.dataset.columns:
                raise ValueError(f"Target column '{self.target}' not in dataset")
            
            X_raw = self.dataset.drop(self.target, axis=1)
            
            # Check if all features exist
            missing = [f for f in self.feature_names_pkl if f not in X_raw.columns]
            if missing:
                print(f"WARNING: Missing features: {missing}")
                print(f"Available columns: {list(X_raw.columns)}")
                # Keep only available features
                available_features = [f for f in self.feature_names_pkl if f in X_raw.columns]
                self.feature_names_pkl = available_features
            
            X_scaled = X_raw[self.feature_names_pkl].copy()
            self.data = self.scaler.transform(X_scaled)
            
            # 4. Prepare targets
            self.targets = self.label_encoder.transform(self.dataset[self.target])
            
            # 5. Metadata
            self.feature_names = self.feature_names_pkl
            self.feature_types = ['c'] * len(self.feature_names)
            self.feature_metadata = {'feature_types': self.feature_types}
            
            # 6. Convert to tensors
            self.data = torch.FloatTensor(self.data)
            self.targets = torch.LongTensor(self.targets)
            
            print(f"DEBUG: Final dataset - data: {self.data.shape}, targets: {self.targets.shape}")
            
        else:
            raise ValueError(f"Only '{CUSTOM_DATA_NAME}' is supported. Got: {self.data_name}")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return (self.data[idx], self.targets[idx])
    
    def get_number_of_features(self):
        return self.data.shape[1]

# =============================================
# FUNGSI ReturnLoaders - VERSI SEDERHANA
# =============================================
def ReturnLoaders(data_name, download=False, batch_size=32, scaler='minmax'):
    print(f"\nDEBUG: ReturnLoaders called with: {data_name}")
    
    if data_name not in labels:
        raise KeyError(f"Data name '{data_name}' not in labels dictionary")
    
    if data_name != CUSTOM_DATA_NAME:
        raise ValueError(f"Only '{CUSTOM_DATA_NAME}' is supported")
    
    # Create full dataset
    full_dataset = TabularDataLoader(
        path='', 
        filename=f'{data_name}-train.csv',  # Changed from -full.csv
        label=labels[data_name],
        scale=scaler,
        download=download
    )
    
    print(f"DEBUG: Full dataset created with {len(full_dataset)} samples")
    
    # Convert to numpy for splitting
    full_data = full_dataset.data.numpy()
    full_targets = full_dataset.targets.numpy()
    
    # Split 80/20
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    
    for train_idx, test_idx in sss.split(full_data, full_targets):
        X_train = full_data[train_idx]
        y_train = full_targets[train_idx]
        X_test = full_data[test_idx]
        y_test = full_targets[test_idx]
    
    print(f"DEBUG: Split completed - Train: {X_train.shape}, Test: {X_test.shape}")
    
    # Create TensorDatasets
    train_dataset = data.TensorDataset(
        torch.FloatTensor(X_train),
        torch.LongTensor(y_train)
    )
    test_dataset = data.TensorDataset(
        torch.FloatTensor(X_test),
        torch.LongTensor(y_test)
    )
    
    # Add metadata
    train_dataset.feature_metadata = full_dataset.feature_metadata
    test_dataset.feature_metadata = full_dataset.feature_metadata
    
    # Create DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader

# =============================================
# FUNGSI ReturnTrainTestX
# =============================================
def ReturnTrainTestX(data_name, n_test=None, n_train=None, download=False,
                     float_tensor=False, return_feature_metadata=False):
    print(f"\nDEBUG: ReturnTrainTestX called with: {data_name}")
    
    trainloader, testloader = ReturnLoaders(data_name, download=download)
    
    # Get data from test set
    X_test_full = testloader.dataset.tensors[0]
    X_train_full = trainloader.dataset.tensors[0]
    
    # Apply limits
    if n_test is not None and n_test < len(X_test_full):
        X_test = X_test_full[:n_test]
    else:
        X_test = X_test_full
    
    if n_train is not None and n_train < len(X_train_full):
        X_train = X_train_full[:n_train]
    else:
        X_train = X_train_full
    
    print(f"DEBUG: Returning - X_train: {X_train.shape}, X_test: {X_test.shape}")
    
    if not float_tensor:
        X_train = X_train.numpy()
        X_test = X_test.numpy()
    
    if return_feature_metadata:
        return X_train, X_test, trainloader.dataset.feature_metadata
    
    return X_train, X_test