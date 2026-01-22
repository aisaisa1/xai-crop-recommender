# File: crop1_generate.py (FULL SCRIPT GENERATE EXPLANATIONS FOR RCA)

import os
import sys
import time
import numpy as np
import warnings
import torch
import pickle
import json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore")

# PENTING: Sesuaikan path ini jika Anda memindahkan skrip
# sys.path.append(r"D:\semester 7\skripsi\code\xai new\openxai_2")

# ============================================================================
# KONFIGURASI PATH DAN ABSTRAKSI (DISESUAIKAN DENGAN STRUKTUR ANDA)
# ============================================================================
CUSTOM_DATA_NAME = "crop_recommendation"
CUSTOM_MODEL_ABBRV = "rca"

# Path model RCA (sesuai yang Anda berikan)
RCA_ROOT = r"D:\semester 7\skripsi\code\xai new"
RCA_MODEL_PATH = os.path.join(RCA_ROOT, r"models\pretrained\rca.pt")
RCA_SCALER_PATH = os.path.join(RCA_ROOT, r"data\crop_recommendation\rca_scaler.pkl")
RCA_RAW_DATA_PATH = os.path.join(RCA_ROOT, r"data\crop_recommendation\BackupCrop_Recommendation.csv")


# ============================================================================
# IMPORT MODUL OPENXAI
# ============================================================================
try:
    import openxai.experiment_utils as utils
    from openxai.explainer import Explainer # Ini akan mengimpor explainer.py yang diperbarui
    print("✅ OpenXAI core modules imported successfully")
except ImportError as e:
    print(f"❌ Error importing OpenXAI modules: {e}")
    sys.exit(1)


# ============================================================================
# 1. MODEL ARCHITECTURE (Diperlukan agar torch.load dapat memuat state_dict)
# ============================================================================

class HighAccuracyCropANN(torch.nn.Module):
    """Model RCA (Robust Crop Advisor)"""
    
    def __init__(self, input_dim, num_classes, hidden_size=256, dropout_rate=0.3):
        super(HighAccuracyCropANN, self).__init__()
        self.name = 'HighAccuracyCropANN'
        self.abbrv = 'rca'
        
        self.model = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden_size), torch.nn.BatchNorm1d(hidden_size), torch.nn.ReLU(), torch.nn.Dropout(dropout_rate),
            torch.nn.Linear(hidden_size, hidden_size * 2), torch.nn.BatchNorm1d(hidden_size * 2), torch.nn.ReLU(), torch.nn.Dropout(dropout_rate),
            torch.nn.Linear(hidden_size * 2, hidden_size), torch.nn.BatchNorm1d(hidden_size), torch.nn.ReLU(), torch.nn.Dropout(dropout_rate),
            torch.nn.Linear(hidden_size, hidden_size // 2), torch.nn.BatchNorm1d(hidden_size // 2), torch.nn.ReLU(), torch.nn.Dropout(dropout_rate),
            torch.nn.Linear(hidden_size // 2, num_classes)
        )
        
    def forward(self, x):
        return self.model(x)

    def predict_proba(self, x):
        self = self.eval()
        with torch.no_grad():
            outputs = self(x)
            return torch.softmax(outputs, dim=-1).cpu().numpy()


# ============================================================================
# 2. RCA MODEL LOADER (Memuat model dan preprocessing)
# ============================================================================

class RCAModelLoader:
    @staticmethod
    def load_rca_model():
        try:
            model_data = torch.load(RCA_MODEL_PATH, map_location='cpu')
            
            # Load scaler (diperlukan untuk data loader)
            with open(RCA_SCALER_PATH, 'rb') as f:
                scaler = pickle.load(f)['scaler']
            
            # Recreate model instance
            input_dim = model_data['input_dim']
            num_classes = model_data['num_classes']
            hidden_size = model_data['model_architecture']['hidden_size']
            dropout_rate = model_data['model_architecture']['dropout_rate']
            
            model = HighAccuracyCropANN(
                input_dim=input_dim, num_classes=num_classes, hidden_size=hidden_size, dropout_rate=dropout_rate
            )
            
            model.load_state_dict(model_data['model_state_dict'])
            model.eval()
            
            model.scaler = scaler
            model.feature_names = model_data['feature_names']
            
            return model
            
        except Exception as e:
            print(f"❌ Error loading RCA model: {e}")
            return None
    
    @staticmethod
    def load_rca_data(n_test_samples=100):
        try:
            df = pd.read_csv(RCA_RAW_DATA_PATH)
            
            model_data = torch.load(RCA_MODEL_PATH, map_location='cpu')
            feature_names = model_data['feature_names']
            
            X = df[feature_names].values
            y = df['label'].values 
            
            with open(RCA_SCALER_PATH, 'rb') as f:
                scaler = pickle.load(f)['scaler']
            
            with open(os.path.join(RCA_ROOT, r"data\crop_recommendation\rca_label_encoder.pkl"), 'rb') as f:
                le = pickle.load(f)['label_encoder']

            X_scaled = scaler.transform(X)
            y_encoded = le.transform(y)
            
            # Split data untuk Train (Background) dan Test
            X_train_full, X_test, y_train_full, y_test = train_test_split(
                X_scaled, y_encoded, test_size=min(n_test_samples/len(X_scaled), 0.2), 
                random_state=42, stratify=y_encoded
            )
            
            X_train_tensor = torch.FloatTensor(X_train_full)
            X_test_tensor = torch.FloatTensor(X_test)
            
            feature_metadata = {'feature_names': feature_names}
            
            print(f"✅ RCA Data split loaded. Train: {len(X_train_tensor)}, Test: {len(X_test_tensor)}")
            return X_train_tensor, X_test_tensor, feature_metadata
            
        except Exception as e:
            print(f"❌ Error loading RCA data: {e}")
            return None, None, None


# ============================================================================
# 3. PARAMETER SETUP (Menyalurkan X_train dan metadata)
# ============================================================================

def setup_method_params(method, config_params, X_train, feature_metadata):
    """Setup parameter dictionary yang diperlukan untuk setiap method."""
    
    param_dict = config_params.copy()
    param_dict['X_train'] = X_train
    param_dict['feature_names'] = feature_metadata.get('feature_names')
    
    # Penanganan data background untuk LIME/SHAP (diperlukan untuk explainer.py)
    if method in ['lime', 'shap']:
         if 'data' not in param_dict:
             param_dict['data'] = param_dict['X_train'] 
    
    return param_dict

# ============================================================================
# MAIN FUNCTION
# ============================================================================
if __name__ == '__main__':
    print("=" * 80)
    print("RCA CROP MODEL - GENERATING EXPLANATIONS")
    print("=" * 80)
    
    # Lokasi config OpenXAI
    config_path = os.path.join(RCA_ROOT, r"experiment_config.json")
    
    try:
        if not os.path.exists(config_path):
            print(f"❌ Config file not found: {config_path}")
            sys.exit(1)
            
        config = utils.load_config(config_path)
        
        methods = config['methods']
        n_test_samples = config['n_test_samples']
        OUTPUT_FOLDER = 'explanations_rca'
        
        start_time = time.time()
        
        # --- Eksekusi HANYA untuk Model RCA Anda ---
        data_name = CUSTOM_DATA_NAME
        model_name = CUSTOM_MODEL_ABBRV
        
        folder_name = f'{OUTPUT_FOLDER}/{model_name}_{data_name}'
        os.makedirs(folder_name, exist_ok=True)
        print(f"\nPROCESSING: Data={data_name}, Model={model_name}")
        
        # 1. Loading Data dan Model
        X_train, X_test, feature_metadata = RCAModelLoader.load_rca_data(n_test_samples=n_test_samples)
        model = RCAModelLoader.load_rca_model()
        
        if X_train is None or model is None:
            sys.exit(1)

        # 2. Prediksi
        with torch.no_grad():
            predictions = model(X_test)
            pred_classes = predictions.argmax(dim=-1)
            
        print(f"Start generating explanations on {len(X_test)} test samples...")
        
        # --- GENERATE EXPLANATIONS ---
        for method in methods:
            explainer = None 
            try:
                print(f"\n  Method: {method} (Elapsed: {time.time() - start_time:.2f}s)")
                
                method_params = config.get('explainers', {}).get(method, {})
                
                # Setup parameter dengan menyalurkan X_train
                param_dict = setup_method_params(
                    method, method_params, X_train, feature_metadata
                )
                
                # 1. Create explainer
                explainer = Explainer(method, model, param_dict) 
                
                # 2. Generate explanations
                if method in ['lime', 'shap']:
                    explanations = explainer.get_explanations(X_test, pred_classes)
                else:
                    explanations = explainer.get_explanations(X_test)
                    
                # 3. Save
                explanations_np = explanations.detach().cpu().numpy()
                filename = f'{folder_name}/{method}_explanations.npy'
                np.save(filename, explanations_np)
                print(f"    ✓ Saved explanation shape: {explanations_np.shape}")
                    
            except Exception as e:
                print(f"  ✗ ERROR processing {method}: {e}")
                continue
        
        total_time = time.time() - start_time
        print("\n" + "=" * 80)
        print(f"✅ EXPLANATIONS GENERATION COMPLETED!")
        print("=" * 80)
        
    except Exception as e:
        print(f"\n❌ CRITICAL ERROR: {e}")
        sys.exit(1)