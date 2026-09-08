# File: D:\semester 7\skripsi\code\OpenXAI-main\OpenXAI-main\openxai 2\model.py
# REVISI: MENYESUAIKAN DENGAN 7 FITUR ASLI TANPA FEATURE ENGINEERING

import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
import os
import pickle
import pandas as pd
import warnings

# --- MODEL KUSTOM ---
class RobustCropANN(nn.Module):
    # HANYA 7 FITUR ASLI - SESUAI DENGAN TRAINING
    ORIGINAL_FEATURES = ['N', 'P', 'K', 'Temperature', 'Humidity', 'ph', 'Rainfall']

    def __init__(self, input_dim, num_classes):
        super(RobustCropANN, self).__init__()
        self.name = 'RobustCropANN'
        self.abbrv = 'rca' 
        
        # Atribut yang akan dimuat oleh LoadModel
        self.scaler = None
        self.label_encoder = None
        self.feature_names = None  # Hanya 7 fitur asli
        
        # Arsitektur model - disesuaikan dengan input_dim = 7
        self.model = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.4),
            
            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.5),
            
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.4),
            
            nn.Linear(128, num_classes)  # Layer terakhir menghasilkan logits
        )
        
    def forward(self, x):
        """Forward pass mengembalikan logits (sebelum softmax) untuk training"""
        return self.model(x)
    
    # --- HELPER PREPROCESSING YANG DISESUAIKAN ---
    def _preprocess_input(self, x):
        """Preprocessing input - HANYA SCALING tanpa feature engineering"""
        
        # 1. Konversi input ke numpy
        if torch.is_tensor(x):
            x = x.detach().cpu().numpy()
        elif isinstance(x, (list, pd.DataFrame)):
            x = np.array(x)
        elif isinstance(x, pd.Series):
            x = np.array(x).reshape(1, -1)
        
        # 2. Pastikan 2D
        if x.ndim == 1:
            x = x.reshape(1, -1)
        
        # 3. Validasi dimensi input
        expected_features = len(self.ORIGINAL_FEATURES)
        if x.shape[1] != expected_features:
            # Jika input sudah diskalakan (misalnya dari dataloader training)
            if x.shape[1] == expected_features:
                # Sudah sesuai, langsung konversi ke tensor
                return torch.FloatTensor(x)
            else:
                raise ValueError(
                    f"Input memiliki {x.shape[1]} fitur, "
                    f"tapi diharapkan {expected_features} fitur. "
                    f"Pastikan input hanya mengandung: {self.ORIGINAL_FEATURES}"
                )
        
        # 4. Cek apakah scaler sudah dimuat
        if self.scaler is None:
            warnings.warn(
                "Scaler tidak ditemukan. Mengasumsikan input sudah diskalakan.", 
                UserWarning
            )
            return torch.FloatTensor(x)
        
        # 5. Lakukan scaling (TANPA FEATURE ENGINEERING)
        x_scaled = self.scaler.transform(x)
        
        return torch.FloatTensor(x_scaled)

    def predict_proba(self, x):
        """Method untuk LIME/SHAP compatibility - mengembalikan probabilitas"""
        self.eval()
        
        # Preprocessing input
        x_tensor = self._preprocess_input(x)
        
        # Prediksi dengan softmax
        with torch.no_grad():
            logits = self.model(x_tensor)  # Dapatkan logits
            probabilities = F.softmax(logits, dim=-1)  # Konversi ke probabilitas
            return probabilities.detach().cpu().numpy()

    def predict(self, x, argmax=False):
        """Method predict untuk konsistensi dengan scikit-learn"""
        self.eval()
        
        # Preprocessing input
        x_tensor = self._preprocess_input(x)
        
        # Prediksi
        with torch.no_grad():
            logits = self.model(x_tensor)
            
            if argmax:
                # Return class indices
                _, predicted = torch.max(logits, 1)
                return predicted.detach().cpu().numpy()
            else:
                # Return probabilities
                probabilities = F.softmax(logits, dim=-1)
                return probabilities.detach().cpu().numpy()

    # --- METHOD UNTUK STABILITY METRICS ---
    def predict_with_logits(self, x):
        """Diperlukan untuk ROS (Relative Output Stability)"""
        self.eval()
        x_tensor = self._preprocess_input(x)
        
        with torch.no_grad():
            # Mengembalikan logits (sebelum softmax)
            return self.model(x_tensor)

    def predict_layer(self, x, hidden_layer_idx=0, post_act=True):
        """Diperlukan untuk RRS (Relative Rank Stability)"""
        self.eval()
        
        if hidden_layer_idx < 0 or hidden_layer_idx > 2:
            raise NotImplementedError(
                f"Hidden layer index {hidden_layer_idx} tidak tersedia. "
                f"Gunakan 0, 1, atau 2."
            )
        
        x_tensor = self._preprocess_input(x)
        
        # Layer indices:
        # 0: Linear1 + BatchNorm1 + ReLU1 (0-2)
        # 1: Linear2 + BatchNorm2 + ReLU2 (3-5)
        # 2: Linear3 + BatchNorm3 + ReLU3 (6-8)
        
        layer_mappings = {
            0: slice(0, 3),    # Layer 1
            1: slice(3, 6),    # Layer 2  
            2: slice(6, 9),    # Layer 3
        }
        
        with torch.no_grad():
            layer_output = self.model[layer_mappings[hidden_layer_idx]](x_tensor)
            return layer_output

    # --- METHOD BANTU TAMBAHAN ---
    def get_feature_names(self):
        """Mengembalikan nama fitur"""
        return self.feature_names if self.feature_names else self.ORIGINAL_FEATURES
    
    def get_classes(self):
        """Mengembalikan nama kelas"""
        if self.label_encoder:
            return list(self.label_encoder.classes_)
        return []


# --- KONFIGURASI PATH ---
CUSTOM_MODEL_PATH = r"D:\semester 7\skripsi\code\OpenXAI-main\OpenXAI-main\openxai_2\models\pretrained"
CUSTOM_PREPROCESS_DIR = r"D:\semester 7\skripsi\code\OpenXAI-main\OpenXAI-main\openxai_2\data\crop_recommendation"
CUSTOM_MODEL_FILENAME = "ann_crop_recommendation.pt"
CUSTOM_DATA_NAME = "crop_recommendation"
CUSTOM_MODEL_ABBRV = "rca"


def LoadModel(data_name: str, ml_model, pretrained: bool = True):
    """
    Load model untuk OpenXAI.
    """
    if data_name == CUSTOM_DATA_NAME and ml_model == CUSTOM_MODEL_ABBRV:
        print(f"📂 Loading model untuk dataset: {data_name}")
        
        # Load preprocessing objects
        try:
            scaler_path = os.path.join(CUSTOM_PREPROCESS_DIR, 'scaler.pkl')
            encoder_path = os.path.join(CUSTOM_PREPROCESS_DIR, 'label_encoder.pkl')
            features_path = os.path.join(CUSTOM_PREPROCESS_DIR, 'feature_names.pkl')
            info_path = os.path.join(CUSTOM_PREPROCESS_DIR, 'model_info.pkl')
            
            with open(scaler_path, 'rb') as f:
                scaler = pickle.load(f)
            
            with open(encoder_path, 'rb') as f:
                label_encoder = pickle.load(f)
            
            with open(features_path, 'rb') as f:
                feature_names = pickle.load(f)
            
            # Load additional info (optional)
            if os.path.exists(info_path):
                with open(info_path, 'rb') as f:
                    model_info = pickle.load(f)
                    print(f"   Model info: {model_info.get('test_accuracy', 'N/A')*100:.2f}% accuracy")
            
        except FileNotFoundError as e:
            raise FileNotFoundError(f"File preprocessing tidak ditemukan: {e}")
        
        # Validasi jumlah fitur
        if len(feature_names) != 7:
            print(f"⚠️ Warning: Model mengharapkan 7 fitur, tetapi ditemukan {len(feature_names)}")
            print(f"   Fitur: {feature_names}")
        
        input_dim = len(feature_names)
        num_classes = len(label_encoder.classes_)
        
        # Create model instance
        model = RobustCropANN(input_dim, num_classes)
        full_path = os.path.join(CUSTOM_MODEL_PATH, CUSTOM_MODEL_FILENAME)
        
        try:
            # Load model weights
            if torch.cuda.is_available():
                state_dict = torch.load(full_path)
            else:
                state_dict = torch.load(full_path, map_location=torch.device('cpu'))
            
            model.load_state_dict(state_dict)
            model.eval()
            
            # Attach preprocessing metadata
            model.scaler = scaler
            model.label_encoder = label_encoder
            model.feature_names = feature_names
            
            print(f"✅ Model '{model.name}' berhasil diload")
            print(f"   - Input dimension: {input_dim}")
            print(f"   - Number of classes: {num_classes}")
            print(f"   - Features: {', '.join(feature_names)}")
            print(f"   - Classes: {', '.join(label_encoder.classes_[:5])}...")
            
            return model
            
        except Exception as e:
            raise RuntimeError(f"Error loading model dari {full_path}: {str(e)}")
    
    else:
        raise NotImplementedError(
            f"Model {ml_model} untuk dataset {data_name} tidak didukung. "
            f"Hanya {CUSTOM_MODEL_ABBRV} untuk {CUSTOM_DATA_NAME} yang tersedia."
        )


# --- FUNGSI BANTU UNTUK PREDIKSI LANGSUNG ---
def predict_crop(model, input_data, return_label=True, raw_input=True):
    """
    Simple prediction function.
    
    Args:
        model: Model yang sudah diload
        input_data: Input data (list, numpy array, atau tensor)
        return_label: Jika True, kembalikan nama kelas
        raw_input: Jika True, input diasumsikan data mentah (akan diskalakan)
    
    Returns:
        Prediksi (nama kelas atau indices)
    """
    # Konversi input
    if isinstance(input_data, list):
        input_array = np.array(input_data, dtype=np.float32)
    elif isinstance(input_data, np.ndarray):
        input_array = input_data.astype(np.float32)
    elif isinstance(input_data, torch.Tensor):
        input_array = input_data.detach().cpu().numpy().astype(np.float32)
    else:
        raise TypeError("Input harus list, numpy array, atau torch tensor")
    
    # Validasi dimensi
    if input_array.ndim == 1:
        input_array = input_array.reshape(1, -1)
    
    expected_features = len(model.get_feature_names())
    if input_array.shape[1] != expected_features:
        raise ValueError(
            f"Input memiliki {input_array.shape[1]} fitur, "
            f"tapi model mengharapkan {expected_features} fitur: {model.get_feature_names()}"
        )
    
    # Prediksi
    if raw_input:
        # Gunakan method predict bawaan model (akan melakukan scaling)
        predictions = model.predict(input_array, argmax=True)
    else:
        # Input sudah diskalakan, langsung forward pass
        with torch.no_grad():
            input_tensor = torch.FloatTensor(input_array)
            logits = model(input_tensor)
            predictions = torch.argmax(logits, dim=1).cpu().numpy()
    
    # Konversi ke label jika diminta
    if return_label and hasattr(model, 'label_encoder'):
        return model.label_encoder.inverse_transform(predictions)
    else:
        return predictions


# --- FUNGSI UTAMA UNTUK TESTING ---
if __name__ == "__main__":
    # Test loading model
    try:
        model = LoadModel("crop_recommendation", "rca")
        
        # Test prediction dengan contoh data
        sample_data = [80, 50, 40, 25.0, 80.0, 6.5, 200.0]  # 7 fitur asli
        
        print("\n🧪 Testing prediction:")
        print(f"   Input: {sample_data}")
        
        # Prediksi
        prediction = predict_crop(model, sample_data, return_label=True)
        probabilities = model.predict_proba(sample_data)
        
        print(f"   Predicted crop: {prediction[0]}")
        print(f"   Probabilities shape: {probabilities.shape}")
        print(f"   Max probability: {probabilities.max():.4f}")
        
        # Test stability metrics
        print("\n🧪 Testing stability metrics methods:")
        logits = model.predict_with_logits(sample_data)
        print(f"   Logits shape: {logits.shape}")
        
        layer_output = model.predict_layer(sample_data, hidden_layer_idx=0)
        print(f"   Layer 0 output shape: {layer_output.shape}")
        
        print("\n✅ All tests passed!")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()