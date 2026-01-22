# generate_explanations_rca_fixed.py
import os
import sys
import time
import numpy as np
import warnings
import torch
import pickle
import json
import pandas as pd
warnings.filterwarnings("ignore")

# Tambahkan path untuk import modul openxai_2
sys.path.append(r"D:\semester 7\skripsi\code\xai new\openxai")

try:
    import openxai.experiment_utils as utils
    from openxai.model import LoadModel as LoadModelOriginal
    from openxai.dataloader import ReturnTrainTestX
    from openxai.explainer import Explainer
    print("✅ OpenXAI modules imported successfully")
except ImportError as e:
    print(f"❌ Error importing OpenXAI modules: {e}")
    sys.exit(1)

# ============================================================================
# DEFINE HIGHACCURACYCROPANN CLASS
# ============================================================================
import torch.nn as nn

class HighAccuracyCropANN(nn.Module):
    """Larger model untuk high accuracy - SAME AS IN TRAINING SCRIPT"""
    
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

# ============================================================================
# RCA MODEL LOADER
# ============================================================================
class RCAModelLoader:
    """Loader untuk model RCA yang sudah Anda train"""
    
    @staticmethod
    def load_rca_model():
        """Load model RCA yang sudah disimpan"""
        try:
            # Path ke model dan preprocessing
            model_path = r"D:\semester 7\skripsi\code\xai new\models\pretrained\rca.pt"
            scaler_path = r"D:\semester 7\skripsi\code\xai new\data\crop_recommendation\rca_scaler.pkl"
            encoder_path = r"D:\semester 7\skripsi\code\xai new\data\crop_recommendation\rca_label_encoder.pkl"

            print(f"📂 Loading RCA model from: {model_path}")
            
            # 1. Load model data
            model_data = torch.load(model_path, map_location='cpu')
            
            # 2. Load scaler dan label encoder
            with open(scaler_path, 'rb') as f:
                scaler_data = pickle.load(f)
                scaler = scaler_data['scaler']
            
            with open(encoder_path, 'rb') as f:
                encoder_data = pickle.load(f)
                label_encoder = encoder_data['label_encoder']
            
            # 3. Recreate model architecture berdasarkan metadata
            input_dim = model_data['input_dim']
            num_classes = model_data['num_classes']
            
            # Cek apakah model menggunakan HighAccuracyCropANN
            model_class = model_data.get('model_class', 'HighAccuracyCropANN')
            
            if model_class == 'HighAccuracyCropANN':
                # Gunakan class yang sudah didefinisikan di atas
                hidden_size = model_data['model_architecture']['hidden_size']
                dropout_rate = model_data['model_architecture']['dropout_rate']
                
                model = HighAccuracyCropANN(
                    input_dim=input_dim,
                    num_classes=num_classes,
                    hidden_size=hidden_size,
                    dropout_rate=dropout_rate
                )
                print(f"   ✓ Using HighAccuracyCropANN architecture")
            else:
                # Fallback ke RobustCropANN
                from openxai.model import RobustCropANN
                model = RobustCropANN(
                    input_dim=input_dim,
                    num_classes=num_classes
                )
                print(f"   ✓ Using RobustCropANN architecture")
            
            # 4. Load model weights
            model.load_state_dict(model_data['model_state_dict'])
            model.eval()
            
            # 5. Attach preprocessing information
            model.scaler = scaler
            model.label_encoder = label_encoder
            model.feature_names = model_data['feature_names']
            model.classes = model_data['classes']
            model.model_name = "rca"
            
            # 6. Tambahkan atribut performance info
            if 'training_info' in model_data:
                model.test_accuracy = model_data['training_info']['test_accuracy']
            
            print(f"✅ RCA Model loaded successfully!")
            print(f"   - Model class: {model_class}")
            print(f"   - Input dim: {input_dim}")
            print(f"   - Num classes: {num_classes}")
            print(f"   - Features: {model_data['feature_names']}")
            if hasattr(model, 'test_accuracy'):
                print(f"   - Test accuracy: {model.test_accuracy:.4f}")
            
            return model
            
        except Exception as e:
            print(f"❌ Error loading RCA model: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    @staticmethod
    def load_rca_data(n_test_samples=100):
        """Load data untuk RCA model"""
        try:
            # Path dataset
            dataset_path = r"D:\semester 7\skripsi\code\xai new\data\crop_recommendation\BackupCrop_Recommendation.csv"
            
            print(f"📂 Loading RCA data from: {dataset_path}")
            
            df = pd.read_csv(dataset_path)
            
            # Load feature names dari model
            model_path = r"D:\semester 7\skripsi\code\xai new\models\pretrained\rca.pt"
            model_data = torch.load(model_path, map_location='cpu')
            feature_names = model_data['feature_names']
            
            # Pastikan semua feature ada
            available_features = [f for f in feature_names if f in df.columns]
            if len(available_features) != len(feature_names):
                print(f"⚠️ Warning: Some features missing. Available: {available_features}")
                feature_names = available_features
            
            # Ambil features
            X = df[feature_names].values
            
            # Ambil label untuk ground truth jika diperlukan
            y = df['label'].values if 'label' in df.columns else None
            
            # Normalize dengan scaler RCA
            scaler_path = r"D:\semester 7\skripsi\code\xai new\data\crop_recommendation\rca_scaler.pkl"
            
            with open(scaler_path, 'rb') as f:
                scaler_data = pickle.load(f)
                scaler = scaler_data['scaler']
            
            # Transform data
            X_scaled = scaler.transform(X)
            
            # Split data
            from sklearn.model_selection import train_test_split
            
            if y is not None:
                X_train, X_test, y_train, y_test = train_test_split(
                    X_scaled, y,
                    test_size=min(n_test_samples/len(X), 0.3),
                    random_state=42,
                    stratify=y
                )
            else:
                X_train, X_test = train_test_split(
                    X_scaled,
                    test_size=min(n_test_samples/len(X), 0.3),
                    random_state=42
                )
                y_train, y_test = None, None
            
            # Convert to torch tensors
            X_train_tensor = torch.FloatTensor(X_train)
            X_test_tensor = torch.FloatTensor(X_test)
            
            print(f"✅ RCA Data loaded successfully!")
            print(f"   - Total samples: {len(X)}")
            print(f"   - Train samples: {len(X_train)}")
            print(f"   - Test samples: {len(X_test)}")
            print(f"   - Features: {feature_names}")
            
            # Create feature metadata untuk LIME/SHAP
            feature_metadata = {
                'feature_names': feature_names,
                'categorical_features': [],  # Semua fitur numerik
                'feature_ranges': {
                    f'feature_{i}': (float(X_scaled[:, i].min()), float(X_scaled[:, i].max()))
                    for i in range(len(feature_names))
                }
            }
            
            return X_train_tensor, X_test_tensor, feature_metadata, y_test
            
        except Exception as e:
            print(f"❌ Error loading RCA data: {e}")
            import traceback
            traceback.print_exc()
            return None, None, None, None

# ============================================================================
# CHECK AVAILABLE METHODS IN EXPLAINER.PY
# ============================================================================
def get_available_methods():
    """Return semua methods yang tersedia di explainer.py"""
    try:
        # Cara 1: Langsung dari explainers_dict yang sudah didefinisikan
        try:
            from openxai.explainer import explainers_dict
        except ImportError:
            print("⚠️ Could not import explainers_dict from openxai.explainer")
            return ['shap', 'lime', 'control']  # Fallback
        
        available_methods = list(explainers_dict.keys())
        print(f"🔍 Available explanation methods: {available_methods}")
        
        return available_methods
        
    except Exception as e:
        print(f"⚠️ Error in get_available_methods: {e}")
        # Hardcoded fallback berdasarkan explainer.py yang ada
        return ['shap', 'lime', 'control']

# ============================================================================
# METHOD MAPPING UNTUK OPENXAI FRAMEWORK ANDA
# ============================================================================
def map_method_name(method):
    """Map method names dari config ke OpenXAI explainer names"""
    # Berdasarkan error, hanya 'shap' dan 'lime' yang tersedia
    # 'grad', 'ig', 'itg', 'sg' mungkin tidak diimplementasi
    
    # Cek dulu method yang tersedia
    available_methods = get_available_methods()
    
    method_mapping = {
        'control': 'control',
        'grad': 'grad',
        'ig': 'ig',
        'itg': 'itg',
        'sg': 'sg',
        'shap': 'shap',
        'lime': 'lime'
    }
    
    mapped_method = method_mapping.get(method, method)
    
    # Jika method tidak tersedia, return None
    if mapped_method not in available_methods and mapped_method != 'control':
        print(f"⚠️ Method '{method}' → '{mapped_method}' not available in explainer.py")
        return None
    
    return mapped_method

# ============================================================================
# FILTER CONFIG UNTUK RCA MODEL
# ============================================================================
def filter_config_for_rca(config):
    """Filter config untuk hanya mendukung crop_recommendation dan rca model"""
    print("🔧 Filtering config for RCA model only...")
    
    # Hanya support crop_recommendation
    original_data_names = config['data_names']
    allowed_data = []
    
    for d in original_data_names:
        if 'crop' in d.lower() or d == 'crop_recommendation':
            allowed_data.append('crop_recommendation')
        else:
            print(f"  ⚠️ Data '{d}' not supported. Only 'crop_recommendation' is supported.")
    
    # Jika tidak ada, tambahkan secara manual
    if not allowed_data:
        allowed_data = ['crop_recommendation']
        print(f"  ℹ️ No crop data found in config, adding 'crop_recommendation'")
    
    config['data_names'] = list(set(allowed_data))  # Remove duplicates
    
    # Hanya support rca model
    original_model_names = config['model_names']
    allowed_models = []
    
    for m in original_model_names:
        if m.lower() == 'rca' or 'crop' in m.lower() or 'ann' in m.lower():
            allowed_models.append('rca')
        else:
            print(f"  ⚠️ Model '{m}' not supported. Only 'rca' model is supported.")
    
    # Jika tidak ada, tambahkan secara manual
    if not allowed_models:
        allowed_models = ['rca']
        print(f"  ℹ️ No rca model found in config, adding 'rca'")
    
    config['model_names'] = list(set(allowed_models))  # Remove duplicates
    
    print(f"  Original data names: {original_data_names} → {config['data_names']}")
    print(f"  Original model names: {original_model_names} → {config['model_names']}")
    
    return config

# ============================================================================
# MAIN FUNCTION - MODIFIED FROM YOUR ORIGINAL SCRIPT
# ============================================================================
if __name__ == '__main__':
    print("=" * 80)
    print("RCA CROP MODEL EXPLANATION GENERATION - FIXED VERSION")
    print("=" * 80)
    
    try:
        # Load config
        config_path = r"D:\semester 7\skripsi\code\xai new\experiment_config.json"
        print(f"📋 Loading config from: {config_path}")
        
        if not os.path.exists(config_path):
            print(f"❌ Config file not found: {config_path}")
            sys.exit(1)
        
        config = utils.load_config(config_path)
        
        # FILTER CONFIG UNTUK RCA MODEL SAJA
        config = filter_config_for_rca(config)
        
        # Map method names dan filter yang tidak tersedia
        original_methods = config['methods']
        mapped_methods = []
        available_methods = []
        
        for method in original_methods:
            mapped = map_method_name(method)
            if mapped is not None:
                mapped_methods.append(mapped)
                available_methods.append(method)
            elif method == 'control':
                # Control method selalu bisa dijalankan
                mapped_methods.append('control')
                available_methods.append(method)
        
        n_test_samples = config['n_test_samples']
        
        print(f"\n📊 Configuration:")
        print(f"  Original methods: {original_methods}")
        print(f"  Available methods: {available_methods}")
        print(f"  Mapped methods: {mapped_methods}")
        print(f"  Test samples: {n_test_samples}")
        print(f"  Data names: {config['data_names']}")
        print(f"  Model names: {config['model_names']}")
        
        # Jika tidak ada data/model yang valid, exit
        if not config['data_names'] or not config['model_names']:
            print("\n❌ No valid data or model to process!")
            sys.exit(1)
        
        # Generate explanations
        start_time = time.time()
        
        # Loop through data and models
        for data_name in config['data_names']:
            for model_name in config['model_names']:
                
                # Make directory for explanations
                folder_name = f'explanations/{model_name}_{data_name}'
                os.makedirs(folder_name, exist_ok=True)
                
                print(f"\n{'='*60}")
                print(f"PROCESSING: Data={data_name}, Model={model_name}")
                print(f"{'='*60}")
                
                try:
                    # 1. LOAD DATA dengan loader custom untuk RCA
                    print(f"[1/5] Loading data...")
                    
                    # SELALU gunakan RCA data loader (hanya ini yang didukung)
                    X_train, X_test, feature_metadata, y_test = RCAModelLoader.load_rca_data(n_test_samples=n_test_samples)
                    
                    if X_train is None or X_test is None:
                        raise ValueError("Failed to load RCA data")
                    
                    print(f"    ✓ X_train shape: {X_train.shape}")
                    print(f"    ✓ X_test shape: {X_test.shape}")
                    print(f"    ✓ Features: {feature_metadata['feature_names']}")
                    print(f"    ✓ Number of features: {len(feature_metadata['feature_names'])}")
                    
                    # 2. LOAD MODEL
                    print(f"[2/5] Loading model...")
                    
                    # SELALU gunakan RCA model loader
                    model = RCAModelLoader.load_rca_model()
                    if model is None:
                        raise ValueError("Failed to load RCA model")
                    
                    print(f"    ✓ Model type: {type(model).__name__}")
                    print(f"    ✓ Model loaded successfully")
                    
                    # 3. COMPUTE PREDICTIONS
                    print(f"[3/5] Computing predictions...")
                    with torch.no_grad():
                        predictions = model(X_test)
                        pred_classes = predictions.argmax(dim=-1) if predictions.dim() > 1 else predictions
                    
                    print(f"    ✓ Predictions shape: {predictions.shape}")
                    print(f"    ✓ Unique classes predicted: {torch.unique(pred_classes).tolist()}")
                    
                    # 4. SAVE TEST DATA
                    print(f"[4/5] Saving test data...")
                    test_data_dict = {
                        'X_test': X_test.numpy(),
                        'predictions': predictions.numpy(),
                        'pred_classes': pred_classes.numpy(),
                        'feature_names': feature_metadata['feature_names']
                    }
                    
                    test_data_path = f'{folder_name}/test_data.npy'
                    np.save(test_data_path, test_data_dict)
                    print(f"    ✓ Test data saved to: {test_data_path}")
                    
                    # Juga simpan sebagai CSV
                    csv_path = f'{folder_name}/test_data.csv'
                    df_test = pd.DataFrame(
                        X_test.numpy(),
                        columns=feature_metadata['feature_names']
                    )
                    df_test['predicted_class'] = pred_classes.numpy()
                    df_test.to_csv(csv_path, index=False)
                    print(f"    ✓ Test data also saved as CSV: {csv_path}")
                    
                except Exception as e:
                    print(f"    ✗ ERROR during setup: {e}")
                    import traceback
                    traceback.print_exc()
                    continue
                
                # 5. GENERATE EXPLANATIONS
                print(f"[5/5] Generating explanations for {len(available_methods)} available methods...")
                
                for orig_method, method in zip(available_methods, mapped_methods):
                    try:
                        print(f"\n  Method: {orig_method} → {method}")
                        print(f"  Elapsed time: {time.time() - start_time:.2f}s")
                        
                        # Skip control method (biasanya random)
                        if method == 'control':
                            print(f"  Skipping control method...")
                            # Buat random explanations sebagai kontrol
                            explanations_np = np.random.randn(*X_test.shape)
                            filename = f'{folder_name}/control_explanations.npy'
                            np.save(filename, explanations_np)
                            print(f"  ✓ Control (random) explanations saved to: {filename}")
                            continue
                        
                        # Get parameters from config
                        if orig_method in config.get('explainers', {}):
                            method_params = config['explainers'][orig_method].copy()
                        else:
                            method_params = {}
                        
                        # Configure parameters dengan cara yang benar
                        param_dict = {}
                        try:
                            param_dict = utils.fill_param_dict(method, method_params, X_train)
                        except:
                            # Jika fill_param_dict gagal, buat param_dict manual
                            param_dict = method_params.copy()
                        
                        # ==========================================================
                        # FIX CRITICAL: PARAMETER PASSING UNTUK LIME/SHAP
                        # ==========================================================
                        if method == 'lime':
                            # LIME MEMBUTUHKAN X_train, bukan 'data'
                            X_train_np = X_train.detach().cpu().numpy()
                            
                            # Update param_dict sesuai dengan error sebelumnya
                            param_dict['X_train'] = X_train  # Torch tensor
                            param_dict['feature_names'] = feature_metadata['feature_names']
                            param_dict['categorical_features'] = feature_metadata.get('categorical_features', [])
                            
                            # Tambahkan juga untuk kompatibilitas
                            param_dict['data'] = X_train_np
                            param_dict['feature_metadata'] = feature_metadata
                            
                            # Set default untuk LIME jika tidak ada
                            if 'n_samples' not in param_dict:
                                param_dict['n_samples'] = 500
                            if 'mode' not in param_dict:
                                param_dict['mode'] = 'tabular'
                            
                            print(f"  LIME params: X_train shape={X_train.shape}, n_samples={param_dict.get('n_samples')}")
                        
                        elif method == 'shap':
                            # SHAP juga butuh data
                            X_train_np = X_train.detach().cpu().numpy()
                            param_dict['data'] = X_train_np
                            param_dict['feature_names'] = feature_metadata['feature_names']
                            
                            # Set default untuk SHAP jika tidak ada
                            if 'n_samples' not in param_dict:
                                param_dict['n_samples'] = 100
                            
                            print(f"  SHAP params: n_samples={param_dict.get('n_samples', 100)}")
                        
                        elif method in ['grad', 'ig', 'itg', 'sg']:
                            print(f"  ⚠️ Method {method} might not be available, trying anyway...")
                            # Tetap tambahkan data untuk konsistensi
                            X_train_np = X_train.detach().cpu().numpy()
                            param_dict['data'] = X_train_np
                        
                        # Compute explanations
                        print(f"  Computing explanations...")
                        
                        # Buat explainer
                        explainer = Explainer(method, model, param_dict)
                        
                        # Generate explanations
                        if method in ['lime', 'shap']:
                            explanations = explainer.get_explanations(X_test, pred_classes)
                        else:
                            try:
                                explanations = explainer.get_explanations(X_test)
                            except:
                                # Fallback untuk method yang mungkin tidak support pred_classes
                                explanations = explainer.get_explanations(X_test, pred_classes)
                        
                        # Convert to numpy
                        if hasattr(explanations, 'detach'):
                            explanations_np = explanations.detach().cpu().numpy()
                        elif hasattr(explanations, 'numpy'):
                            explanations_np = explanations.numpy()
                        else:
                            explanations_np = np.array(explanations)
                        
                        print(f"  ✓ Explanation shape: {explanations_np.shape}")
                        
                        # Save explanations
                        filename = f'{folder_name}/{orig_method}_explanations.npy'
                        np.save(filename, explanations_np)
                        print(f"  ✓ Saved to: {filename}")
                        
                        # Juga simpan sebagai CSV untuk analisis mudah
                        if explanations_np.ndim == 2:
                            csv_filename = f'{folder_name}/{orig_method}_explanations.csv'
                            df_explanations = pd.DataFrame(
                                explanations_np,
                                columns=feature_metadata['feature_names']
                            )
                            df_explanations.to_csv(csv_filename, index=False)
                            print(f"  ✓ Also saved as CSV: {csv_filename}")
                        
                    except Exception as e:
                        print(f"  ✗ ERROR with method {orig_method}: {e}")
                        import traceback
                        traceback.print_exc()
                        continue
                
                print(f"✅ Completed for {model_name}_{data_name}")
        
        total_time = time.time() - start_time
        print("\n" + "=" * 80)
        print(f"✅ EXPLANATIONS GENERATED SUCCESSFULLY!")
        print(f"⏱️  Total time: {total_time:.2f} seconds")
        print(f"📁 Output saved in: explanations/")
        print("=" * 80)
        
        # Save summary report
        summary = {
            'timestamp': time.strftime("%Y-%m-%d %H:%M:%S"),
            'total_time_seconds': total_time,
            'methods_generated': available_methods,
            'data_processed': config['data_names'],
            'models_processed': config['model_names'],
            'n_test_samples': n_test_samples,
            'output_directory': 'explanations/'
        }
        
        summary_path = 'explanation_generation_summary.json'
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"📄 Summary saved to: {summary_path}")
        
    except Exception as e:
        print(f"\n❌ CRITICAL ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

# ============================================================================
# ALTERNATIVE: MINIMAL VERSION HANYA UNTUK SHAP DAN LIME
# ============================================================================
def generate_minimal_explanations():
    """Versi minimal hanya untuk SHAP dan LIME"""
    print("=" * 80)
    print("MINIMAL RCA EXPLANATIONS - SHAP & LIME ONLY")
    print("=" * 80)
    
    # Load config
    config_path = r"D:\semester 7\skripsi\code\xai new\experiment_config.json"
    try:
        config = utils.load_config(config_path)
    except:
        print(f"⚠️ Could not load config, using defaults")
        config = {}
    
    # Hanya gunakan shap dan lime
    methods = ['shap', 'lime']
    n_test_samples = 50  # Lebih sedikit untuk testing
    
    for method in methods:
        print(f"\n🔍 Generating {method.upper()} explanations...")
        
        # Load RCA model dan data
        model = RCAModelLoader.load_rca_model()
        X_train, X_test, feature_metadata, _ = RCAModelLoader.load_rca_data(n_test_samples=n_test_samples)
        
        if model is None or X_train is None:
            print(f"❌ Failed to load model or data for {method}")
            continue
        
        # Get predictions
        with torch.no_grad():
            predictions = model(X_test)
            pred_classes = predictions.argmax(dim=-1)
        
        # Setup parameters
        param_dict = {}
        if method == 'lime':
            param_dict = {
                'X_train': X_train,
                'feature_names': feature_metadata['feature_names'],
                'categorical_features': feature_metadata.get('categorical_features', []),
                'n_samples': 500,
                'mode': 'tabular'
            }
        elif method == 'shap':
            param_dict = {
                'data': X_train.numpy(),
                'feature_names': feature_metadata['feature_names'],
                'n_samples': 100
            }
        
        try:
            # Generate explanations
            explainer = Explainer(method, model, param_dict)
            explanations = explainer.get_explanations(X_test, pred_classes)
            
            # Save
            if hasattr(explanations, 'detach'):
                explanations_np = explanations.detach().cpu().numpy()
            elif hasattr(explanations, 'numpy'):
                explanations_np = explanations.numpy()
            else:
                explanations_np = np.array(explanations)
            
            os.makedirs('minimal_explanations', exist_ok=True)
            np.save(f'minimal_explanations/{method}_explanations.npy', explanations_np)
            
            # Save as CSV
            if explanations_np.ndim == 2:
                df = pd.DataFrame(explanations_np, columns=feature_metadata['feature_names'])
                df.to_csv(f'minimal_explanations/{method}_explanations.csv', index=False)
            
            print(f"✅ {method.upper()} explanations saved!")
            print(f"   Shape: {explanations_np.shape}")
            
        except Exception as e:
            print(f"❌ Error with {method}: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n✅ Minimal explanations completed!")

# Uncomment untuk testing cepat
# if __name__ == '__main__':
#     generate_minimal_explanations()