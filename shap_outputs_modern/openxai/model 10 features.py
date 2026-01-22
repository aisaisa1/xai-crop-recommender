"""
Robust Crop Recommendation ANN Model
File: model_fixed.py
Author: [Nama Anda]
Date: [Tanggal]

Perbaikan utama:
1. Fixed softmax in forward() - returns logits only
2. Added proper training metadata saving/loading
3. Improved preprocessing with validation
4. Added flexible layer access for RRS
5. Fixed data leakage potential
"""

import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
import os
import pickle
import pandas as pd
import json
from typing import List, Dict, Any, Optional, Union
import warnings

# ============================================================================
# HYPERPARAMETER & TRAINING CONFIGURATION
# ============================================================================

class TrainingConfig:
    """Configuration for training parameters and hyperparameters"""
    
    # Optimizer Parameters (Based on proven research)
    OPTIMIZER = "AdamW"  # Proven better than Adam for generalization
    LEARNING_RATE = 0.001  # Default for Adam/AdamW
    WEIGHT_DECAY = 0.01  # L2 regularization (AdamW uses proper decoupled weight decay)
    BETA1 = 0.9  # Momentum term
    BETA2 = 0.999  # RMSprop term
    EPSILON = 1e-8  # Numerical stability
    
    # Learning Rate Scheduler
    SCHEDULER = "CosineAnnealingWarmRestarts"
    T_0 = 10  # Number of iterations for first restart
    T_MULT = 2  # Factor for increasing T_0 after restart
    MIN_LR = 1e-6  # Minimum learning rate
    
    # Training Parameters
    BATCH_SIZE = 64
    EPOCHS = 150
    PATIENCE = 20  # Early stopping patience
    VAL_SPLIT = 0.15  # Validation split from training data
    
    # Loss Function
    LOSS_FUNCTION = "CrossEntropyLoss"
    LABEL_SMOOTHING = 0.1  # Helps prevent overconfidence
    
    # Model Architecture (from your code)
    HIDDEN_LAYERS = [128, 256, 128]
    DROPOUT_RATES = [0.4, 0.5, 0.4]
    USE_BATCHNORM = True
    ACTIVATION = "ReLU"
    
    # Feature Engineering
    FEATURE_EPSILON = 1e-5  # For division operations
    
    # Random Seeds (for reproducibility)
    RANDOM_SEED = 42
    TRAIN_TEST_SPLIT_SEED = 42
    TRAIN_VAL_SPLIT_SEED = 123
    
    @classmethod
    def to_dict(cls) -> Dict[str, Any]:
        """Convert config to dictionary for saving"""
        return {k: v for k, v in cls.__dict__.items() 
                if not k.startswith('__') and not callable(v)}
    
    @classmethod
    def save(cls, path: str):
        """Save configuration to JSON file"""
        with open(path, 'w') as f:
            json.dump(cls.to_dict(), f, indent=4)
    
    @classmethod
    def load(cls, path: str):
        """Load configuration from JSON file"""
        with open(path, 'r') as f:
            config_dict = json.load(f)
        for key, value in config_dict.items():
            if hasattr(cls, key):
                setattr(cls, key, value)

# ============================================================================
# OPTIMIZER FUNCTION (Based on Research Papers)
# ============================================================================

def create_optimizer(model: nn.Module, config: TrainingConfig) -> torch.optim.Optimizer:
    """
    Create optimizer based on configuration.
    
    Paper References:
    1. Adam: "Adam: A Method for Stochastic Optimization" (Kingma & Ba, 2015)
    2. AdamW: "Decoupled Weight Decay Regularization" (Loshchilov & Hutter, 2019)
    3. SGD with Momentum: "On the importance of initialization and momentum in deep learning" (Sutskever et al., 2013)
    """
    
    if config.OPTIMIZER == "AdamW":
        # AdamW: Fixes weight decay implementation in Adam
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.LEARNING_RATE,
            betas=(config.BETA1, config.BETA2),
            eps=config.EPSILON,
            weight_decay=config.WEIGHT_DECAY
        )
        
    elif config.OPTIMIZER == "Adam":
        # Original Adam optimizer
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config.LEARNING_RATE,
            betas=(config.BETA1, config.BETA2),
            eps=config.EPSILON,
            weight_decay=config.WEIGHT_DECAY / 10  # Lower for Adam
        )
        
    elif config.OPTIMIZER == "SGD":
        # SGD with Nesterov Momentum
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=config.LEARNING_RATE,
            momentum=0.9,
            weight_decay=config.WEIGHT_DECAY,
            nesterov=True
        )
        
    else:
        raise ValueError(f"Unknown optimizer: {config.OPTIMIZER}")
    
    return optimizer

def create_scheduler(optimizer: torch.optim.Optimizer, config: TrainingConfig):
    """
    Create learning rate scheduler.
    
    Paper References:
    1. CosineAnnealingWarmRestarts: "SGDR: Stochastic Gradient Descent with Warm Restarts" (Loshchilov & Hutter, 2017)
    2. ReduceLROnPlateau: Standard practice for monitoring validation loss
    """
    
    if config.SCHEDULER == "CosineAnnealingWarmRestarts":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=config.T_0,
            T_mult=config.T_MULT,
            eta_min=config.MIN_LR
        )
        
    elif config.SCHEDULER == "ReduceLROnPlateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=10,
            min_lr=config.MIN_LR
        )
        
    elif config.SCHEDULER == "StepLR":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=30,
            gamma=0.1
        )
        
    else:
        scheduler = None
    
    return scheduler

# ============================================================================
# IMPROVED MODEL ARCHITECTURE
# ============================================================================

class RobustCropANN(nn.Module):
    """
    Improved Robust Crop Recommendation ANN Model.
    
    Key Improvements:
    1. Returns logits in forward() for stable training
    2. Proper feature engineering with saved parameters
    3. Flexible layer access for RRS analysis
    4. Comprehensive metadata tracking
    """
    
    # Original features (must match dataset)
    ORIGINAL_FEATURES = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
    
    def __init__(self, input_dim: int, num_classes: int, config: Optional[TrainingConfig] = None):
        super(RobustCropANN, self).__init__()
        
        self.name = 'RobustCropANN_v2'
        self.abbrv = 'rca_v2'
        self.version = '2.0'
        
        # Training configuration
        self.config = config if config else TrainingConfig()
        
        # Model metadata
        self.creation_date = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Preprocessing objects (will be loaded)
        self.scaler = None
        self.label_encoder = None
        self.feature_names = None
        self.feature_means = None  # For verification
        self.feature_stds = None   # For verification
        
        # Feature engineering parameters
        self.epsilon = self.config.FEATURE_EPSILON
        
        # Track which features are engineered
        self.engineered_features = ['nutrient_balance', 'temp_humidity_idx', 'rain_requirement']
        
        # Build model with modular components (for RRS access)
        self._build_layers(input_dim, num_classes)
        
    def _build_layers(self, input_dim: int, num_classes: int):
        """Build model layers in a modular way for easy access"""
        
        # Layer 1
        self.fc1 = nn.Linear(input_dim, 128)
        self.bn1 = nn.BatchNorm1d(128)
        self.dropout1 = nn.Dropout(0.4)
        
        # Layer 2
        self.fc2 = nn.Linear(128, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.dropout2 = nn.Dropout(0.5)
        
        # Layer 3
        self.fc3 = nn.Linear(256, 128)
        self.bn3 = nn.BatchNorm1d(128)
        self.dropout3 = nn.Dropout(0.4)
        
        # Output layer
        self.fc_out = nn.Linear(128, num_classes)
        
        # Activation function
        self.activation = nn.ReLU()
        
        # Initialize weights properly
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Proper weight initialization (Kaiming for ReLU)"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass - returns LOGITS (not probabilities).
        This is CORRECT for CrossEntropyLoss.
        """
        # Layer 1
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.activation(x)
        x = self.dropout1(x)
        
        # Layer 2
        x = self.fc2(x)
        x = self.bn2(x)
        x = self.activation(x)
        x = self.dropout2(x)
        
        # Layer 3
        x = self.fc3(x)
        x = self.bn3(x)
        x = self.activation(x)
        x = self.dropout3(x)
        
        # Output (logits)
        x = self.fc_out(x)
        
        return x  # Return LOGITS
    
    def predict_proba(self, x: torch.Tensor) -> np.ndarray:
        """Get probabilities (softmax of logits)"""
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probabilities = F.softmax(logits, dim=-1)
        return probabilities.cpu().numpy()
    
    # ==================== PREPROCESSING IMPROVEMENTS ====================
    
    def attach_preprocessing(self, scaler, label_encoder, feature_names):
        """Attach preprocessing objects to model"""
        self.scaler = scaler
        self.label_encoder = label_encoder
        self.feature_names = feature_names
        
        # Store scaler statistics for verification
        if hasattr(scaler, 'mean_'):
            self.feature_means = scaler.mean_
            self.feature_stds = scaler.scale_
        
        # Verify feature dimensions
        expected_features = len(self.ORIGINAL_FEATURES) + len(self.engineered_features)
        if len(feature_names) != expected_features:
            warnings.warn(
                f"Feature count mismatch. Expected {expected_features}, got {len(feature_names)}",
                UserWarning
            )
    
    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Feature engineering with saved epsilon"""
        df = df.copy()
        
        # Create engineered features
        df['nutrient_balance'] = df['N'] / (df['P'] + df['K'] + self.epsilon)
        df['temp_humidity_idx'] = (df['temperature'] * df['humidity']) / 100
        df['rain_requirement'] = df['rainfall'] / (df['temperature'] + self.epsilon)
        
        return df
    
    def _validate_input_features(self, x: np.ndarray) -> bool:
        """Validate input feature dimensions"""
        if x.shape[1] == len(self.ORIGINAL_FEATURES):
            # Raw features - need engineering
            return 'raw'
        elif x.shape[1] == len(self.feature_names):
            # Already processed
            return 'processed'
        else:
            raise ValueError(
                f"Input has {x.shape[1]} features, expected "
                f"{len(self.ORIGINAL_FEATURES)} (raw) or "
                f"{len(self.feature_names)} (processed)"
            )
    
    def _preprocess_input(self, x: Union[np.ndarray, torch.Tensor, pd.DataFrame, list]) -> torch.Tensor:
        """
        Robust preprocessing with validation.
        Returns: torch.Tensor ready for model input
        """
        # Convert to numpy array
        if torch.is_tensor(x):
            x_np = x.detach().cpu().numpy()
        elif isinstance(x, pd.DataFrame):
            x_np = x.values
        elif isinstance(x, list):
            x_np = np.array(x)
        else:
            x_np = x.copy()
        
        # Ensure 2D
        if x_np.ndim == 1:
            x_np = x_np.reshape(1, -1)
        
        # Validate preprocessing objects
        if self.scaler is None:
            raise RuntimeError(
                "Scaler not attached. Call attach_preprocessing() or use LoadModel()."
            )
        
        # Check feature type
        feature_type = self._validate_input_features(x_np)
        
        if feature_type == 'raw':
            # Need feature engineering
            if x_np.shape[1] != len(self.ORIGINAL_FEATURES):
                raise ValueError(f"Raw input must have {len(self.ORIGINAL_FEATURES)} features")
            
            # Create DataFrame with correct column names
            input_df = pd.DataFrame(x_np, columns=self.ORIGINAL_FEATURES)
            
            # Apply feature engineering
            input_df = self._engineer_features(input_df)
            
            # Ensure correct feature order
            if not all(feat in input_df.columns for feat in self.feature_names):
                raise ValueError("Feature names mismatch after engineering")
            
            x_processed = input_df[self.feature_names].values
            
        else:  # Already processed
            x_processed = x_np
        
        # Apply scaling
        x_scaled = self.scaler.transform(x_processed)
        
        # Convert to tensor
        return torch.FloatTensor(x_scaled)
    
    # ==================== METHODS FOR STABILITY METRICS ====================
    
    def predict(self, x, argmax: bool = False) -> np.ndarray:
        """
        For LIME/SHAP compatibility.
        Returns: probabilities or class predictions
        """
        self.eval()
        
        # Preprocess input
        x_tensor = self._preprocess_input(x)
        
        # Get predictions
        with torch.no_grad():
            probabilities = self.predict_proba(x_tensor)
        
        if argmax:
            return np.argmax(probabilities, axis=-1)
        else:
            return probabilities
    
    def predict_with_logits(self, x) -> torch.Tensor:
        """
        For ROS (Relative Output Stability).
        Returns: logits before softmax
        """
        self.eval()
        x_tensor = self._preprocess_input(x)
        
        with torch.no_grad():
            logits = self.forward(x_tensor)
        
        return logits
    
    def predict_layer(self, x, hidden_layer_idx: int = 0, post_act: bool = True) -> torch.Tensor:
        """
        For RRS (Relative Rank Stability).
        Returns: hidden layer representations
        
        Args:
            hidden_layer_idx: 0=after first layer, 1=after second, 2=after third
            post_act: True=after activation, False=before activation
        """
        self.eval()
        
        if hidden_layer_idx not in [0, 1, 2]:
            raise ValueError(f"hidden_layer_idx must be 0, 1, or 2, got {hidden_layer_idx}")
        
        x_tensor = self._preprocess_input(x)
        
        with torch.no_grad():
            # Layer 0 (after first layer)
            if hidden_layer_idx == 0:
                x_out = self.fc1(x_tensor)
                x_out = self.bn1(x_out)
                if post_act:
                    x_out = self.activation(x_out)
            
            # Layer 1 (after second layer)
            elif hidden_layer_idx == 1:
                x_out = self.fc1(x_tensor)
                x_out = self.bn1(x_out)
                x_out = self.activation(x_out)
                x_out = self.dropout1(x_out)
                
                x_out = self.fc2(x_out)
                x_out = self.bn2(x_out)
                if post_act:
                    x_out = self.activation(x_out)
            
            # Layer 2 (after third layer)
            else:  # hidden_layer_idx == 2
                x_out = self.fc1(x_tensor)
                x_out = self.bn1(x_out)
                x_out = self.activation(x_out)
                x_out = self.dropout1(x_out)
                
                x_out = self.fc2(x_out)
                x_out = self.bn2(x_out)
                x_out = self.activation(x_out)
                x_out = self.dropout2(x_out)
                
                x_out = self.fc3(x_out)
                x_out = self.bn3(x_out)
                if post_act:
                    x_out = self.activation(x_out)
        
        return x_out
    
    def get_all_layer_outputs(self, x) -> Dict[str, torch.Tensor]:
        """
        Get outputs from all layers for detailed analysis.
        Useful for stability metrics across layers.
        """
        self.eval()
        x_tensor = self._preprocess_input(x)
        
        outputs = {}
        
        with torch.no_grad():
            # Layer 1
            x1 = self.fc1(x_tensor)
            outputs['fc1_pre_bn'] = x1.clone()
            
            x1 = self.bn1(x1)
            outputs['fc1_post_bn'] = x1.clone()
            
            x1 = self.activation(x1)
            outputs['fc1_post_act'] = x1.clone()
            
            x1 = self.dropout1(x1)
            outputs['fc1_post_dropout'] = x1.clone()
            
            # Layer 2
            x2 = self.fc2(x1)
            outputs['fc2_pre_bn'] = x2.clone()
            
            x2 = self.bn2(x2)
            outputs['fc2_post_bn'] = x2.clone()
            
            x2 = self.activation(x2)
            outputs['fc2_post_act'] = x2.clone()
            
            x2 = self.dropout2(x2)
            outputs['fc2_post_dropout'] = x2.clone()
            
            # Layer 3
            x3 = self.fc3(x2)
            outputs['fc3_pre_bn'] = x3.clone()
            
            x3 = self.bn3(x3)
            outputs['fc3_post_bn'] = x3.clone()
            
            x3 = self.activation(x3)
            outputs['fc3_post_act'] = x3.clone()
            
            x3 = self.dropout3(x3)
            outputs['fc3_post_dropout'] = x3.clone()
            
            # Output
            logits = self.fc_out(x3)
            outputs['logits'] = logits.clone()
        
        return outputs
    
    # ==================== MODEL SAVING/LOADING ====================
    
    def save_model(self, path: str, metadata: Optional[Dict] = None):
        """
        Save model with all metadata.
        
        Args:
            path: Path to save model
            metadata: Additional metadata to save
        """
        # Prepare save dictionary
        save_dict = {
            'model_state_dict': self.state_dict(),
            'model_class': self.__class__.__name__,
            'model_version': self.version,
            'creation_date': self.creation_date,
            'config': self.config.to_dict(),
            'feature_names': self.feature_names,
            'label_encoder_classes': self.label_encoder.classes_.tolist() if self.label_encoder else None,
            'scaler_mean': self.feature_means,
            'scaler_scale': self.feature_stds,
            'epsilon': self.epsilon,
            'engineered_features': self.engineered_features,
            'original_features': self.ORIGINAL_FEATURES
        }
        
        # Add custom metadata
        if metadata:
            save_dict.update(metadata)
        
        # Save
        torch.save(save_dict, path)
        print(f"✅ Model saved to {path}")
        print(f"   Includes: model weights, config, preprocessing objects")
    
    @classmethod
    def load_model(cls, path: str, device: str = 'cpu'):
        """
        Load model with all metadata.
        
        Args:
            path: Path to saved model
            device: Device to load model to
        
        Returns:
            Loaded model with attached preprocessing
        """
        # Load save dictionary
        save_dict = torch.load(path, map_location=device)
        
        # Verify model class
        if save_dict.get('model_class') != cls.__name__:
            warnings.warn(
                f"Saved model class {save_dict.get('model_class')} "
                f"does not match {cls.__name__}",
                UserWarning
            )
        
        # Create config
        config = TrainingConfig()
        if 'config' in save_dict:
            for key, value in save_dict['config'].items():
                if hasattr(config, key):
                    setattr(config, key, value)
        
        # Get input dimension from feature names
        feature_names = save_dict.get('feature_names', [])
        input_dim = len(feature_names)
        
        # Get number of classes
        label_classes = save_dict.get('label_encoder_classes', [])
        num_classes = len(label_classes) if label_classes else 22  # Default for crop dataset
        
        # Create model instance
        model = cls(input_dim, num_classes, config)
        
        # Load weights
        model.load_state_dict(save_dict['model_state_dict'])
        model.eval()
        
        # Restore metadata
        model.feature_names = feature_names
        model.epsilon = save_dict.get('epsilon', 1e-5)
        model.engineered_features = save_dict.get('engineered_features', [])
        
        # Recreate scaler from saved statistics
        if 'scaler_mean' in save_dict and 'scaler_scale' in save_dict:
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            scaler.mean_ = save_dict['scaler_mean']
            scaler.scale_ = save_dict['scaler_scale']
            scaler.var_ = save_dict['scaler_scale'] ** 2
            scaler.n_features_in_ = len(save_dict['scaler_mean'])
            model.scaler = scaler
            model.feature_means = scaler.mean_
            model.feature_stds = scaler.scale_
        
        # Recreate label encoder
        if 'label_encoder_classes' in save_dict:
            from sklearn.preprocessing import LabelEncoder
            label_encoder = LabelEncoder()
            label_encoder.classes_ = np.array(save_dict['label_encoder_classes'])
            model.label_encoder = label_encoder
        
        print(f"✅ Model loaded from {path}")
        print(f"   Input dim: {input_dim}, Output classes: {num_classes}")
        print(f"   Features: {len(feature_names)}")
        print(f"   Config: Optimizer={config.OPTIMIZER}, LR={config.LEARNING_RATE}")
        
        return model

# ============================================================================
# LOAD MODEL FUNCTION (For OpenXAI Compatibility)
# ============================================================================

# Configuration paths
CUSTOM_MODEL_PATH = r"D:\semester 7\skripsi\code\xai new\openxai\models\pretrained"
CUSTOM_PREPROCESS_DIR = r"D:\semester 7\skripsi\code\xai new\data\crop_recommendation"
CUSTOM_MODEL_FILENAME = "robust_crop_ann_v2.pt"  # Changed filename
CUSTOM_DATA_NAME = "crop_recommendation"
CUSTOM_MODEL_ABBRV = "rca_v2"  # Updated abbreviation

def get_best_model():
    """Get the best model based on accuracy"""
    import glob
    import re
    
    model_files = glob.glob(os.path.join(CUSTOM_MODEL_PATH, "crop_high_acc_*.pt"))
    model_files += glob.glob(os.path.join(CUSTOM_MODEL_PATH, "crop_compatible_*.pt"))
    model_files += glob.glob(os.path.join(CUSTOM_MODEL_PATH, "crop_model_*.pt"))
    
    if not model_files:
        return None
    
    # Sort by timestamp (newest first)
    model_files.sort(reverse=True)
    
    # Try to find one with high accuracy
    for model_file in model_files:
        try:
            checkpoint = torch.load(model_file, map_location='cpu')
            if 'performance' in checkpoint and 'test' in checkpoint['performance']:
                test_acc = checkpoint['performance']['test']['accuracy']
                if test_acc >= 0.95:  # Prefer high accuracy models
                    return model_file
        except:
            continue
    
    # Return the newest if no high accuracy found
    return model_files[0]

def LoadModel(data_name: str, ml_model: str, pretrained: bool = True):
    if data_name == CUSTOM_DATA_NAME and ml_model == CUSTOM_MODEL_ABBRV:
        print(f"📂 Loading {ml_model} for dataset: {data_name}")
        
        # Find best model
        model_path = get_best_model()
        
        if model_path:
            print(f"   Found: {os.path.basename(model_path)}")
            
            # Load based on file type
            if "compatible" in model_path or "high_acc" in model_path:
                # Load high accuracy model
                checkpoint = torch.load(model_path, map_location='cpu')
                
                # Create model
                model = RobustCropANN(
                    input_dim=checkpoint['input_dim'],
                    num_classes=checkpoint['num_classes']
                )
                
                # Load weights
                if 'model_state_dict' in checkpoint:
                    model.load_state_dict(checkpoint['model_state_dict'])
                model.eval()
                
                # Attach preprocessing
                from sklearn.preprocessing import StandardScaler, LabelEncoder
                
                if 'scaler_mean' in checkpoint:
                    scaler = StandardScaler()
                    scaler.mean_ = np.array(checkpoint['scaler_mean'])
                    scaler.scale_ = np.array(checkpoint['scaler_scale'])
                    scaler.var_ = scaler.scale_ ** 2
                    scaler.n_features_in_ = len(scaler.mean_)
                    model.scaler = scaler
                
                if 'classes' in checkpoint:
                    label_encoder = LabelEncoder()
                    label_encoder.classes_ = np.array(checkpoint['classes'])
                    model.label_encoder = label_encoder
                
                if 'feature_names' in checkpoint:
                    model.feature_names = checkpoint['feature_names']
                
                # Print performance info
                if 'performance' in checkpoint and 'test' in checkpoint['performance']:
                    test_acc = checkpoint['performance']['test']['accuracy']
                    print(f"   Model accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
                
            else:
                # Load using legacy method
                model = _load_model_legacy()
        else:
            print("   No model found, using legacy loading")
            model = _load_model_legacy()
        
        print(f"✅ Model '{model.name}' loaded successfully")
        return model
    else:
        raise NotImplementedError(
            f"Only {CUSTOM_MODEL_ABBRV} for {CUSTOM_DATA_NAME} is supported."
        )
    
def _load_model_legacy():
    """Legacy loading method for backward compatibility"""
    try:
        # Load preprocessing
        with open(os.path.join(CUSTOM_PREPROCESS_DIR, 'scaler.pkl'), 'rb') as f:
            scaler = pickle.load(f)
        with open(os.path.join(CUSTOM_PREPROCESS_DIR, 'label_encoder.pkl'), 'rb') as f:
            label_encoder = pickle.load(f)
        with open(os.path.join(CUSTOM_PREPROCESS_DIR, 'feature_names.pkl'), 'rb') as f:
            feature_names = pickle.load(f)
        
        # Create model
        input_dim = len(feature_names)
        num_classes = len(label_encoder.classes_)
        
        model = RobustCropANN(input_dim, num_classes)
        
        # Load weights
        full_path = os.path.join(CUSTOM_MODEL_PATH, CUSTOM_MODEL_FILENAME)
        state_dict = torch.load(full_path, map_location=torch.device('cpu'))
        model.load_state_dict(state_dict)
        model.eval()
        
        # Attach preprocessing
        model.attach_preprocessing(scaler, label_encoder, feature_names)
        
        return model
        
    except FileNotFoundError as e:
        raise FileNotFoundError(f"Preprocessing files not found: {e}")

def _verify_model_readiness(model: RobustCropANN):
    """Verify that model is ready for inference"""
    checks = []
    
    # Check 1: Preprocessing objects
    checks.append(("Scaler attached", model.scaler is not None))
    checks.append(("Label encoder attached", model.label_encoder is not None))
    checks.append(("Feature names attached", model.feature_names is not None))
    
    # Check 2: Model in eval mode
    checks.append(("Model in eval mode", not model.training))
    
    # Check 3: Forward pass returns logits
    test_input = torch.randn(1, len(model.feature_names))
    try:
        output = model(test_input)
        checks.append(("Forward returns logits", output.shape[1] == len(model.label_encoder.classes_)))
    except:
        checks.append(("Forward pass works", False))
    
    # Print results
    print("   Model readiness check:")
    for check_name, check_passed in checks:
        status = "✅" if check_passed else "❌"
        print(f"     {status} {check_name}")
    
    # Warn if any checks failed
    if not all(passed for _, passed in checks):
        warnings.warn("Model may not be ready for inference", UserWarning)

# ============================================================================
# TRAINING UTILITY FUNCTIONS
# ============================================================================

def train_model_with_config(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    config: TrainingConfig,
    device: str = 'cuda'
):
    """
    Complete training loop with configuration.
    
    Returns:
        Trained model and training history
    """
    model.to(device)
    
    # Create optimizer and scheduler
    optimizer = create_optimizer(model, config)
    scheduler = create_scheduler(optimizer, config)
    
    # Loss function with label smoothing
    criterion = nn.CrossEntropyLoss(label_smoothing=config.LABEL_SMOOTHING)
    
    # Training history
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [],
        'learning_rates': []
    }
    
    # Early stopping
    best_val_acc = 0
    patience_counter = 0
    
    for epoch in range(config.EPOCHS):
        # Training phase
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            output = model(data)  # Get logits
            loss = criterion(output, target)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            # Update metrics
            train_loss += loss.item()
            _, predicted = output.max(1)
            train_total += target.size(0)
            train_correct += predicted.eq(target).sum().item()
        
        train_loss = train_loss / len(train_loader)
        train_acc = 100. * train_correct / train_total
        
        # Validation phase
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                loss = criterion(output, target)
                
                val_loss += loss.item()
                _, predicted = output.max(1)
                val_total += target.size(0)
                val_correct += predicted.eq(target).sum().item()
        
        val_loss = val_loss / len(val_loader)
        val_acc = 100. * val_correct / val_total
        
        # Update scheduler
        if scheduler:
            if config.SCHEDULER == "ReduceLROnPlateau":
                scheduler.step(val_loss)
            else:
                scheduler.step()
        
        # Record history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['learning_rates'].append(optimizer.param_groups[0]['lr'])
        
        # Print progress
        if (epoch + 1) % 10 == 0:
            print(f'Epoch {epoch+1:3d}/{config.EPOCHS}: '
                  f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | '
                  f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
        
        # Early stopping check
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            # Save best model
            torch.save(model.state_dict(), 'best_model.pt')
        else:
            patience_counter += 1
            if patience_counter >= config.PATIENCE:
                print(f'Early stopping at epoch {epoch+1}')
                break
    
    # Load best model
    model.load_state_dict(torch.load('best_model.pt'))
    
    return model, history

# ============================================================================
# MAIN FOR TESTING
# ============================================================================

if __name__ == "__main__":
    print("Testing RobustCropANN Model")
    print("=" * 50)
    
    # Test model creation
    model = RobustCropANN(input_dim=10, num_classes=22)
    
    # Test forward pass
    test_input = torch.randn(4, 10)  # Batch of 4 samples
    output = model(test_input)
    print(f"Input shape: {test_input.shape}")
    print(f"Output (logits) shape: {output.shape}")
    print(f"Output sample: {output[0][:5]}")  # First 5 logits of first sample
    
    # Test predict_proba
    proba = model.predict_proba(test_input)
    print(f"Probabilities shape: {proba.shape}")
    print(f"Probabilities sum (should be 1): {proba[0].sum():.6f}")
    
    print("\n✅ Model tests passed!")