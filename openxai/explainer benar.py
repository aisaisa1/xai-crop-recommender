# File: openxai/explainer.py (FINAL FIX)
import torch
import numpy as np

# Impor seperti sebelumnya
from openxai.explainers import (
    Gradient, IntegratedGradients, InputTimesGradient,
    SmoothGrad, LIME, SHAPExplainerC, RandomBaseline
)

explainers_dict = {
    'grad': Gradient, 'sg': SmoothGrad, 'itg': InputTimesGradient,
    'ig': IntegratedGradients, 'shap': SHAPExplainerC, 'lime': LIME,
    'control': RandomBaseline
}

def Explainer(method, model, param_dict=None):
    if param_dict is None: param_dict = {}

    if method not in explainers_dict:
        raise NotImplementedError(f"Method {method} not implemented.")
    
    print(f"🔧 Creating {method.upper()} explainer...")
    
    # 1. Simpan Data Context (Tidak dikirim ke __init__)
    X_train = param_dict.get('X_train')
    feature_names = param_dict.get('feature_names')
    
    # 2. Filtering Parameter yang Diizinkan (Hanya untuk __init__)
    final_kwargs = {'model': model}
    
    ALLOWED_INIT_KWARGS = ['n_samples', 'standard_deviation', 'seed', 'absolute_value',
                           'model_impl', 'kernel_width', 'std', 'mode', 
                           'sample_around_instance', 'discretize_continuous','data', 'categorical_features']
    
    for k, v in param_dict.items():
        if k in ALLOWED_INIT_KWARGS:
            final_kwargs[k] = v

    # 3. Inisialisasi Eksplisit
    try:
        if method == 'ig':
            # IG: Tidak ada parameter khusus di __init__ selain model
            # Baseline, method, multiply_by_inputs akan dilewatkan di get_explanations
            explainer = explainers_dict[method](model)
            
            # Tambahkan baseline ke objek explainer untuk diakses di get_explanations
            if X_train is not None:
                explainer.baselines = torch.mean(X_train, dim=0, keepdim=True)
            explainer.ig_method = param_dict.get('method', 'gausslegendre')
            explainer.multiply_by_inputs = param_dict.get('multiply_by_inputs', False)

        elif method == 'shap':
            # SHAP: Menggunakan model dan n_samples
            explainer = explainers_dict[method](**final_kwargs)
            
            # Tambahkan data context untuk diakses di get_explanations
            if X_train is not None:
                explainer.X_train = X_train # Simpan data training di objek explainer
            
        elif method == 'lime':
            # LIME: Menggunakan model dan kwargs dari config
            explainer = explainers_dict[method](**final_kwargs)
            
            # Tambahkan data context untuk diakses di get_explanations
            if X_train is not None:
                explainer.X_train = X_train
            if feature_names is not None:
                explainer.feature_names = feature_names # Simpan feature names

        else:
            # Grad, ITG, SG, Control: Menggunakan kwargs yang diizinkan
            explainer = explainers_dict[method](**final_kwargs)
            
        print(f" Using params for init: {list(final_kwargs.keys())}")
        print(f" ✅ {method.upper()} created successfully")

    except Exception as e:
        # Fallback hanya jika inisialisasi minimal berhasil
        try:
            explainer = explainers_dict[method](model)
            print(f"  ⚠️ Fallback: {method.upper()} created with only model. Error details: {e}")
        except Exception as e_min:
            raise ValueError(f"Failed to create {method} explainer. Error: {e} | Fallback Error: {e_min}")
    
    return explainer