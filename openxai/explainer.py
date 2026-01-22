# File: openxai/explainer.py  (FULL VERSION - FIXED FOR YOUR SETUP)
import torch
import numpy as np

from openxai.explainers import (
    Gradient, IntegratedGradients, InputTimesGradient,
    SmoothGrad, LIME, SHAPExplainerC, RandomBaseline
)

explainers_dict = {
    'grad': Gradient,
    'sg': SmoothGrad,
    'itg': InputTimesGradient,
    'ig': IntegratedGradients,
    'shap': SHAPExplainerC,
    'lime': LIME,
    'control': RandomBaseline
}


def Explainer(method, model, param_dict=None):
    """
    Factory function to create OpenXAI explainer objects.

    Notes (important for your project):
    - LIME in your OpenXAI version requires `data` in __init__
      and DOES NOT accept `categorical_features`.
    - Gradient-based methods rely on Captum; your model wrapper must
      keep the autograd graph alive (already fixed in model.py).
    """
    if param_dict is None:
        param_dict = {}

    if method not in explainers_dict:
        raise NotImplementedError(f"Method {method} not implemented.")

    print(f"🔧 Creating {method.upper()} explainer...")

    # Optional context (might or might not exist, depending on utils.fill_param_dict)
    X_train = param_dict.get('X_train', None)
    feature_names = param_dict.get('feature_names', None)

    # Base kwargs (many explainers take model=...)
    final_kwargs = {'model': model}

    # Only allow kwargs that are known to be used by your explainers' __init__
    # IMPORTANT: Do NOT include 'categorical_features' because your LIME crashes with it.
    ALLOWED_INIT_KWARGS = [
        'n_samples',
        'standard_deviation',
        'seed',
        'absolute_value',
        'model_impl',
        'kernel_width',
        'std',
        'mode',
        'sample_around_instance',
        'discretize_continuous',
        'data',
        'feature_names',
    ]

    for k, v in param_dict.items():
        if k in ALLOWED_INIT_KWARGS:
            final_kwargs[k] = v

    try:
        # --------------------------
        # IG (special handling)
        # --------------------------
        if method == 'ig':
            # IG in this repo version expects (model) only in __init__
            explainer = explainers_dict[method](model)

            # Provide baseline if X_train exists
            if X_train is not None:
                if torch.is_tensor(X_train):
                    explainer.baselines = torch.mean(X_train, dim=0, keepdim=True)
                else:
                    X_train_t = torch.tensor(np.array(X_train), dtype=torch.float32)
                    explainer.baselines = torch.mean(X_train_t, dim=0, keepdim=True)

            # store extra params for get_explanations
            explainer.ig_method = param_dict.get('method', 'gausslegendre')
            explainer.multiply_by_inputs = param_dict.get('multiply_by_inputs', False)

        # --------------------------
        # SHAP
        # --------------------------
        elif method == 'shap':
            explainer = explainers_dict[method](**final_kwargs)

            # some SHAP implementations might want to access X_train later
            if X_train is not None:
                explainer.X_train = X_train

        # --------------------------
        # LIME (special handling)
        # --------------------------
        elif method == 'lime':
            # LIME requires 'data' in __init__
            if 'data' not in final_kwargs:
                if X_train is None:
                    raise ValueError(
                        "LIME membutuhkan 'data' (background). "
                        "Pastikan param_dict berisi 'data' atau 'X_train'."
                    )
                final_kwargs['data'] = X_train.detach().cpu().numpy() if torch.is_tensor(X_train) else np.array(X_train)

            # default mode
            if 'mode' not in final_kwargs:
                final_kwargs['mode'] = 'tabular'

            # ensure we NEVER pass categorical_features (not supported)
            final_kwargs.pop('categorical_features', None)

            explainer = explainers_dict[method](**final_kwargs)

            # attach context (optional)
            if X_train is not None:
                explainer.X_train = X_train
            if feature_names is not None:
                explainer.feature_names = feature_names

        # --------------------------
        # Default: grad, itg, sg, control
        # --------------------------
        else:
            explainer = explainers_dict[method](**final_kwargs)

        print(f" Using params for init: {list(final_kwargs.keys())}")
        print(f" ✅ {method.upper()} created successfully")

    except Exception as e:
        # Fallback attempt with minimal args
        try:
            if method == 'lime':
                # minimal LIME still needs data
                if X_train is None and 'data' not in final_kwargs:
                    raise e

                data = final_kwargs.get('data')
                if data is None:
                    data = X_train.detach().cpu().numpy() if torch.is_tensor(X_train) else np.array(X_train)

                explainer = explainers_dict[method](
                    model=model,
                    data=data,
                    mode=final_kwargs.get('mode', 'tabular')
                )

            else:
                explainer = explainers_dict[method](model)

            print(f"  ⚠️ Fallback: {method.upper()} created with minimal params. Error details: {e}")

        except Exception as e_min:
            raise ValueError(
                f"Failed to create {method} explainer. "
                f"Error: {e} | Fallback Error: {e_min}"
            )

    return explainer
