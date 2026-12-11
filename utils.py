import os
import joblib
import numpy as np
import tensorflow as tf
from config import MODELS, PICKLES

# Cache loaded objects to avoid reloading on every request
_loaded_objects = {}

def load_preprocessor_pickles():
    """Load and cache LabelEncoders and Scalers."""
    if 'preprocessors' not in _loaded_objects:
        preprocessors = {}
        for key, filepath in PICKLES.items():
            if os.path.exists(filepath):
                preprocessors[key] = joblib.load(filepath)
            else:
                raise FileNotFoundError(f"Pickle file not found: {filepath}")
        _loaded_objects['preprocessors'] = preprocessors
    return _loaded_objects['preprocessors']

def load_ml_model(model_name):
    """Load and cache a specific Keras model."""
    cache_key = f"model_{model_name}"
    if cache_key not in _loaded_objects:
        model_path = MODELS.get(model_name)
        if not model_path or not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found for: {model_name}")
        # Load the model
        model = tf.keras.models.load_model(model_path)
        _loaded_objects[cache_key] = model
    return _loaded_objects[cache_key]

def safe_label_encode(encoder, value):
    """Safely encode categorical values, reverting to default class 0 if unseen."""
    try:
        # Check if value is in classes
        if value in encoder.classes_:
            return int(encoder.transform([value])[0])
        else:
            # Fallback to the first class or a default behavior
            return 0
    except Exception:
        return 0

def preprocess_inputs(data_dict):
    """
    Preprocess raw input dict into standardized scaled features ready for prediction.
    Features:
    [
        'utilizationtype', 'state', 'labelercode', 'productcode',
        'packagesize', 'year', 'quarter', 'suppressionused',
        'productname', 'unitsreimbursed', 'numberofprescriptions',
        'medicaidamountreimbursed', 'nonmedicaidamountreimbursed', 'ndc'
    ]
    """
    preprocessors = load_preprocessor_pickles()
    
    # Extract categorical keys and label encode them
    utilization_type = safe_label_encode(preprocessors['le_utilizationtype'], data_dict.get('utilizationtype', ''))
    state = safe_label_encode(preprocessors['le_state'], data_dict.get('state', ''))
    product_name = safe_label_encode(preprocessors['le_productname'], data_dict.get('productname', ''))
    
    # Process boolean suppression used
    suppression_used = 1 if str(data_dict.get('suppressionused', '')).lower() in ['true', '1', 'yes'] else 0
    
    # Convert numerical keys with default fallbacks
    try:
        labeler_code = int(data_dict.get('labelercode', 0))
    except ValueError:
        labeler_code = 0

    try:
        product_code = int(data_dict.get('productcode', 0))
    except ValueError:
        product_code = 0

    try:
        package_size = int(data_dict.get('packagesize', 0))
    except ValueError:
        package_size = 0

    try:
        year = int(data_dict.get('year', 2017))
    except ValueError:
        year = 2017

    try:
        quarter = int(data_dict.get('quarter', 2))
    except ValueError:
        quarter = 2

    try:
        units_reimbursed = float(data_dict.get('unitsreimbursed', 0.0))
    except ValueError:
        units_reimbursed = 0.0

    try:
        num_prescriptions = float(data_dict.get('numberofprescriptions', 0.0))
    except ValueError:
        num_prescriptions = 0.0

    try:
        medicaid_reimbursed = float(data_dict.get('medicaidamountreimbursed', 0.0))
    except ValueError:
        medicaid_reimbursed = 0.0

    try:
        non_medicaid_reimbursed = float(data_dict.get('nonmedicaidamountreimbursed', 0.0))
    except ValueError:
        non_medicaid_reimbursed = 0.0

    try:
        ndc = int(data_dict.get('ndc', 0))
    except ValueError:
        ndc = 0

    # Build the 14-dimensional feature vector
    raw_features = np.array([[
        utilization_type,
        state,
        labeler_code,
        product_code,
        package_size,
        year,
        quarter,
        suppression_used,
        product_name,
        units_reimbursed,
        num_prescriptions,
        medicaid_reimbursed,
        non_medicaid_reimbursed,
        ndc
    ]], dtype=np.float32)

    # Standardize the features using the scaler_X
    scaler_X = preprocessors['scaler_X']
    scaled_features = scaler_X.transform(raw_features)
    
    return scaled_features

def predict_cost(model_name, scaled_features):
    """Predict and de-scale the cost."""
    model = load_ml_model(model_name)
    preprocessors = load_preprocessor_pickles()
    scaler_y = preprocessors['scaler_y']
    
    # GRU and Auto-GRU branches reshape inputs to 3D: (samples, time_steps, features) -> (1, 14, 1)
    if model_name in ['gru', 'auto_gru']:
        # The GRU models expect 3D inputs. Let's inspect the shapes required
        # GRU expects input of shape (batch, 14, 1). Auto-GRU expects two inputs:
        # AE branch: (batch, 14) and GRU branch: (batch, 14, 1)
        # Let's handle these configurations
        scaled_3d = np.reshape(scaled_features, (scaled_features.shape[0], 14, 1))
        
        if model_name == 'gru':
            pred_scaled = model.predict(scaled_3d, verbose=0)
        else: # auto_gru
            # Auto-GRU takes a list/tuple of inputs: [AE_input, GRU_input] -> [scaled_features, scaled_3d]
            pred_scaled = model.predict([scaled_features, scaled_3d], verbose=0)
    elif model_name == 'gr_net':
        # GR-Net is a hybrid GoogLeNet + ResNet and takes a single 2D inputs of (batch, 14)
        pred_scaled = model.predict(scaled_features, verbose=0)
    else:
        # Standard models: resnet, googlenet, autoencoder
        pred_scaled = model.predict(scaled_features, verbose=0)
        
    # Scale back to original dollars
    predicted_val = scaler_y.inverse_transform(pred_scaled)
    # Ensure predicted cost is positive or reasonable
    return max(0.0, float(predicted_val[0][0]))
