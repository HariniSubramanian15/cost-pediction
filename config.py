import os

# Base directory for models and preprocess pickles
MODELS_DIR = r"C:\Users\Harini Subramanian\Downloads\pharmacy_cost-20261210T183020Z-1-001\pharmacy_cost\models"
# Model paths configuration
MODELS = {
    'resnet': os.path.join(MODELS_DIR, 'resnet.keras'),
    'googlenet': os.path.join(MODELS_DIR, 'googlenet.keras'),
    'auto_gru': os.path.join(MODELS_DIR, 'auto_gru.keras'),
    'gr_net': os.path.join(MODELS_DIR, 'gr_net.keras'),
    'autoencoder': os.path.join(MODELS_DIR, 'autoencoder.keras'),
    'gru': os.path.join(MODELS_DIR, 'gru.keras')
}

# Preprocessing pickle paths
PICKLES = {
    'le_utilizationtype': os.path.join(MODELS_DIR, 'le_utilizationtype.pkl'),
    'le_state': os.path.join(MODELS_DIR, 'le_state.pkl'),
    'le_productname': os.path.join(MODELS_DIR, 'le_productname.pkl'),
    'scaler_X': os.path.join(MODELS_DIR, 'scaler_X.pkl'),
    'scaler_y': os.path.join(MODELS_DIR, 'scaler_y.pkl')
}

# Flask Application Settings
SECRET_KEY = 'pharmacy_cost_prediction_secret_key_12345'
DATABASE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'users.db')
