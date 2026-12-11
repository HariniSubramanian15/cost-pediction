import os
import sqlite3
import numpy as np
from flask import Flask, render_template, request, jsonify, redirect, url_for, session, flash
from werkzeug.security import generate_password_hash, check_password_hash

import config
from utils import load_preprocessor_pickles, preprocess_inputs, predict_cost

app = Flask(__name__)
app.secret_key = config.SECRET_KEY

# Database Helper Functions
def get_db_connection():
    conn = sqlite3.connect(config.DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db_connection()
    conn.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()

# Initialize Database
init_db()

# --- Page Routes ---

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
        
    if request.method == 'POST':
        # Retrieve form data
        username = request.form.get('username', '').strip()
        email = request.form.get('email', '').strip()
        password = request.form.get('password', '')
        
        if not username or not email or not password:
            flash('All fields are required.', 'danger')
            return render_template('signup.html')
            
        hashed_password = generate_password_hash(password)
        
        conn = get_db_connection()
        try:
            conn.execute(
                'INSERT INTO users (username, email, password) VALUES (?, ?, ?)',
                (username, email, hashed_password)
            )
            conn.commit()
            flash('Signup successful! Please log in.', 'success')
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash('Username or Email already exists.', 'danger')
        finally:
            conn.close()
            
    return render_template('signup.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
        
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        
        if not username or not password:
            flash('Please enter both username and password.', 'danger')
            return render_template('login.html')
            
        conn = get_db_connection()
        user = conn.execute('SELECT * FROM users WHERE username = ?', (username,)).fetchone()
        conn.close()
        
        if user and check_password_hash(user['password'], password):
            session['user_id'] = user['id']
            session['username'] = user['username']
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password.', 'danger')
            
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('index'))

@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session:
        flash('Please login to access the dashboard.', 'warning')
        return redirect(url_for('login'))
    return render_template('dashboard.html')

# --- API Endpoints ---

@app.route('/api/metadata', methods=['GET'])
def get_metadata():
    """Retrieve metadata such as unique States, Utilization Types, and Product Names for UI autocomplete/dropdowns."""
    try:
        preprocessors = load_preprocessor_pickles()
        states = sorted(list(preprocessors['le_state'].classes_))
        utilization_types = sorted(list(preprocessors['le_utilizationtype'].classes_))
        # Limit product names response size but provide enough options
        product_names = sorted(list(preprocessors['le_productname'].classes_))
        
        return jsonify({
            'states': states,
            'utilization_types': utilization_types,
            'product_names_sample': product_names[:300],  # send first 300 to keep it lightweight
            'all_product_names_count': len(product_names)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/search-products', methods=['GET'])
def search_products():
    """Endpoint for typeahead product search."""
    query = request.args.get('q', '').strip().upper()
    if not query:
        return jsonify([])
    try:
        preprocessors = load_preprocessor_pickles()
        product_names = preprocessors['le_productname'].classes_
        # Filter matching elements
        matches = [p for p in product_names if query in str(p).upper()]
        return jsonify(matches[:20]) # Limit to top 20 matches
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict', methods=['POST'])
def predict():
    """API endpoint to run model prediction."""
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401
        
    data = request.get_json()
    if not data:
        return jsonify({'error': 'No input data provided'}), 400
        
    model_name = data.get('model', 'resnet')
    if model_name not in config.MODELS:
        return jsonify({'error': f"Invalid model selection: {model_name}"}), 400
        
    try:
        scaled_features = preprocess_inputs(data)
        predicted_cost = predict_cost(model_name, scaled_features)
        
        return jsonify({
            'success': True,
            'model': model_name,
            'prediction': round(predicted_cost, 2),
            'formatted_prediction': f"${predicted_cost:,.2f}"
        })
    except Exception as e:
        return jsonify({'error': f"Prediction Error: {str(e)}"}), 500

@app.route('/api/dashboard-stats', methods=['GET'])
def dashboard_stats():
    """Endpoint exposing comparative model metrics (MSE, MAE, RMSE) and dummy stats for UI visualization."""
    metrics = {
        'resnet': {'mse': 0.000529, 'mae': 0.008709, 'rmse': 0.023000, 'time': 32.68, 'params': 22849},
        'googlenet': {'mse': 0.000722, 'mae': 0.008499, 'rmse': 0.026879, 'time': 30.51, 'params': 11009},
        'auto_gru': {'mse': 0.000897, 'mae': 0.009179, 'rmse': 0.029957, 'time': 38.26, 'params': 27441},
        'gr_net': {'mse': 0.001086, 'mae': 0.010354, 'rmse': 0.032956, 'time': 22.05, 'params': 18433},
        'autoencoder': {'mse': 0.002252, 'mae': 0.012200, 'rmse': 0.047451, 'time': 17.35, 'params': 6289},
        'gru': {'mse': 0.065782, 'mae': 0.012562, 'rmse': 0.256479, 'time': 41.18, 'params': 22817}
    }
    return jsonify(metrics)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
