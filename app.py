"""
Flask API server for Asteroid Hazard Classification
"""

from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
import pandas as pd
from flask_cors import CORS
import os

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend communication

# Global variables for model components
model = None
scaler = None
feature_names = None

def load_model():
    """Load the trained model and scaler"""
    global model, scaler, feature_names
    
    try:
        model = joblib.load('asteroid_model.pkl')
        scaler = joblib.load('asteroid_scaler.pkl')
        feature_names = joblib.load('asteroid_features.pkl')
        print("Model loaded successfully!")
        return True
    except Exception as e:
        print(f"Error loading model: {e}")
        return False

def preprocess_input(data):
    """Preprocess input data for prediction"""
    try:
        # Create a DataFrame with the input data
        df = pd.DataFrame([data])
        
        # Ensure all required features are present
        for feature in feature_names:
            if feature not in df.columns:
                df[feature] = 0  # Default value for missing features
        
        # Select only the features used in training
        df_features = df[feature_names]
        
        # Handle any missing values
        df_features = df_features.fillna(df_features.median())
        
        # Scale the features
        df_scaled = scaler.transform(df_features)
        
        return df_scaled
    except Exception as e:
        print(f"Error preprocessing input: {e}")
        return None

@app.route('/')
def index():
    """Serve the main HTML page"""
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    """API endpoint for asteroid hazard prediction"""
    try:
        # Get input data from request
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Preprocess the input
        processed_data = preprocess_input(data)
        
        if processed_data is None:
            return jsonify({'error': 'Error preprocessing input data'}), 400
        
        # Make prediction
        prediction = model.predict(processed_data)[0]
        prediction_proba = model.predict_proba(processed_data)[0]
        
        # Get confidence scores
        confidence = max(prediction_proba) * 100
        
        # Prepare response
        result = {
            'prediction': bool(prediction),
            'prediction_text': 'Hazardous' if prediction else 'Non-Hazardous',
            'confidence': round(confidence, 2),
            'hazardous_probability': round(prediction_proba[1] * 100, 2),
            'non_hazardous_probability': round(prediction_proba[0] * 100, 2)
        }
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

@app.route('/api/features', methods=['GET'])
def get_features():
    """API endpoint to get required features"""
    try:
        return jsonify({
            'features': feature_names,
            'feature_descriptions': {
                'Epoch Date Close Approach': 'Epoch date of close approach (timestamp)',
                'Relative Velocity km per sec': 'Relative velocity in km/s',
                'Relative Velocity km per hr': 'Relative velocity in km/hr',
                'Miles per hour': 'Velocity in miles per hour',
                'Miss Dist.(Astronomical)': 'Miss distance in astronomical units',
                'Miss Dist.(lunar)': 'Miss distance in lunar distances',
                'Miss Dist.(kilometers)': 'Miss distance in kilometers',
                'Miss Dist.(miles)': 'Miss distance in miles',
                'Jupiter Tisserand Invariant': 'Jupiter Tisserand invariant',
                'Epoch Osculation': 'Epoch of osculation',
                'Semi Major Axis': 'Semi-major axis in AU',
                'Asc Node Longitude': 'Ascending node longitude',
                'Perihelion Arg': 'Argument of perihelion',
                'Aphelion Dist': 'Aphelion distance in AU',
                'Perihelion Time': 'Time of perihelion passage',
                'Mean Anomaly': 'Mean anomaly',
                'Mean Motion': 'Mean motion in degrees/day',
                'approach_year': 'Year of approach',
                'approach_month': 'Month of approach',
                'approach_day': 'Day of approach',
                'Orbital Period': 'Orbital period in days',
                'Orbit Uncertainity': 'Orbit uncertainty',
                'log_miss_distance': 'Log of miss distance',
                'log_velocity': 'Log of velocity',
                'log_semi_major': 'Log of semi-major axis'
            }
        })
    except Exception as e:
        return jsonify({'error': f'Failed to get features: {str(e)}'}), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'features_count': len(feature_names) if feature_names else 0
    })

# Load model on module import
if load_model():
    print("Model loaded successfully on startup!")
else:
    print("Failed to load model. Please check if model files exist.")

if __name__ == '__main__':
    print("Starting Flask server...")
    app.run(debug=True, host='0.0.0.0', port=5000)
