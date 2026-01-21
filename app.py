from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import pickle
import os

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

MODEL_PATH = 'diabetes_model.pkl'
SCALER_PATH = 'diabetes_scaler.pkl'

# Train and save model
def train_and_save_model():
    # Training data with 4 features: Age, BMI, Glucose, BloodPressure
    X_train = np.array([
        [25, 22.5, 85, 72],
        [30, 27.8, 90, 75],
        [35, 30.2, 110, 78],
        [40, 32.0, 130, 80],
        [45, 29.5, 120, 82],
        [28, 24.0, 88, 70],
        [50, 34.5, 140, 85],
        [33, 26.1, 95, 76],
        [60, 36.0, 150, 88],
        [38, 28.0, 105, 79],
        [42, 31.5, 125, 81],
        [55, 35.0, 145, 86],
        [29, 23.5, 87, 71],
        [48, 33.0, 135, 84],
        [36, 29.0, 115, 77],
        [52, 34.0, 142, 85],
        [31, 25.5, 92, 74],
        [44, 30.8, 128, 83],
        [58, 35.5, 148, 87],
        [34, 27.0, 98, 75]
    ])
    
    y_train = np.array([0, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0])
    
    # Create and fit scaler
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    
    # Create and train model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_scaled, y_train)
    
    # Save model and scaler
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)
    
    with open(SCALER_PATH, 'wb') as f:
        pickle.dump(scaler, f)
    
    print("Model and scaler saved successfully!")
    return model, scaler

# Load model and scaler
def load_model():
    try:
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
        
        with open(SCALER_PATH, 'rb') as f:
            scaler = pickle.load(f)
        
        print("Model and scaler loaded successfully!")
        return model, scaler
    except FileNotFoundError:
        print("Model files not found. Training new model...")
        return train_and_save_model()

# Initialize model
model, scaler = load_model()

@app.route('/')
def home():
    return '''
    <h1>Diabetes Prediction API</h1>
    <p>Use POST /predict endpoint with JSON data</p>
    <h3>Example Request:</h3>
    <pre>
    {
        "age": 35,
        "bmi": 30.2,
        "glucose": 110,
        "blood_pressure": 78
    }
    </pre>
    <h3>Response:</h3>
    <pre>
    {
        "prediction": 1,
        "probability": 0.85,
        "result": "Diabetic"
    }
    </pre>
    '''

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        
        # Validate required fields
        required_fields = ['age', 'bmi', 'glucose', 'blood_pressure']
        
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing field: {field}'}), 400
        
        # Extract features in the correct order: Age, BMI, Glucose, BloodPressure
        features = np.array([[
            data['age'],
            data['bmi'],
            data['glucose'],
            data['blood_pressure']
        ]])
        
        # Scale features
        features_scaled = scaler.transform(features)
        
        # Make prediction
        prediction = model.predict(features_scaled)[0]
        probability = model.predict_proba(features_scaled)[0][1]
        
        return jsonify({
            'prediction': int(prediction),
            'probability': float(probability),
            'result': 'Diabetic' if prediction == 1 else 'Not Diabetic'
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/retrain', methods=['POST'])
def retrain():
    """Endpoint to retrain the model"""
    global model, scaler
    try:
        model, scaler = train_and_save_model()
        return jsonify({'message': 'Model retrained successfully!'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'healthy', 'model': 'loaded'})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)