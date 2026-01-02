import pandas as pd
import numpy as np
import pickle
from datetime import datetime
import json


class IrrigationPredictor:
    """
    Two-phase irrigation prediction system.
    Phase 1: Predict whether to irrigate
    Phase 2: If yes, predict how much water volume
    """
    
    def __init__(self):
        self.phase1_model = None
        self.phase2_model = None
        self.feature_cols_p1 = None
        self.feature_cols_p2 = None
        
    def save_models(self, phase1_model, phase2_model, 
                   feature_cols_p1, feature_cols_p2,
                   filename_p1='model_phase1.pkl',
                   filename_p2='model_phase2.pkl'):
        """Save trained models to disk."""
        print("Saving models...")
        
        # Save Phase 1
        model_data_p1 = {
            'model': phase1_model,
            'features': feature_cols_p1
        }
        with open(filename_p1, 'wb') as f:
            pickle.dump(model_data_p1, f)
        print(f"✓ Phase 1 model saved to: {filename_p1}")
        
        # Save Phase 2
        model_data_p2 = {
            'model': phase2_model,
            'features': feature_cols_p2
        }
        with open(filename_p2, 'wb') as f:
            pickle.dump(model_data_p2, f)
        print(f"✓ Phase 2 model saved to: {filename_p2}")
    
    def load_models(self, filename_p1='model_phase1.pkl',
                   filename_p2='model_phase2.pkl'):
        """Load trained models from disk."""
        print("Loading models...")
        
        # Load Phase 1
        with open(filename_p1, 'rb') as f:
            model_data_p1 = pickle.load(f)
        self.phase1_model = model_data_p1['model']
        self.feature_cols_p1 = model_data_p1['features']
        print(f"✓ Phase 1 model loaded from: {filename_p1}")
        print(f"  Features: {self.feature_cols_p1}")
        
        # Load Phase 2
        with open(filename_p2, 'rb') as f:
            model_data_p2 = pickle.load(f)
        self.phase2_model = model_data_p2['model']
        self.feature_cols_p2 = model_data_p2['features']
        print(f"✓ Phase 2 model loaded from: {filename_p2}")
        print(f"  Features: {self.feature_cols_p2}")
    
    def prepare_features(self, sensor_data, historical_data=None):
        """
        Prepare features from raw sensor input.
        
        Parameters:
        -----------
        sensor_data : dict
            Current sensor readings, e.g.:
            {
                'soil_moisture': 68.5,
                'temperature': 28.3,
                'humidity': 55.2,
                'timestamp': '2024-08-15 14:30:00'
            }
        
        historical_data : pd.DataFrame (optional)
            Recent historical data for calculating rolling features
        
        Returns:
        --------
        dict : Features ready for prediction
        """
        features = {}
        
        # Direct sensor readings
        features['soil_moisture'] = sensor_data['soil_moisture']
        features['temperature'] = sensor_data['temperature']
        features['humidity'] = sensor_data['humidity']
        
        # Time-based features
        if 'timestamp' in sensor_data:
            if isinstance(sensor_data['timestamp'], str):
                timestamp = pd.to_datetime(sensor_data['timestamp'])
            else:
                timestamp = sensor_data['timestamp']
            features['hour'] = timestamp.hour
        else:
            features['hour'] = datetime.now().hour
        
        # Derived features
        features['temp_humidity_interaction'] = (
            features['temperature'] * (100 - features['humidity']) / 100
        )
        
        # Rolling/trend features (use historical data if available)
        if historical_data is not None and len(historical_data) > 0:
            # Get last 3 and 6 hours of moisture data
            recent_moisture = list(historical_data['soil_moisture'].tail(3))
            recent_moisture.append(sensor_data['soil_moisture'])
            
            features['moisture_rolling_3h'] = np.mean(recent_moisture[-3:])
            
            # Moisture change
            if len(recent_moisture) >= 2:
                features['moisture_change_1h'] = recent_moisture[-1] - recent_moisture[-2]
            else:
                features['moisture_change_1h'] = 0
        else:
            # Fallback if no historical data
            features['moisture_rolling_3h'] = sensor_data['soil_moisture']
            features['moisture_change_1h'] = 0
        
        return features
    
    def predict(self, sensor_data, historical_data=None):
        """
        Make irrigation prediction from sensor data.
        
        Parameters:
        -----------
        sensor_data : dict
            Current sensor readings
        
        historical_data : pd.DataFrame (optional)
            Recent historical data for trend calculations
        
        Returns:
        --------
        dict : Prediction results
        """
        if self.phase1_model is None or self.phase2_model is None:
            raise ValueError("Models not loaded! Call load_models() first.")
        
        # Prepare features
        features = self.prepare_features(sensor_data, historical_data)
        
        # Phase 1: Predict whether to irrigate
        X_p1 = np.array([[features[col] for col in self.feature_cols_p1]])
        
        irrigate_proba = self.phase1_model.predict_proba(X_p1)[0]
        irrigate_prediction = self.phase1_model.predict(X_p1)[0]
        
        result = {
            'irrigate': bool(irrigate_prediction),
            'irrigate_probability': float(irrigate_proba[1]),
            'confidence': float(max(irrigate_proba)),
            'volume': 0,
            'features_used': features
        }
        
        # Phase 2: If irrigation recommended, predict volume
        if irrigate_prediction == 1:
            X_p2 = np.array([[features[col] for col in self.feature_cols_p2]])
            volume_prediction = self.phase2_model.predict(X_p2)[0]
            result['volume'] = float(np.round(volume_prediction, 2))
        
        return result
    
    def predict_batch(self, sensor_data_list, historical_data=None):
        """
        Make predictions for multiple sensor readings.
        
        Parameters:
        -----------
        sensor_data_list : list of dict
            List of sensor readings
        
        Returns:
        --------
        list of dict : Prediction results for each input
        """
        results = []
        for sensor_data in sensor_data_list:
            result = self.predict(sensor_data, historical_data)
            results.append(result)
        return results


def example_single_prediction():
    """Example: Single sensor reading prediction."""
    print("="*70)
    print("EXAMPLE 1: SINGLE SENSOR READING PREDICTION")
    print("="*70)
    
    # Initialize predictor
    predictor = IrrigationPredictor()
    
    # Load trained models
    predictor.load_models()
    
    # Simulate current sensor reading
    current_sensor_data = {
        'soil_moisture': 62.5,      # Low moisture
        'temperature': 32.1,         # Hot
        'humidity': 45.3,            # Low humidity
        'timestamp': '2024-08-15 07:30:00'  # Morning
    }
    
    print(f"\n📊 Input Sensor Data:")
    print(f"  Soil Moisture: {current_sensor_data['soil_moisture']}%")
    print(f"  Temperature:   {current_sensor_data['temperature']}°C")
    print(f"  Humidity:      {current_sensor_data['humidity']}%")
    print(f"  Time:          {current_sensor_data['timestamp']}")
    
    # Make prediction
    prediction = predictor.predict(current_sensor_data)
    
    print(f"\n🎯 Prediction Results:")
    print(f"  Irrigate:     {'YES ✓' if prediction['irrigate'] else 'NO ✗'}")
    print(f"  Probability:  {prediction['irrigate_probability']*100:.1f}%")
    print(f"  Confidence:   {prediction['confidence']*100:.1f}%")
    if prediction['irrigate']:
        print(f"  Volume:       {prediction['volume']:.1f} liters")
    
    return prediction


def example_batch_prediction():
    """Example: Batch prediction for multiple readings."""
    print("\n" + "="*70)
    print("EXAMPLE 2: BATCH PREDICTION (Multiple Readings)")
    print("="*70)
    
    predictor = IrrigationPredictor()
    predictor.load_models()
    
    # Simulate multiple sensor readings
    sensor_readings = [
        {
            'soil_moisture': 78.2,
            'temperature': 26.5,
            'humidity': 65.0,
            'timestamp': '2024-08-15 08:00:00'
        },
        {
            'soil_moisture': 64.1,
            'temperature': 31.8,
            'humidity': 48.5,
            'timestamp': '2024-08-15 17:30:00'
        },
        {
            'soil_moisture': 59.3,
            'temperature': 35.2,
            'humidity': 42.1,
            'timestamp': '2024-08-15 18:00:00'
        }
    ]
    
    # Batch prediction
    predictions = predictor.predict_batch(sensor_readings)
    
    print(f"\n📊 Batch Predictions ({len(predictions)} readings):\n")
    
    for i, (reading, pred) in enumerate(zip(sensor_readings, predictions), 1):
        print(f"Reading #{i}: {reading['timestamp']}")
        print(f"  Moisture={reading['soil_moisture']:.1f}%, Temp={reading['temperature']:.1f}°C, Humidity={reading['humidity']:.1f}%")
        print(f"  → {'IRRIGATE' if pred['irrigate'] else 'NO IRRIGATION'} "
              f"(P={pred['irrigate_probability']*100:.1f}%)", end="")
        if pred['irrigate']:
            print(f", Volume={pred['volume']:.1f}L")
        else:
            print()
        print()
    
    return predictions


def example_api_style():
    """Example: API-style JSON input/output."""
    print("\n" + "="*70)
    print("EXAMPLE 3: API-STYLE JSON INPUT/OUTPUT")
    print("="*70)
    
    predictor = IrrigationPredictor()
    predictor.load_models()
    
    # Simulate API request (JSON)
    api_request = {
        "sensor_data": {
            "soil_moisture": 61.8,
            "temperature": 33.5,
            "humidity": 44.2,
            "timestamp": "2024-08-15 06:15:00"
        }
    }
    
    print("\n📥 API Request (JSON):")
    print(json.dumps(api_request, indent=2))
    
    # Make prediction
    prediction = predictor.predict(api_request['sensor_data'])
    
    # Format as API response
    api_response = {
        "status": "success",
        "prediction": {
            "irrigate": prediction['irrigate'],
            "irrigate_probability": round(prediction['irrigate_probability'], 4),
            "recommended_volume_liters": prediction['volume'] if prediction['irrigate'] else 0,
            "confidence": round(prediction['confidence'], 4)
        },
        "timestamp": datetime.now().isoformat()
    }
    
    print("\n📤 API Response (JSON):")
    print(json.dumps(api_response, indent=2))
    
    return api_response


def save_trained_models_from_training():
    """
    Helper function to save models after training.
    Run this after train_two_phase_system.py completes.
    """
    print("="*70)
    print("SAVING TRAINED MODELS FOR INFERENCE")
    print("="*70)
    
    # This would normally be called from the training script
    # For demonstration, we'll show the pattern
    
    print("\nTo save models from training, add this to train_two_phase_system.py:")
    print("""
    # At the end of main() function:
    from predict_irrigation import IrrigationPredictor
    
    predictor = IrrigationPredictor()
    predictor.save_models(
        phase1_model=phase1_results[best_p1]['model'],
        phase2_model=phase2_results['model'],
        feature_cols_p1=['soil_moisture', 'temperature', 'humidity', 
                        'hour', 'moisture_rolling_3h', 'moisture_change_1h',
                        'temp_humidity_interaction'],
        feature_cols_p2=['soil_moisture', 'temperature', 'humidity',
                        'temp_humidity_interaction']
    )
    """)


def main():
    """Run single prediction example."""
    print("\n" + "="*70)
    print("IRRIGATION PREDICTION SYSTEM - INFERENCE")
    print("="*70)
    
    try:
        # Example: Single prediction
        example_single_prediction()
        
        print("\n" + "="*70)
        print("✓ Prediction completed successfully!")
        print("="*70)
        
    except FileNotFoundError:
        print("\n❌ ERROR: Model files not found!")
        print("\nPlease run the training script first:")
        print("  python train_two_phase_system.py")
        print("\nThis will generate the required model files:")
        print("  - model_phase1.pkl")
        print("  - model_phase2.pkl")


if __name__ == "__main__":
    main()
