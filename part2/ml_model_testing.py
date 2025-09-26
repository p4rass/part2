"""
Comprehensive Testing Suite for ML Model (Part 2)
Smart India Hackathon 2025 - Team Matthews
"""

import unittest
import json
import time
import os
import sys
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List
import random

# Import the model module (adjust path as needed)
# from ml_model_prototype import BusETAPredictor, predict_eta

class TestMLModel(unittest.TestCase):
    """Unit tests for the ML model components"""
    
    @classmethod
    def setUpClass(cls):
        """Set up test fixtures"""
        # Import here to avoid circular imports
        from ml_model_prototype import BusETAPredictor
        cls.predictor = BusETAPredictor()
        
    def test_synthetic_data_generation(self):
        """Test synthetic data generation"""
        data = self.predictor.generate_synthetic_data(n_samples=100)
        
        # Check data shape
        self.assertEqual(len(data), 100)
        self.assertEqual(len(data.columns), 9)  # 8 features + 1 target
        
        # Check data types
        self.assertTrue(all(data['distance_km'] > 0))
        self.assertTrue(all(data['time_of_day'].between(0, 23)))
        self.assertTrue(all(data['day_of_week'].between(0, 6)))
        self.assertTrue(all(data['is_peak_hour'].isin([0, 1])))
        
        # Check ETA is reasonable (between 2 minutes and 2 hours)
        self.assertTrue(all(data['eta_seconds'].between(120, 7200)))
        
    def test_sequence_preparation(self):
        """Test LSTM sequence preparation"""
        data = self.predictor.generate_synthetic_data(n_samples=50)
        X, y = self.predictor.prepare_sequences(data, seq_length=10)
        
        # Check shapes
        self.assertEqual(X.shape[0], 40)  # 50 - 10
        self.assertEqual(X.shape[1], 10)   # sequence length
        self.assertEqual(X.shape[2], 8)    # number of features
        self.assertEqual(y.shape[0], 40)
        
    def test_model_building(self):
        """Test model architecture creation"""
        self.predictor.build_model(input_shape=(10, 8))
        self.assertIsNotNone(self.predictor.model)
        
    def test_prediction_output_format(self):
        """Test prediction output structure"""
        result = self.predictor.predict_eta(
            origin="Test Origin",
            destination="Test Destination"
        )
        
        # Check all required fields are present
        required_fields = [
            'eta_seconds', 'eta_minutes', 'confidence',
            'origin', 'destination', 'distance_km',
            'predicted_at', 'factors'
        ]
        
        for field in required_fields:
            self.assertIn(field, result)
        
        # Check data types
        self.assertIsInstance(result['eta_seconds'], int)
        self.assertIsInstance(result['eta_minutes'], float)
        self.assertIsInstance(result['confidence'], float)
        self.assertIsInstance(result['factors'], dict)
        
        # Check confidence is between 0 and 1
        self.assertTrue(0 <= result['confidence'] <= 1)
        
    def test_prediction_with_conditions(self):
        """Test prediction with specific conditions"""
        conditions = {
            'distance_km': 10,
            'weather_code': 0,
            'traffic_density': 0.5,
            'num_stops': 8
        }
        
        result = self.predictor.predict_eta(
            origin="A",
            destination="B",
            current_conditions=conditions
        )
        
        # Check that distance matches input
        self.assertEqual(result['distance_km'], 10)
        
        # Check ETA is reasonable for 10km
        # Should be between 10-45 minutes typically
        self.assertTrue(600 <= result['eta_seconds'] <= 2700)
        
    def test_save_load_model(self):
        """Test model persistence"""
        # Create test directory
        test_dir = "test_models"
        os.makedirs(test_dir, exist_ok=True)
        
        # Save model
        self.predictor.save_model(save_dir=test_dir)
        
        # Check files exist
        self.assertTrue(os.path.exists(os.path.join(test_dir, 'model_info.json')))
        
        # Load model
        new_predictor = self.predictor.__class__()
        new_predictor.load_model(load_dir=test_dir)
        
        # Clean up
        import shutil
        shutil.rmtree(test_dir)

class TestIntegration(unittest.TestCase):
    """Integration tests for the ML model"""
    
    def test_wrapper_function(self):
        """Test the wrapper function for API integration"""
        from ml_model_prototype import predict_eta
        
        result = predict_eta("Start", "End")
        
        self.assertIsInstance(result, dict)
        self.assertIn('eta_seconds', result)
        self.assertIn('eta_minutes', result)
        
    def test_multiple_predictions(self):
        """Test multiple consecutive predictions"""
        from ml_model_prototype import predict_eta
        
        routes = [
            ("BITS Pilani", "Pilani Bus Stand"),
            ("Railway Station", "City Center"),
            ("Airport", "University")
        ]
        
        results = []
        for origin, dest in routes:
            result = predict_eta(origin, dest)
            results.append(result)
            
            # Check each prediction
            self.assertIsInstance(result['eta_seconds'], int)
            self.assertTrue(result['eta_seconds'] > 0)
        
        # Ensure all predictions are different (due to randomization)
        eta_values = [r['eta_seconds'] for r in results]
        self.assertTrue(len(set(eta_values)) > 1)

class TestPerformance(unittest.TestCase):
    """Performance tests for the ML model"""
    
    def test_prediction_speed(self):
        """Test prediction latency"""
        from ml_model_prototype import predict_eta
        
        # Warm up
        predict_eta("A", "B")
        
        # Measure time for 10 predictions
        start_time = time.time()
        for _ in range(10):
            predict_eta("Origin", "Destination")
        end_time = time.time()
        
        avg_time = (end_time - start_time) / 10
        
        # Should be fast (under 100ms per prediction for prototype)
        self.assertLess(avg_time, 0.1)
        
        print(f"Average prediction time: {avg_time*1000:.2f}ms")
        
    def test_memory_usage(self):
        """Test memory efficiency"""
        from ml_model_prototype import BusETAPredictor
        import tracemalloc
        
        tracemalloc.start()
        
        # Create predictor and make predictions
        predictor = BusETAPredictor()
        for _ in range(100):
            predictor.predict_eta("A", "B")
        
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        
        # Check memory usage is reasonable (under 50MB for prototype)
        self.assertLess(peak / 1024 / 1024, 50)
        
        print(f"Peak memory usage: {peak / 1024 / 1024:.2f}MB")

class TestEdgeCases(unittest.TestCase):
    """Test edge cases and error handling"""
    
    def test_empty_inputs(self):
        """Test with empty strings"""
        from ml_model_prototype import predict_eta
        
        result = predict_eta("", "")
        self.assertIsInstance(result, dict)
        self.assertIn('eta_seconds', result)
        
    def test_special_characters(self):
        """Test with special characters in location names"""
        from ml_model_prototype import predict_eta
        
        result = predict_eta(
            "Location @123!",
            "Destination #$%"
        )
        self.assertIsInstance(result, dict)
        self.assertEqual(result['origin'], "Location @123!")
        
    def test_extreme_conditions(self):
        """Test with extreme weather/traffic conditions"""
        from ml_model_prototype import BusETAPredictor
        
        predictor = BusETAPredictor()
        
        # Extreme conditions
        conditions = {
            'distance_km': 50,  # Very long distance
            'weather_code': 2,   # Heavy rain
            'traffic_density': 1.0,  # Maximum traffic
            'num_stops': 30  # Many stops
        }
        
        result = predictor.predict_eta("A", "B", conditions)
        
        # ETA should still be reasonable (not infinite)
        self.assertLess(result['eta_seconds'], 10800)  # Under 3 hours
        self.assertGreater(result['eta_seconds'], 1800)  # Over 30 minutes
        
        # Confidence should be lower
        self.assertLess(result['confidence'], 0.8)

def run_integration_test_with_backend():
    """
    Integration test with Backend (Part 1)
    Run this after backend is set up
    """
    import requests
    
    print("\n=== Testing Integration with Backend ===")
    
    # Test endpoint
    backend_url = "http://localhost:8000/predict_eta"
    
    test_cases = [
        {
            "origin": "BITS Pilani Main Gate",
            "destination": "Pilani Bus Stand",
            "vehicle_type": "bus"
        },
        {
            "origin": "Railway Station",
            "destination": "City Center",
            "vehicle_type": "bus",
            "conditions": {
                "distance_km": 12,
                "weather_code": 1,
                "traffic_density": 0.6
            }
        }
    ]
    
    for i, test_data in enumerate(test_cases, 1):
        try:
            response = requests.post(backend_url, json=test_data)
            if response.status_code == 200:
                result = response.json()
                print(f"\nTest Case {i}: ✓ Success")
                print(f"  Route: {test_data['origin']} -> {test_data['destination']}")
                print(f"  Model ETA: {result.get('model_eta_minutes', 'N/A')} minutes")
                print(f"  Confidence: {result.get('confidence', 'N/A')}")
            else:
                print(f"\nTest Case {i}: ✗ Failed")
                print(f"  Status Code: {response.status_code}")
                print(f"  Error: {response.text}")
        except requests.exceptions.ConnectionError:
            print(f"\nTest Case {i}: ⚠ Backend not running")
            print("  Please ensure the FastAPI server is running on port 8000")
            break
        except Exception as e:
            print(f"\nTest Case {i}: ✗ Error - {str(e)}")

def generate_test_report():
    """Generate a comprehensive test report"""
    print("\n" + "="*60)
    print("ML MODEL TEST REPORT - TEAM MATTHEWS")
    print("="*60)
    
    # Run all test suites
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add all test cases
    suite.addTests(loader.loadTestsFromTestCase(TestMLModel))
    suite.addTests(loader.loadTestsFromTestCase(TestIntegration))
    suite.addTests(loader.loadTestsFromTestCase(TestPerformance))
    suite.addTests(loader.loadTestsFromTestCase(TestEdgeCases))
    
    # Run tests with detailed output
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Generate summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    print(f"Total Tests Run: {result.testsRun}")
    print(f"Successful: {result.testsRun - len(result.failures) - len(