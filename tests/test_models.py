"""
Unit tests for the models module
"""

import unittest
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from models import ModelTrainer
from data_preprocessing import DataPreprocessor
from feature_engineering import FeatureEngineer
from evaluation import ModelEvaluator

class TestModelTrainer(unittest.TestCase):
    """Test cases for ModelTrainer class"""
    
    def setUp(self):
        """Set up test data"""
        # Create synthetic data for testing
        X, y = make_classification(
            n_samples=1000,
            n_features=20,
            n_informative=15,
            n_redundant=5,
            n_classes=2,
            random_state=42
        )
        
        self.X = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(X.shape[1])])
        self.y = pd.Series(y)
        
        self.trainer = ModelTrainer()
    
    def test_model_training(self):
        """Test if all models can be trained successfully"""
        models, X_test, y_test = self.trainer.train_all_models(self.X, self.y, test_size=0.2)
        
        # Check if all expected models are trained
        expected_models = ['logistic_regression', 'decision_tree', 'random_forest', 'svm']
        for model_name in expected_models:
            self.assertIn(model_name, models)
            self.assertIsNotNone(models[model_name]['model'])
        
        # Check if test sets are returned
        self.assertEqual(len(X_test), int(0.2 * len(self.X)))
        self.assertEqual(len(y_test), int(0.2 * len(self.y)))
    
    def test_neural_network_training(self):
        """Test neural network training"""
        model, history = self.trainer.train_neural_network(self.X, self.y, test_size=0.2)
        
        self.assertIsNotNone(model)
        self.assertIsNotNone(history)
        self.assertIn('accuracy', history.history)
        self.assertIn('val_accuracy', history.history)
    
    def test_predictions(self):
        """Test model predictions"""
        models, X_test, y_test = self.trainer.train_all_models(self.X, self.y, test_size=0.2)
        
        for model_name, model_info in models.items():
            # Get appropriate feature selector
            selector_name = model_info['feature_selector']
            selector = self.trainer.feature_selectors[selector_name]
            X_test_selected = selector.transform(X_test)
            
            # Get predictions
            predictions = model_info['model'].predict(X_test_selected)
            
            # Check predictions shape and type
            self.assertEqual(len(predictions), len(y_test))
            self.assertTrue(all(pred in [0, 1] for pred in predictions))

class TestDataPreprocessor(unittest.TestCase):
    """Test cases for DataPreprocessor class"""
    
    def setUp(self):
        """Set up test data"""
        # Create sample data similar to the actual dataset
        self.test_data = pd.DataFrame({
            'Timestamp': ['2023-01-01 10:30:45', '2023-01-02 15:20:10'],
            'Age': [25, 30],
            'Gender': ['Male', 'Female'],
            'treatment': ['Yes', 'No'],
            'self_employed': ['Yes', None],
            'work_interfere': ['Sometimes', None],
            'comments': ['Good survey', None]
        })
        
        self.preprocessor = DataPreprocessor()
    
    def test_preprocessing(self):
        """Test data preprocessing"""
        processed_data = self.preprocessor.preprocess(self.test_data)
        
        # Check if comments column is dropped
        self.assertNotIn('comments', processed_data.columns)
        
        # Check if temporal features are extracted
        temporal_features = ['Year', 'Month', 'Day', 'Hour', 'Minute', 'Second']
        for feature in temporal_features:
            self.assertIn(feature, processed_data.columns)
        
        # Check if missing values are handled
        self.assertFalse(processed_data['self_employed'].isnull().any())
        self.assertFalse(processed_data['work_interfere'].isnull().any())
    
    def test_gender_encoding(self):
        """Test gender encoding"""
        processed_data = self.preprocessor.preprocess(self.test_data)
        
        # Check if gender is encoded to numeric
        self.assertTrue(processed_data['Gender'].dtype in [int, float])

class TestFeatureEngineer(unittest.TestCase):
    """Test cases for FeatureEngineer class"""
    
    def setUp(self):
        """Set up test data"""
        self.test_data = pd.DataFrame({
            'Age': [25, 30, 35],
            'Gender': [1, 0, 2],
            'treatment': ['Yes', 'No', 'Yes'],
            'self_employed': ['Yes', 'No', 'Yes'],
            'family_history': ['Yes', 'No', 'No'],
            'work_interfere': ['Sometimes', 'Never', 'Often'],
            'no_employees': ['1-5', '26-100', 'More than 1000'],
            'Country': ['United States', 'Canada', 'United Kingdom']
        })
        
        self.engineer = FeatureEngineer()
    
    def test_feature_creation(self):
        """Test feature creation"""
        X, y = self.engineer.create_features(self.test_data)
        
        # Check if features and target are separated
        self.assertIsInstance(X, pd.DataFrame)
        self.assertIsInstance(y, pd.Series)
        
        # Check if target is binary encoded
        self.assertTrue(all(val in [0, 1] for val in y))
        
        # Check if features are scaled
        self.assertAlmostEqual(X.mean().mean(), 0, places=10)

class TestModelEvaluator(unittest.TestCase):
    """Test cases for ModelEvaluator class"""
    
    def setUp(self):
        """Set up test data"""
        # Create synthetic predictions and actual values
        np.random.seed(42)
        self.y_test = np.random.choice([0, 1], size=100)
        self.y_pred = np.random.choice([0, 1], size=100)
        
        self.evaluator = ModelEvaluator()
    
    def test_metrics_calculation(self):
        """Test metrics calculation"""
        metrics = self.evaluator._calculate_metrics(self.y_test, self.y_pred, "Test Model")
        
        # Check if all required metrics are calculated
        required_metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'confusion_matrix']
        for metric in required_metrics:
            self.assertIn(metric, metrics)
        
        # Check if metrics are in valid range
        self.assertGreaterEqual(metrics['accuracy'], 0)
        self.assertLessEqual(metrics['accuracy'], 1)

if __name__ == '__main__':
    unittest.main()