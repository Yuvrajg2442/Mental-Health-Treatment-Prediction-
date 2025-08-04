"""
Models Module
Contains all machine learning models for mental health treatment prediction
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path

# Scikit-learn models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.feature_selection import SelectKBest, f_classif, RFE

# TensorFlow/Keras for neural networks
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping

class ModelTrainer:
    """Class to handle model training and management"""
    
    def __init__(self):
        self.models = {}
        self.feature_selectors = {}
        self.neural_network = None
        
    def train_all_models(self, X, y, test_size=0.2):
        """
        Train all traditional ML models
        
        Args:
            X (pd.DataFrame): Features
            y (pd.Series): Target
            test_size (float): Test set proportion
            
        Returns:
            tuple: (models_dict, X_test, y_test)
        """
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # Feature selection for different models
        self._setup_feature_selection(X_train, y_train)
        
        # Train Logistic Regression
        self.models['logistic_regression'] = self._train_logistic_regression(
            X_train, y_train
        )
        
        # Train Decision Tree
        self.models['decision_tree'] = self._train_decision_tree(
            X_train, y_train
        )
        
        # Train Random Forest
        self.models['random_forest'] = self._train_random_forest(
            X_train, y_train
        )
        
        # Train SVM
        self.models['svm'] = self._train_svm(
            X_train, y_train
        )
        
        return self.models, X_test, y_test
    
    def _setup_feature_selection(self, X_train, y_train):
        """Setup feature selection methods"""
        # SelectKBest for Logistic Regression
        self.feature_selectors['selectkbest'] = SelectKBest(
            score_func=f_classif, k=min(10, X_train.shape[1])
        )
        self.feature_selectors['selectkbest'].fit(X_train, y_train)
        
        # RFE for tree-based models
        estimator = DecisionTreeClassifier(random_state=42)
        self.feature_selectors['rfe'] = RFE(
            estimator, n_features_to_select=min(10, X_train.shape[1])
        )
        self.feature_selectors['rfe'].fit(X_train, y_train)
    
    def _train_logistic_regression(self, X_train, y_train):
        """Train Logistic Regression model"""
        # Apply feature selection
        X_train_selected = self.feature_selectors['selectkbest'].transform(X_train)
        
        # Train model
        model = LogisticRegression(random_state=42, max_iter=1000)
        model.fit(X_train_selected, y_train)
        
        return {
            'model': model,
            'feature_selector': 'selectkbest',
            'name': 'Logistic Regression'
        }
    
    def _train_decision_tree(self, X_train, y_train):
        """Train Decision Tree model with hyperparameter tuning"""
        # Apply feature selection
        X_train_selected = self.feature_selectors['rfe'].transform(X_train)
        
        # Hyperparameter tuning
        param_grid = {
            'max_depth': [5, 10, 15, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }
        
        dt = DecisionTreeClassifier(random_state=42)
        grid_search = GridSearchCV(
            dt, param_grid, cv=5, scoring='accuracy', n_jobs=-1
        )
        grid_search.fit(X_train_selected, y_train)
        
        return {
            'model': grid_search.best_estimator_,
            'feature_selector': 'rfe',
            'name': 'Decision Tree',
            'best_params': grid_search.best_params_
        }
    
    def _train_random_forest(self, X_train, y_train):
        """Train Random Forest model"""
        # Apply feature selection
        X_train_selected = self.feature_selectors['rfe'].transform(X_train)
        
        # Hyperparameter tuning
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [10, 15, None],
            'min_samples_split': [2, 5]
        }
        
        rf = RandomForestClassifier(random_state=42)
        grid_search = GridSearchCV(
            rf, param_grid, cv=3, scoring='accuracy', n_jobs=-1
        )
        grid_search.fit(X_train_selected, y_train)
        
        return {
            'model': grid_search.best_estimator_,
            'feature_selector': 'rfe',
            'name': 'Random Forest',
            'best_params': grid_search.best_params_
        }
    
    def _train_svm(self, X_train, y_train):
        """Train SVM model"""
        # Apply feature selection
        X_train_selected = self.feature_selectors['rfe'].transform(X_train)
        
        # Train SVM with RBF kernel
        model = SVC(kernel='rbf', random_state=42, probability=True)
        model.fit(X_train_selected, y_train)
        
        return {
            'model': model,
            'feature_selector': 'rfe',
            'name': 'SVM'
        }
    
    def train_neural_network(self, X, y, test_size=0.2):
        """
        Train neural network model
        
        Args:
            X (pd.DataFrame): Features
            y (pd.Series): Target
            test_size (float): Test set proportion
            
        Returns:
            tuple: (model, history)
        """
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # Further split training data for validation
        X_train_nn, X_val, y_train_nn, y_val = train_test_split(
            X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
        )
        
        # Build neural network
        model = self._build_neural_network(X.shape[1])
        
        # Define callbacks
        callbacks = [
            ReduceLROnPlateau(
                monitor='val_accuracy',
                factor=0.5,
                patience=5,
                min_lr=1e-7
            ),
            EarlyStopping(
                monitor='val_accuracy',
                patience=10,
                restore_best_weights=True
            )
        ]
        
        # Train model
        history = model.fit(
            X_train_nn, y_train_nn,
            validation_data=(X_val, y_val),
            epochs=50,
            batch_size=64,
            callbacks=callbacks,
            verbose=1
        )
        
        self.neural_network = {
            'model': model,
            'history': history,
            'name': 'Neural Network'
        }
        
        return model, history
    
    def _build_neural_network(self, input_dim):
        """Build neural network architecture"""
        model = Sequential([
            Dense(1024, activation='relu', input_shape=(input_dim,)),
            Dropout(0.3),
            Dense(512, activation='relu'),
            Dropout(0.3),
            Dense(256, activation='relu'),
            Dropout(0.2),
            Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
        )
        
        return model
    
    def get_model_predictions(self, X_test):
        """Get predictions from all models"""
        predictions = {}
        
        for model_name, model_info in self.models.items():
            # Apply appropriate feature selection
            selector = self.feature_selectors[model_info['feature_selector']]
            X_test_selected = selector.transform(X_test)
            
            # Get predictions
            predictions[model_name] = model_info['model'].predict(X_test_selected)
        
        return predictions
    
    def save_models(self, save_path):
        """Save all trained models"""
        save_path = Path(save_path)
        save_path.mkdir(exist_ok=True)
        
        # Save traditional ML models
        for model_name, model_info in self.models.items():
            model_file = save_path / f"{model_name}.pkl"
            joblib.dump(model_info, model_file)
        
        # Save feature selectors
        selector_file = save_path / "feature_selectors.pkl"
        joblib.dump(self.feature_selectors, selector_file)
        
        # Save neural network
        if self.neural_network:
            nn_file = save_path / "neural_network.h5"
            self.neural_network['model'].save(nn_file)
        
        print(f"Models saved to {save_path}")
    
    def load_models(self, load_path):
        """Load saved models"""
        load_path = Path(load_path)
        
        # Load traditional ML models
        model_files = load_path.glob("*.pkl")
        for model_file in model_files:
            if model_file.name == "feature_selectors.pkl":
                self.feature_selectors = joblib.load(model_file)
            else:
                model_name = model_file.stem
                self.models[model_name] = joblib.load(model_file)
        
        # Load neural network
        nn_file = load_path / "neural_network.h5"
        if nn_file.exists():
            self.neural_network = {
                'model': tf.keras.models.load_model(nn_file),
                'name': 'Neural Network'
            }
        
        print(f"Models loaded from {load_path}")
    
    def cross_validate_models(self, X, y, cv=5):
        """Perform cross-validation on all models"""
        cv_scores = {}
        
        for model_name, model_info in self.models.items():
            # Apply feature selection
            selector = self.feature_selectors[model_info['feature_selector']]
            X_selected = selector.transform(X)
            
            # Perform cross-validation
            scores = cross_val_score(
                model_info['model'], X_selected, y, 
                cv=cv, scoring='accuracy'
            )
            
            cv_scores[model_name] = {
                'mean_score': scores.mean(),
                'std_score': scores.std(),
                'scores': scores
            }
        
        return cv_scores