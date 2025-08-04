"""
Feature Engineering Module
Handles encoding of categorical variables and feature creation
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

class FeatureEngineer:
    """Class to handle feature engineering tasks"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_columns = []
        self.target_column = 'treatment'
    
    def create_features(self, df):
        """
        Create features from preprocessed data
        
        Args:
            df (pd.DataFrame): Preprocessed data
            
        Returns:
            tuple: (X, y) - Features and target
        """
        data = df.copy()
        
        # Define feature categorizations
        binary_features = [
            'self_employed', 'family_history', 'remote_work', 
            'tech_company', 'obs_consequence'
        ]
        
        ordinal_features = [
            'work_interfere', 'no_employees'
        ]
        
        nominal_features = [
            'Country', 'state', 'benefits', 'care_options', 
            'wellness_program', 'seek_help', 'anonymity', 'leave',
            'mental_health_consequence', 'phys_health_consequence',
            'coworkers', 'supervisor', 'mental_health_interview',
            'phys_health_interview', 'mental_vs_physical'
        ]
        
        # Encode features
        data = self._binary_encode(data, binary_features)
        data = self._ordinal_encode(data, ordinal_features)
        data = self._onehot_encode(data, nominal_features)
        
        # Encode target variable
        data = self._encode_target(data)
        
        # Separate features and target
        y = data[self.target_column].copy()
        X = data.drop(self.target_column, axis=1).copy()
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
        
        self.feature_columns = X.columns.tolist()
        
        return X_scaled, y
    
    def _binary_encode(self, df, columns):
        """Encode binary categorical variables"""
        data = df.copy()
        
        for column in columns:
            if column in data.columns:
                # Get the positive value (usually 'Yes')
                unique_vals = data[column].dropna().unique()
                positive_value = 'Yes' if 'Yes' in unique_vals else unique_vals[0]
                
                data[column] = data[column].apply(
                    lambda x: 1 if x == positive_value else 0
                )
        
        return data
    
    def _ordinal_encode(self, df, columns):
        """Encode ordinal categorical variables"""
        data = df.copy()
        
        # Define ordinal mappings
        ordinal_mappings = {
            'work_interfere': {
                'Never': 0, 'Rarely': 1, 'Sometimes': 2, 'Often': 3
            },
            'no_employees': {
                '1-5': 0, '6-25': 1, '26-100': 2, 
                '100-500': 3, '500-1000': 4, 'More than 1000': 5
            }
        }
        
        for column in columns:
            if column in data.columns and column in ordinal_mappings:
                mapping = ordinal_mappings[column]
                data[column] = data[column].map(mapping).fillna(0)
        
        return data
    
    def _onehot_encode(self, df, columns):
        """One-hot encode nominal categorical variables"""
        data = df.copy()
        
        # Define prefixes for one-hot encoded columns
        prefixes = {
            'Country': 'co', 'state': 'st', 'benefits': 'be',
            'care_options': 'ca', 'wellness_program': 'we',
            'seek_help': 'se', 'anonymity': 'an', 'leave': 'le',
            'mental_health_consequence': 'mc', 'phys_health_consequence': 'ph',
            'coworkers': 'cw', 'supervisor': 'su',
            'mental_health_interview': 'mi', 'phys_health_interview': 'pi',
            'mental_vs_physical': 'mp'
        }
        
        for column in columns:
            if column in data.columns:
                prefix = prefixes.get(column, column[:2])
                
                # Create dummy variables
                dummies = pd.get_dummies(data[column], prefix=prefix)
                
                # Concatenate with original data
                data = pd.concat([data, dummies], axis=1)
                
                # Drop original column
                data = data.drop(column, axis=1)
        
        return data
    
    def _encode_target(self, df):
        """Encode target variable"""
        data = df.copy()
        
        if self.target_column in data.columns:
            data[self.target_column] = data[self.target_column].apply(
                lambda x: 1 if x == 'Yes' else 0
            )
        
        return data
    
    def get_feature_info(self):
        """Get information about created features"""
        return {
            'feature_columns': self.feature_columns,
            'num_features': len(self.feature_columns),
            'scaler_params': {
                'mean': self.scaler.mean_ if hasattr(self.scaler, 'mean_') else None,
                'scale': self.scaler.scale_ if hasattr(self.scaler, 'scale_') else None
            }
        }