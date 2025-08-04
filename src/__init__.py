"""
Mental Health Treatment Prediction Package
Author: Rudhir Pratap Singh
Institution: THAPAR INSTITUTE OF ENGINEERING & TECHNOLOGY
"""

from .data_preprocessing import DataPreprocessor
from .feature_engineering import FeatureEngineer
from .models import ModelTrainer
from .evaluation import ModelEvaluator

__version__ = "1.0.0"
__author__ = "Rudhir Pratap Singh"
__email__ = "rudhir.singh@example.com"

__all__ = [
    'DataPreprocessor',
    'FeatureEngineer', 
    'ModelTrainer',
    'ModelEvaluator'
]