#!/usr/bin/env python3
"""
Data Download Script
Downloads the mental health survey dataset from Kaggle

Usage:
    python scripts/download_data.py

Requirements:
    - Kaggle API credentials configured
    - kaggle package installed (pip install kaggle)
"""

import os
import sys
import zipfile
from pathlib import Path
import requests

def setup_directories():
    """Create necessary directories"""
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    return data_dir

def download_from_kaggle():
    """Download dataset using Kaggle API"""
    try:
        import kaggle
        
        print("Downloading dataset from Kaggle...")
        
        # Download the dataset
        kaggle.api.dataset_download_files(
            'gcdatkin/mental-health-treatment-prediction',
            path='data/',
            unzip=True
        )
        
        print("Dataset downloaded successfully from Kaggle!")
        return True
        
    except ImportError:
        print("Kaggle API not installed. Install with: pip install kaggle")
        return False
    except Exception as e:
        print(f"Error downloading from Kaggle: {e}")
        print("Please ensure Kaggle API credentials are configured.")
        return False

def download_from_github():
    """Alternative download method from GitHub or direct URL"""
    try:
        # Alternative download URL (if available)
        url = "https://raw.githubusercontent.com/example/mental-health-data/main/survey.csv"
        
        print("Attempting alternative download...")
        response = requests.get(url)
        
        if response.status_code == 200:
            with open("data/survey.csv", "wb") as f:
                f.write(response.content)
            print("Dataset downloaded from alternative source!")
            return True
        else:
            return False
            
    except Exception as e:
        print(f"Alternative download failed: {e}")
        return False

def verify_data():
    """Verify the downloaded data"""
    data_file = Path("data/survey.csv")
    
    if not data_file.exists():
        return False
    
    # Check file size (should be reasonable for the dataset)
    file_size = data_file.stat().st_size
    if file_size < 1000:  # Less than 1KB is suspicious
        print("Warning: Downloaded file seems too small")
        return False
    
    # Try to read first few lines
    try:
        with open(data_file, 'r') as f:
            header = f.readline()
            if 'Timestamp' in header and 'treatment' in header:
                print(f"Data verification successful! File size: {file_size:,} bytes")
                return True
    except Exception as e:
        print(f"Error reading data file: {e}")
        return False
    
    return False

def main():
    """Main function"""
    print("Mental Health Treatment Prediction - Data Download")
    print("=" * 50)
    
    # Setup directories
    data_dir = setup_directories()
    
    # Check if data already exists
    if Path("data/survey.csv").exists():
        print("Dataset already exists!")
        if verify_data():
            print("Existing data verified successfully.")
            return
        else:
            print("Existing data seems corrupted. Re-downloading...")
    
    # Try downloading from Kaggle first
    success = download_from_kaggle()
    
    # If Kaggle fails, try alternative method
    if not success:
        print("\nTrying alternative download method...")
        success = download_from_github()
    
    # If all methods fail, provide manual instructions
    if not success:
        print("\n" + "=" * 50)
        print("MANUAL DOWNLOAD REQUIRED")
        print("=" * 50)
        print("Please download the dataset manually:")
        print("1. Go to: https://www.kaggle.com/code/gcdatkin/mental-health-treatment-prediction/notebook")
        print("2. Download the 'survey.csv' file")
        print("3. Place it in the 'data/' directory")
        print("4. Run this script again to verify the data")
        return
    
    # Verify the downloaded data
    if verify_data():
        print("\n" + "=" * 50)
        print("DOWNLOAD COMPLETED SUCCESSFULLY!")
        print("=" * 50)
        print("You can now run the analysis with: python src/main.py")
    else:
        print("\nData verification failed. Please try downloading manually.")

if __name__ == "__main__":
    main()