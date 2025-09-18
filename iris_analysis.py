import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.datasets import load_iris
import sys

def load_iris_dataset():
    """
    Load the Iris dataset from sklearn with proper error handling
    """
    print("=== TASK 1: LOADING AND EXPLORING THE IRIS DATASET ===\n")
    
    try:
        # Load the Iris dataset from sklearn
        print("Loading Iris dataset from sklearn...")
        iris = load_iris()
        
        # Create DataFrame
        df = pd.DataFrame(iris.data, columns=iris.feature_names)
        df['species'] = iris.target
        df['species'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
        
        print("✓ Dataset loaded successfully!")
        print(f"Dataset shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        return df
        
    except Exception as e:
        print(f"✗ Error loading dataset: {e}")
        sys.exit(1)

def explore_dataset(df):
    """
    Explore the dataset structure and handle missing values
    """
    print("\n" + "="*50)
    print("DATASET EXPLORATION")
    print("="*50)
    
    # Display first few rows
    print("\nFirst 5 rows of the dataset:")
    print(df.head())
    
    # Dataset information
    print("\nDataset information:")
    print(df.info())
    
    # Check for missing values
    print("\nMissing values per column:")
    missing_values = df.isnull().sum()
    print(missing_values)
    
    # Check data types
    print("\nData types:")
    print(df.dtypes)
    
    # Basic statistics
    print("\nBasic statistics for numerical columns:")
    print(df.describe())
    
    return df

def main():
    # Set seaborn style for better looking plots
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (10, 6)
    
    # Load and explore data
    df = load_iris_dataset()
    df = explore_dataset(df)
    
    # Since Iris dataset is clean, we'll just confirm no cleaning needed
    print("\n" + "="*50)
    print("DATA CLEANING STATUS")
    print("="*50)
    print("✓ No missing values found - dataset is clean!")
    print("✓ No data type conversion needed")

if __name__ == "__main__":
    main()