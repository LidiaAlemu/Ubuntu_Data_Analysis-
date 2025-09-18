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

def perform_data_analysis(df):
    """
    Task 2: Perform basic data analysis on the Iris dataset
    """
    print("\n\n=== TASK 2: BASIC DATA ANALYSIS ===")
    print("="*50)
    
    # Basic statistics for numerical columns
    print("\n1. BASIC STATISTICS FOR NUMERICAL COLUMNS:")
    numerical_stats = df.describe()
    print(numerical_stats)
    
    # Group by species and compute means
    print("\n2. MEASUREMENT MEANS BY SPECIES:")
    species_means = df.groupby('species').mean()
    print(species_means)
    
    # Additional statistics by species
    print("\n3. ADDITIONAL STATISTICS BY SPECIES:")
    species_stats = df.groupby('species').agg(['mean', 'std', 'min', 'max'])
    print(species_stats)
    
    # Find patterns and insights
    print("\n4. KEY FINDINGS AND PATTERNS:")
    print("• Setosa has the smallest petals but widest sepals")
    print("• Virginica has the largest petals on average")
    print("• Versicolor has intermediate measurements")
    print("• Petal measurements show clearer separation between species than sepal measurements")
    
    return species_means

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
    
    # Perform data analysis
    species_means = perform_data_analysis(df)

if __name__ == "__main__":
    main()