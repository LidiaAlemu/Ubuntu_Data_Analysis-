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

def create_visualizations(df):
    """
    Task 3: Create various visualizations for the Iris dataset
    """
    print("\n\n=== TASK 3: DATA VISUALIZATION ===")
    print("="*50)
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Iris Dataset Analysis Visualizations', fontsize=16, fontweight='bold')
    
    # 1. Line chart - Measurement trends by species (using index as pseudo-time)
    print("1. Creating line chart...")
    species_means = df.groupby('species').mean()
    species_means.T.plot(ax=axes[0, 0], marker='o')
    axes[0, 0].set_title('Average Measurements by Species')
    axes[0, 0].set_xlabel('Measurement Type')
    axes[0, 0].set_ylabel('Centimeters')
    axes[0, 0].legend(title='Species')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Bar chart - Comparison of average petal length per species
    print("2. Creating bar chart...")
    avg_petal_length = df.groupby('species')['petal length (cm)'].mean()
    colors = ['lightcoral', 'lightblue', 'lightgreen']
    avg_petal_length.plot(kind='bar', ax=axes[0, 1], color=colors, edgecolor='black')
    axes[0, 1].set_title('Average Petal Length by Species')
    axes[0, 1].set_xlabel('Species')
    axes[0, 1].set_ylabel('Petal Length (cm)')
    axes[0, 1].tick_params(axis='x', rotation=45)
    
    # 3. Histogram - Distribution of sepal length
    print("3. Creating histogram...")
    df['sepal length (cm)'].hist(ax=axes[1, 0], bins=15, alpha=0.7, edgecolor='black')
    axes[1, 0].set_title('Distribution of Sepal Length')
    axes[1, 0].set_xlabel('Sepal Length (cm)')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Scatter plot - Sepal length vs petal length colored by species
    print("4. Creating scatter plot...")
    colors = {'setosa': 'red', 'versicolor': 'blue', 'virginica': 'green'}
    for species, color in colors.items():
        species_data = df[df['species'] == species]
        axes[1, 1].scatter(species_data['sepal length (cm)'], 
                          species_data['petal length (cm)'], 
                          c=color, label=species, alpha=0.7)
    
    axes[1, 1].set_title('Sepal Length vs Petal Length by Species')
    axes[1, 1].set_xlabel('Sepal Length (cm)')
    axes[1, 1].set_ylabel('Petal Length (cm)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # Adjust layout and save plot
    plt.tight_layout()
    plt.savefig('iris_analysis_visualizations.png', dpi=300, bbox_inches='tight')
    print("✓ Visualizations saved as 'iris_analysis_visualizations.png'")
    
    # Show additional insights
    print("\n5. VISUALIZATION INSIGHTS:")
    print("• Line chart shows clear measurement patterns across species")
    print("• Bar chart highlights significant differences in petal length")
    print("• Histogram reveals normal distribution of sepal lengths")
    print("• Scatter plot shows strong correlation and species clustering")
    
    plt.show()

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
    
    # Create visualizations
    create_visualizations(df)

if __name__ == "__main__":
    main()