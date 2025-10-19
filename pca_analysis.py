import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ucimlrepo import fetch_ucirepo  # Changed import
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import seaborn as sns

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def load_and_standardize_data():
    """Load dataset and apply standardization"""
    # Fetch Wine dataset from UCI ML Repository
    wine = fetch_ucirepo(id=109)
    
    # Extract features and targets
    X = wine.data.features
    y = wine.data.targets
    
    print("Dataset Metadata:")
    print(wine.metadata)
    print("\nVariable Information:")
    print(wine.variables)
    
    print("\nOriginal Dataset Info:")
    print(f"Shape: {X.shape}")
    print(f"Features: {list(X.columns)}")
    print(f"Target shape: {y.shape}")
    print(f"Target classes: {sorted(y.iloc[:, 0].unique())}")
    
    # Save raw dataset to CSV and Excel
    raw_data = pd.concat([X, y], axis=1)
    raw_data.to_csv('c:\\Users\\ASUS\\Desktop\\eda-pca\\wine_dataset.csv', index=False)
    raw_data.to_excel('c:\\Users\\ASUS\\Desktop\\eda-pca\\wine_dataset.xlsx', index=False)
    
    print(f"\nRaw dataset saved to:")
    print(f"CSV: c:\\Users\\ASUS\\Desktop\\eda-pca\\wine_dataset.csv")
    print(f"Excel: c:\\Users\\ASUS\\Desktop\\eda-pca\\wine_dataset.xlsx")
    
    print("\nOriginal Data Statistics:")
    print(X.describe())
    
    # Standardize the data
    scaler = StandardScaler()
    standardized_data = scaler.fit_transform(X)
    standardized_df = pd.DataFrame(standardized_data, columns=X.columns)
    
    print("\nStandardized Data Statistics:")
    print(standardized_df.describe())
    
    return standardized_data, standardized_df, X.columns, y.iloc[:, 0].values

def apply_pca_analysis(standardized_data):
    """Apply PCA and return results"""
    # Apply PCA
    pca = PCA()
    pca_components = pca.fit_transform(standardized_data)
    
    # Get explained variance ratio
    explained_variance_ratio = pca.explained_variance_ratio_
    cumulative_variance = np.cumsum(explained_variance_ratio)
    
    print("\nPCA Results:")
    print(f"Number of components: {len(explained_variance_ratio)}")
    print("Explained variance ratio for each component:")
    for i, ratio in enumerate(explained_variance_ratio):
        print(f"PC{i+1}: {ratio:.4f} ({ratio*100:.2f}%)")
    
    print("\nCumulative explained variance:")
    for i, cum_var in enumerate(cumulative_variance):
        print(f"PC1-PC{i+1}: {cum_var:.4f} ({cum_var*100:.2f}%)")
    
    return pca, explained_variance_ratio, cumulative_variance, pca_components

def create_scree_plot(explained_variance_ratio):
    """Create scree plot of explained variance ratio"""
    plt.figure(figsize=(10, 6))
    
    components = range(1, len(explained_variance_ratio) + 1)
    
    plt.subplot(1, 2, 1)
    plt.plot(components, explained_variance_ratio, 'bo-', linewidth=2, markersize=8)
    plt.title('Scree Plot - Explained Variance Ratio', fontsize=14, fontweight='bold')
    plt.xlabel('Principal Component', fontsize=12)
    plt.ylabel('Explained Variance Ratio', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.xticks(components)
    
    # Add value labels on points
    for i, ratio in enumerate(explained_variance_ratio):
        plt.annotate(f'{ratio:.3f}', (i+1, ratio), textcoords="offset points", 
                    xytext=(0,10), ha='center', fontsize=10)

def create_cumulative_variance_plot(cumulative_variance):
    """Create cumulative explained variance plot"""
    components = range(1, len(cumulative_variance) + 1)
    
    plt.subplot(1, 2, 2)
    plt.plot(components, cumulative_variance, 'ro-', linewidth=2, markersize=8)
    plt.axhline(y=0.9, color='green', linestyle='--', linewidth=2, label='90% Variance')
    plt.title('Cumulative Explained Variance', fontsize=14, fontweight='bold')
    plt.xlabel('Number of Components', fontsize=12)
    plt.ylabel('Cumulative Explained Variance', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.xticks(components)
    plt.legend()
    
    # Add value labels on points
    for i, cum_var in enumerate(cumulative_variance):
        plt.annotate(f'{cum_var:.3f}', (i+1, cum_var), textcoords="offset points", 
                    xytext=(0,10), ha='center', fontsize=10)
    
    plt.tight_layout()
    plt.show()

def determine_components_for_variance_threshold(cumulative_variance, threshold=0.9):
    """Determine minimum components for variance threshold"""
    min_components = np.argmax(cumulative_variance >= threshold) + 1
    variance_retained = cumulative_variance[min_components - 1]
    
    print(f"\n{'='*60}")
    print("COMPONENT ANALYSIS FOR 90% VARIANCE RETENTION")
    print(f"{'='*60}")
    print(f"Minimum components needed for {threshold*100}% variance: {min_components}")
    print(f"Actual variance retained with {min_components} components: {variance_retained:.4f} ({variance_retained*100:.2f}%)")
    
    # Show breakdown
    print(f"\nDetailed breakdown:")
    for i in range(min_components):
        print(f"PC{i+1} contributes: {cumulative_variance[i] if i == 0 else cumulative_variance[i] - cumulative_variance[i-1]:.4f}")
    
    return min_components, variance_retained

def create_component_visualization(pca_components, min_components, target_labels=None):
    """Create visualization of the selected principal components"""
    if min_components >= 2:
        plt.figure(figsize=(15, 5))
        
        # PC1 vs PC2
        plt.subplot(1, 3, 1)
        if target_labels is not None:
            scatter = plt.scatter(pca_components[:, 0], pca_components[:, 1], 
                                c=target_labels, alpha=0.7, s=60, cmap='viridis')
            plt.colorbar(scatter)
        else:
            plt.scatter(pca_components[:, 0], pca_components[:, 1], alpha=0.7, s=60)
        plt.xlabel('First Principal Component', fontsize=12)
        plt.ylabel('Second Principal Component', fontsize=12)
        plt.title('Data in PC1-PC2 Space', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        
        if min_components >= 3:
            # PC1 vs PC3
            plt.subplot(1, 3, 2)
            if target_labels is not None:
                scatter = plt.scatter(pca_components[:, 0], pca_components[:, 2], 
                                    c=target_labels, alpha=0.7, s=60, cmap='viridis')
                plt.colorbar(scatter)
            else:
                plt.scatter(pca_components[:, 0], pca_components[:, 2], alpha=0.7, s=60)
            plt.xlabel('First Principal Component', fontsize=12)
            plt.ylabel('Third Principal Component', fontsize=12)
            plt.title('Data in PC1-PC3 Space', fontsize=14, fontweight='bold')
            plt.grid(True, alpha=0.3)
            
            # PC2 vs PC3
            plt.subplot(1, 3, 3)
            if target_labels is not None:
                scatter = plt.scatter(pca_components[:, 1], pca_components[:, 2], 
                                    c=target_labels, alpha=0.7, s=60, cmap='viridis')
                plt.colorbar(scatter)
            else:
                plt.scatter(pca_components[:, 1], pca_components[:, 2], alpha=0.7, s=60)
            plt.xlabel('Second Principal Component', fontsize=12)
            plt.ylabel('Third Principal Component', fontsize=12)
            plt.title('Data in PC2-PC3 Space', fontsize=14, fontweight='bold')
            plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

def main():
    """Main function to run the complete PCA analysis"""
    print("PRINCIPAL COMPONENT ANALYSIS (PCA) ON STANDARDIZED DATA")
    print("="*60)
    
    # Load and standardize data
    standardized_data, standardized_df, feature_names, target_labels = load_and_standardize_data()
    
    # Apply PCA
    pca, explained_variance_ratio, cumulative_variance, pca_components = apply_pca_analysis(standardized_data)
    
    # Create plots
    plt.figure(figsize=(15, 6))
    create_scree_plot(explained_variance_ratio)
    create_cumulative_variance_plot(cumulative_variance)
    
    # Determine components needed
    min_components, variance_retained = determine_components_for_variance_threshold(cumulative_variance)
    
    # Create component visualization with class labels
    create_component_visualization(pca_components, min_components, target_labels)
    
    # Save standardized data with PCA results
    standardized_df.to_csv('c:\\Users\\ASUS\\Desktop\\eda-pca\\standardized_data.csv', index=False)
    
    # Save PCA components
    pca_df = pd.DataFrame(pca_components[:, :min_components], 
                         columns=[f'PC{i+1}' for i in range(min_components)])
    pca_df['class'] = target_labels
    pca_df.to_csv('c:\\Users\\ASUS\\Desktop\\eda-pca\\pca_components.csv', index=False)
    pca_df.to_excel('c:\\Users\\ASUS\\Desktop\\eda-pca\\pca_components.xlsx', index=False)
    
    print(f"\nFiles saved:")
    print(f"Standardized data: c:\\Users\\ASUS\\Desktop\\eda-pca\\standardized_data.csv")
    print(f"PCA components (CSV): c:\\Users\\ASUS\\Desktop\\eda-pca\\pca_components.csv")
    print(f"PCA components (Excel): c:\\Users\\ASUS\\Desktop\\eda-pca\\pca_components.xlsx")
    
    # Summary
    print(f"\n{'='*60}")
    print("FINAL SUMMARY")
    print(f"{'='*60}")
    print(f"Dataset: Wine Recognition (13 features, 178 samples, 3 classes)")
    print(f"Standardization: Applied (mean=0, std=1)")
    print(f"Total components available: {len(explained_variance_ratio)}")
    print(f"Components needed for 90% variance: {min_components}")
    print(f"Variance reduction: {len(explained_variance_ratio)} → {min_components} components")
    print(f"Dimensionality reduction: {(1 - min_components/len(explained_variance_ratio))*100:.1f}%")

if __name__ == "__main__":
    main()
