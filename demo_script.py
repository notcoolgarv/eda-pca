import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import pandas as pd

def demo_step_1_data_loading():
    """Demo: Show original data characteristics"""
    print("="*50)
    print("STEP 1: Loading Wine Dataset")
    print("="*50)
    
    wine = load_wine()
    X = pd.DataFrame(wine.data, columns=wine.feature_names)
    
    print(f"Dataset shape: {X.shape}")
    print(f"Features: {list(X.columns[:5])}... (showing first 5)")
    print("\nFeature scales (notice the huge differences!):")
    print(X.describe().loc[['min', 'max']].round(2))
    
    return X, wine.target

def demo_step_2_standardization():
    """Demo: Show before/after standardization"""
    print("\n" + "="*50)
    print("STEP 2: Standardization Impact")
    print("="*50)
    
    wine = load_wine()
    X = pd.DataFrame(wine.data, columns=wine.feature_names)
    
    # Before standardization
    print("BEFORE standardization:")
    print(f"Alcohol range: {X['alcohol'].min():.1f} to {X['alcohol'].max():.1f}")
    print(f"Proline range: {X['proline'].min():.0f} to {X['proline'].max():.0f}")
    
    # After standardization
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)
    
    print("\nAFTER standardization:")
    print(f"Alcohol mean: {X_scaled_df['alcohol'].mean():.3f}, std: {X_scaled_df['alcohol'].std():.3f}")
    print(f"Proline mean: {X_scaled_df['proline'].mean():.3f}, std: {X_scaled_df['proline'].std():.3f}")
    
    return X_scaled

def demo_step_3_pca_live():
    """Demo: Live PCA computation"""
    print("\n" + "="*50)
    print("STEP 3: PCA Analysis - Live!")
    print("="*50)
    
    wine = load_wine()
    X = pd.DataFrame(wine.data, columns=wine.feature_names)
    
    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # PCA
    pca = PCA()
    X_pca = pca.fit_transform(X_scaled)
    
    explained_var = pca.explained_variance_ratio_
    cumulative_var = np.cumsum(explained_var)
    
    print("Explained variance by component:")
    for i, var in enumerate(explained_var[:6]):
        print(f"PC{i+1}: {var:.4f} ({var*100:.1f}%)")
    
    print(f"\nCumulative variance:")
    for i, cum_var in enumerate(cumulative_var[:6]):
        print(f"PC1 to PC{i+1}: {cum_var:.4f} ({cum_var*100:.1f}%)")
    
    # Find components for 90%
    min_components = np.argmax(cumulative_var >= 0.9) + 1
    print(f"\n🎯 Components needed for 90% variance: {min_components}")
    print(f"🎯 Dimensionality reduction: {13} → {min_components} ({(1-min_components/13)*100:.1f}% reduction)")
    
    return X_pca, explained_var, cumulative_var, wine.target

def demo_step_4_visualization():
    """Demo: Create live plots"""
    print("\n" + "="*50)
    print("STEP 4: Live Visualization")
    print("="*50)
    
    # Get data
    wine = load_wine()
    X = pd.DataFrame(wine.data, columns=wine.feature_names)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    pca = PCA()
    X_pca = pca.fit_transform(X_scaled)
    
    explained_var = pca.explained_variance_ratio_
    cumulative_var = np.cumsum(explained_var)
    
    # Create plots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Scree plot
    axes[0,0].plot(range(1, len(explained_var)+1), explained_var, 'bo-', markersize=8)
    axes[0,0].set_title('Scree Plot', fontsize=14, fontweight='bold')
    axes[0,0].set_xlabel('Principal Component')
    axes[0,0].set_ylabel('Explained Variance Ratio')
    axes[0,0].grid(True)
    
    # Cumulative variance
    axes[0,1].plot(range(1, len(cumulative_var)+1), cumulative_var, 'ro-', markersize=8)
    axes[0,1].axhline(y=0.9, color='green', linestyle='--', linewidth=2, label='90% Threshold')
    axes[0,1].set_title('Cumulative Explained Variance', fontsize=14, fontweight='bold')
    axes[0,1].set_xlabel('Number of Components')
    axes[0,1].set_ylabel('Cumulative Variance')
    axes[0,1].legend()
    axes[0,1].grid(True)
    
    # PC1 vs PC2
    scatter = axes[1,0].scatter(X_pca[:, 0], X_pca[:, 1], c=wine.target, cmap='viridis', alpha=0.7)
    axes[1,0].set_title('PC1 vs PC2 (Colored by Wine Class)', fontsize=14, fontweight='bold')
    axes[1,0].set_xlabel('First Principal Component')
    axes[1,0].set_ylabel('Second Principal Component')
    plt.colorbar(scatter, ax=axes[1,0])
    
    # Original vs Reduced dimensions comparison
    original_dims = list(range(1, 14))
    reduced_dims = [1, 2, 3, 4, 5, 6]
    var_retained = [cumulative_var[i-1] for i in reduced_dims]
    
    axes[1,1].bar(reduced_dims, var_retained, alpha=0.7, color='skyblue')
    axes[1,1].axhline(y=0.9, color='red', linestyle='--', linewidth=2, label='90% Target')
    axes[1,1].set_title('Variance Retained vs Components', fontsize=14, fontweight='bold')
    axes[1,1].set_xlabel('Number of Components')
    axes[1,1].set_ylabel('Cumulative Variance')
    axes[1,1].legend()
    axes[1,1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print("✓ Plots generated successfully!")

def interactive_demo():
    """Run complete interactive demonstration"""
    print("🍷 INTERACTIVE PCA DEMONSTRATION 🍷")
    print("This demo will walk through each step of our PCA analysis")
    
    input("Press Enter to start Step 1: Data Loading...")
    X, y = demo_step_1_data_loading()
    
    input("\nPress Enter for Step 2: Standardization...")
    X_scaled = demo_step_2_standardization()
    
    input("\nPress Enter for Step 3: PCA Analysis...")
    X_pca, explained_var, cumulative_var, target = demo_step_3_pca_live()
    
    input("\nPress Enter for Step 4: Visualization...")
    demo_step_4_visualization()
    
    print("\n" + "="*50)
    print("🎉 DEMONSTRATION COMPLETE! 🎉")
    print("="*50)
    print("Key takeaways:")
    print("1. Standardization transformed features to comparable scales")
    print("2. First few components capture most variance")
    print("3. 90% variance achieved with significant dimension reduction")
    print("4. Wine classes show clear separation in PC space")

if __name__ == "__main__":
    interactive_demo()
