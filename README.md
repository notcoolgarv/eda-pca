# PCA Analysis on Standardized Data

This project demonstrates Principal Component Analysis (PCA) on standardized data with comprehensive visualization and analysis using the Wine Recognition dataset.

## Features

- **Data Standardization**: Applies StandardScaler to ensure mean=0 and std=1
- **PCA Implementation**: Complete PCA analysis using scikit-learn
- **Scree Plot**: Shows explained variance ratio for each component
- **Cumulative Variance Plot**: Displays cumulative explained variance
- **Component Determination**: Automatically finds minimum components for 90% variance
- **Visualizations**: 2D scatter plots of principal components with class labels

## Dataset

The analysis uses the Wine Recognition dataset (13 features, 178 samples, 3 classes) from UCI ML Repository. Multiple output formats are generated:
- `wine_dataset.csv` and `wine_dataset.xlsx`: Raw dataset
- `standardized_data.csv`: Standardized features
- `pca_components.csv` and `pca_components.xlsx`: PCA transformed data

## Installation & Setup

### Step 1: Install Required Packages
```bash
pip install ucimlrepo openpyxl scikit-learn matplotlib seaborn pandas numpy
```

### Step 2: Alternative Installation (if Step 1 fails)
```bash
pip install --upgrade pip
pip install ucimlrepo
pip install openpyxl
pip install -r requirements.txt
```

### Step 3: Troubleshooting Common Errors

**Error: "No module named 'ucimlrepo'"**
```bash
pip install ucimlrepo==0.0.3
```

**Error: "matplotlib style not found"**
```bash
pip install matplotlib==3.7.2 seaborn==0.12.2
```

**Error: "Excel writer not available"**
```bash
pip install openpyxl xlsxwriter
```

## Usage

```bash
python pca_analysis.py
```

## Output Files

- `wine_dataset.csv` & `wine_dataset.xlsx`: Raw Wine dataset
- `standardized_data.csv`: Standardized features (mean=0, std=1)
- `pca_components.csv` & `pca_components.xlsx`: PCA transformed data with class labels
- Interactive plots: Scree plot, cumulative variance, and component visualizations
- Console output with detailed analysis results

## Key Metrics

The analysis provides:
- Explained variance ratio for each of 13 components
- Cumulative explained variance progression
- Minimum components needed for 90% variance retention
- Dimensionality reduction percentage (typically 70-80% reduction)
- Component visualization with wine class separation

## Expected Results

- **Original dimensions**: 13 features
- **Typical components for 90% variance**: 2-4 components
- **Dimensionality reduction**: ~70-80%
- **Clear class separation** in PC1-PC2 space
