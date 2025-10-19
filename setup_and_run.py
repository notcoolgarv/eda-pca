import subprocess
import sys

def install_requirements():
    """Install required packages"""
    print("Installing required packages...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "ucimlrepo", "openpyxl", "scikit-learn", "matplotlib", "seaborn", "pandas", "numpy"])
    print("All packages installed successfully!")

def run_analysis():
    """Run the PCA analysis"""
    print("\nRunning PCA analysis...")
    import pca_analysis
    
if __name__ == "__main__":
    install_requirements()
    run_analysis()
