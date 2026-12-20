from importlib.metadata import version

paket = ["streamlit", "scikit-learn", "pandas", "numpy", "joblib", "matplotlib", "seaborn"]

for p in paket:
    print(f"{p}=={version(p)}")