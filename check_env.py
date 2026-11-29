import sys, platform, os
from importlib.metadata import version
import psutil

print(sys.version)
print(platform.platform())
print(platform.processor())
print("CPU cores:", os.cpu_count())
print("RAM GB:", round(psutil.virtual_memory().total / 1e9, 1))
for p in ("numpy", "pandas", "scikit-learn", "tldextract", "matplotlib", "joblib", "streamlit", "psutil"):
    print(p, version(p))
    