"""Run the whole pipeline in order:  python run_all.py
Add --skip-download if application_train.csv is already in data/raw/.
"""
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
STEPS = ["01_download_data.py", "02_prepare_data.py", "03_woe_binning.py",
         "04_train_models.py", "05_cutoff_stability_fairness.py", "06_write_results.py"]

if "--skip-download" in sys.argv:
    STEPS = STEPS[1:]

for step in STEPS:
    print(f"\n=== {step} ===")
    subprocess.run([sys.executable, step], cwd=SRC, check=True)
print("\nDone. Start the app with:  streamlit run app/streamlit_app.py")
