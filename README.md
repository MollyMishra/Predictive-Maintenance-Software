# Industrial Predictive Maintenance (RUL) & Vibration Spectrogram Engine

**Course project:** Advanced Python for Machine Learning  
**Assignment:** 39  
**Domain:** Smart Manufacturing / IIoT

## What this project does
This educational project creates machine-vibration telemetry, processes it, calculates signal features, estimates Remaining Useful Life (RUL), stores the data, and creates diagnostic plots.

## Important note about the data
The included workflow generates synthetic demonstration data. The RUL target is an educational proxy calculated from vibration features; it is **not a validated industrial failure prediction**. Real deployment requires labelled run-to-failure data and domain validation.

## Project parts
- Part A: OOP sensor classes, custom exception, CSV loading, Pandas `merge_asof`, GroupBy summary.
- Part B: kurtosis, crest factor, spectral energy, Patsy formula with interaction, statsmodels OLS, leak-free scikit-learn Pipeline.
- Part C: NumPy sliding-window views, vectorized features, `ufunc.outer`, optional Numba JIT.
- Part D: structured NumPy memmap, HDF5 persistence, Matplotlib spectrogram and Seaborn dashboard.
- Part E: optional PySpark ETL and TensorFlow CNN-LSTM example.

## Setup in VS Code
Use Python 3.11 if available.

### Windows PowerShell
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```

If `py -3.11` is unavailable, create the environment with `python -m venv .venv`.

## Output files
After running `main.py`, see:
- `outputs/model_report.txt`
- `outputs/rul_model.joblib`
- `outputs/vibration_memmap.dat`
- `outputs/vibration_data.h5`
- `outputs/diagnostic_dashboard.png`

## Optional Part E
Part E requires additional software and is intentionally separate because PySpark needs a compatible Java installation and TensorFlow is a large package.
Install them separately:
```bash
pip install pyspark tensorflow
```
Then use `run_pyspark_etl()` and `train_cnn_lstm()` from `src/part_e_pyspark.py`.

## Suggested submission contents
Submit the complete project folder, the generated `outputs` folder, and a short report describing each part, software requirements, results, and limitations.
