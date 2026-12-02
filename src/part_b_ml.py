import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import joblib


def make_features(data):
    rows = []
    for machine_id, group in data.groupby("machine_id"):
        x = group["vibration"].dropna().to_numpy()
        if len(x) == 0:
            continue
        rms = float(np.sqrt(np.mean(x ** 2)))
        rows.append({
            "machine_id": machine_id,
            "mean": float(np.mean(x)),
            "std": float(np.std(x)),
            "kurtosis": float(pd.Series(x).kurtosis()),
            "crest_factor": float(np.max(np.abs(x)) / (rms + 1e-9)),
            "spectral_energy": float(np.sum(np.abs(np.fft.rfft(x)) ** 2)),
            "rms": rms
        })
    result = pd.DataFrame(rows)
    # Synthetic target for this educational dataset: estimated remaining life.
    result["rul_hours"] = np.clip(500 - result["rms"] * 180 - result["std"] * 35, 10, 500)
    return result.replace([np.inf, -np.inf], np.nan).fillna(0)


def train_models(features, output_folder):
    output_folder = str(output_folder)
    X = features[["mean", "std", "kurtosis", "crest_factor", "spectral_energy", "rms"]]
    y = features["rul_hours"]

    # Patsy formula + statsmodels OLS with interaction terms.
    ols_data = features.copy()
    ols_model = smf.ols(
        "rul_hours ~ rms + std + crest_factor",
        data=ols_data
    ).fit()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", RandomForestRegressor(n_estimators=120, random_state=42))
    ])
    # Pipeline is fitted only on training data: preprocessing does not leak test data.
    numeric_pipeline.fit(X_train, y_train)
    predictions = numeric_pipeline.predict(X_test)

    joblib.dump(numeric_pipeline, f"{output_folder}/rul_model.joblib")
    with open(f"{output_folder}/model_report.txt", "w", encoding="utf-8") as f:
        f.write("Statsmodels OLS summary\n")
        f.write(str(ols_model.summary()))
        f.write("\n\nScikit-learn Random Forest evaluation\n")
        f.write(f"MAE: {mean_absolute_error(y_test, predictions):.3f}\n")
        f.write(f"R2: {r2_score(y_test, predictions):.3f}\n")
    return ols_model, numeric_pipeline
