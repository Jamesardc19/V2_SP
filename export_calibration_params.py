"""
Export calibration parameters to a plain JSON file (no pickle dependency).

Reads the existing MAIN_TRAINED_MODELS_CALIB/*_calib.joblib files. Nothing is retrained,
recalibrated, or overwritten. Writes MAIN_CALIBRATION/calibration_params.json.

Temperature-scaled calibrators were pickled as __main__.TemperatureScaledModel, so minimal
stand-in classes are defined here only to unpickle them and read the temperature value.
"""

import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path


class TemperatureScaledModel:
    def predict_proba(self, X):
        p = np.clip(self.base_model.predict_proba(X)[:, 1], 1e-7, 1 - 1e-7)
        p_cal = 1.0 / (1.0 + np.exp(-np.log(p / (1 - p)) / self.temperature))
        return np.column_stack([1 - p_cal, p_cal])


class TabNetSklearnWrapper:
    def predict_proba(self, X):
        return self.tab_model.predict_proba(np.asarray(X, dtype=np.float32))


ROOT       = Path(r"d:\School Files\CMSC\CMSC 199\SP\V2_SP")
CALIB_DIR  = ROOT / "MAIN_TRAINED_MODELS_CALIB"
MODELS_DIR = ROOT / "MAIN_TRAINED_MODELS"
DATA_DIR   = ROOT / "MAIN_PREPROCESS_OUTPUT"
OUT_PATH   = ROOT / "MAIN_CALIBRATION" / "calibration_params.json"
CSV_PATH   = ROOT / "MAIN_CALIBRATION" / "calibration_comparison.csv"

FORMULA = ("p_cal = 1 / (1 + exp(-logit(p_raw) / T)), with p_raw clipped to [1e-7, 1 - 1e-7]. "
           "Isotonic calibrators are plain scikit-learn CalibratedClassifierCV objects stored in the "
           "calibrated_file and load without any custom class.")


def temperature_apply(p_raw, T):
    p = np.clip(p_raw, 1e-7, 1 - 1e-7)
    return 1.0 / (1.0 + np.exp(-np.log(p / (1 - p)) / T))


def main():
    selected = pd.read_csv(CSV_PATH).set_index("model")["selected_method"].to_dict()
    X_test = np.load(DATA_DIR / "X_test.npy")[:200]
    out = {"formula": FORMULA, "models": {}}

    for name, method in selected.items():
        calib_file = f"{name}_calib.joblib"
        base_file = "botabnet.zip" if name == "botabnet" else f"{name}.joblib"
        entry = {
            "method": method,
            "temperature": None,
            "calibrated_file": calib_file,
            "base_model_file": base_file,
        }
        obj = joblib.load(CALIB_DIR / calib_file)

        if method == "temperature":
            assert hasattr(obj, "temperature"), f"{name}: expected a temperature calibrator"
            T = float(obj.temperature)
            entry["temperature"] = T
            diff = float(np.max(np.abs(
                obj.predict_proba(X_test)[:, 1] - temperature_apply(obj.base_model.predict_proba(X_test)[:, 1], T))))
            entry["max_abs_diff_vs_saved_calibrator_200_test_rows"] = diff
            print(f"  {name:14s} temperature  T={T:.4f}  max|diff|={diff:.2e}")
        else:
            assert getattr(obj, "method", None) == method, f"{name}: saved method does not match the CSV"
            print(f"  {name:14s} {method:12s} (plain scikit-learn object, no export needed)")

        out["models"][name] = entry
        del obj

    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
