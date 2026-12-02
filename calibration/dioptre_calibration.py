"""
OcuSmart - dioptre calibration (fix for "no refractive power estimate")
=====================================================================

The classifier says Normal / Myopia / Hyperopia. A NUMBER in dioptres needs a
calibration that links red-reflex geometry to known refractive power ON YOUR
DEVICE (lens, LED eccentricity, distance and sensor all change the relation).
This script builds that calibration from your own measurements. It never
guesses a constant from the literature.

Measurement protocol (suggested)
--------------------------------
1. Use a model eye with adjustable/known refraction, OR adult volunteers with a
   known (professionally measured) prescription.
2. Hold trial lenses in front of the eye to create known defocus. With an
   emmetropic eye a +2.00 D lens makes it behave like 2 D of MYOPIA, a -2.00 D
   lens like 2 D of HYPEROPIA (accommodation can mask hyperopic defocus in
   volunteers - a model eye avoids this).
   Suggested steps: -4, -3, -2, -1.5, -1, -0.5, 0, +0.5, +1, +1.5, +2, +3, +4 D.
3. For every step capture 3-5 images with the normal OcuSmart set-up
   (hardware_integration.py saves them in raspberry_pi/captures/).
4. Write a CSV:
       image_path,dioptres,group
       captures/20261201_101500_f0.png,-2.0,lens_-2.0
   `dioptres` = refractive state of the eye as SEEN BY THE CAMERA
   (myopia negative, hyperopia positive). `group` keeps images of the same
   lens step together for honest cross-validation (optional; defaults to the
   dioptre value).
5. Run:
       python3 dioptre_calibration.py --csv calib.csv --out ../models/dioptre_calibration.json
   Copy the JSON into models/. inference.py then fills
   `refractive_power_dioptres`, clipped to the calibrated range.

Model
-----
Ridge regression (closed form, numpy only) on the features that describe WHERE
the light is in the pupil along the light-source axis:
    slope, reflex displacement, signed crescent width, signed crescent area
Leave-one-group-out cross-validation reports MAE and RMSE (the regression
metrics named in the report). Photorefraction has a dead zone around 0 D, so
expect the error to be largest for small refractive errors.

This is still a SCREENING estimate, not a prescription.
"""

import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def calibration_features(feats, axis="y"):
    """Features used for dioptre regression (dict from extract_red_reflex_features).
    Returns None if the pupil/reflex was not measured."""
    a = axis
    slope = feats.get(f"slope_{a}")
    disp = feats.get(f"reflex_d{a}")
    if slope is None or disp is None or not np.isfinite(slope) or not np.isfinite(disp):
        return None
    present = feats.get("crescent_present") == 1
    side = np.sign(feats.get(f"crescent_d{a}") or 0.0) if present else 0.0
    width = feats.get("crescent_width") if present else 0.0
    area = feats.get("crescent_area_frac") if present else 0.0
    return np.array([slope, disp, side * (width or 0.0), side * (area or 0.0)], dtype=np.float64)


FEATURE_LABELS = ["slope", "reflex_displacement", "signed_crescent_width", "signed_crescent_area"]


def _fit_ridge(X, y, lam):
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    Z = (X - mu) / sd
    A = Z.T @ Z + lam * np.eye(Z.shape[1])
    coef = np.linalg.solve(A, Z.T @ (y - y.mean()))
    return {"mean": mu.tolist(), "std": sd.tolist(), "coef": coef.tolist(), "intercept": float(y.mean())}


def _predict(X, m):
    Z = (X - np.asarray(m["mean"])) / np.asarray(m["std"])
    return Z @ np.asarray(m["coef"]) + m["intercept"]


def fit_calibration(X, y, groups, axis="y", lambdas=(0.01, 0.1, 1.0, 10.0)):
    """Choose ridge strength by leave-one-group-out CV, then fit on all data."""
    X, y, groups = np.asarray(X), np.asarray(y, float), np.asarray(groups)
    ug = np.unique(groups)
    if len(ug) < 4:
        raise ValueError("Need at least 4 different lens steps/groups for calibration.")
    best = None
    for lam in lambdas:
        pred = np.empty_like(y)
        for g in ug:
            te = groups == g
            pred[te] = _predict(X[te], _fit_ridge(X[~te], y[~te], lam))
        mae = float(np.mean(np.abs(pred - y)))
        if best is None or mae < best[1]:
            best = (lam, mae, float(np.sqrt(np.mean((pred - y) ** 2))), pred)
    lam, mae, rmse, cv_pred = best
    model = _fit_ridge(X, y, lam)
    per_level = {}
    for d in np.unique(y):
        m = y == d
        per_level[f"{d:+.2f}"] = round(float(np.mean(np.abs(cv_pred[m] - y[m]))), 3)
    model.update({"axis": axis, "features": FEATURE_LABELS, "ridge_lambda": lam,
                  "cv_mae_dioptres": mae, "cv_rmse_dioptres": rmse, "cv_mae_by_level": per_level,
                  "calibrated_range": [float(y.min()), float(y.max())], "n_images": int(len(y)),
                  "n_groups": int(len(ug))})
    return model


def load_calibration(path):
    with open(path) as f:
        return json.load(f)


def estimate_dioptres(feats, cal):
    x = calibration_features(feats, cal.get("axis", "y"))
    if x is None:
        return {"dioptres": None, "note": "reflex not measurable"}
    d = float(_predict(x[None, :], cal)[0])
    lo, hi = cal["calibrated_range"]
    note = f"device-calibrated screening estimate (CV MAE {cal['cv_mae_dioptres']:.2f} D)"
    if d < lo or d > hi:
        note += f"; outside calibrated range, clipped to {lo:+.1f}..{hi:+.1f} D"
        d = min(max(d, lo), hi)
    return {"dioptres": round(d, 2), "note": note}


def main():
    from preprocessing.image_preprocessing import load_image, prepare_image
    from feature_extraction.red_reflex_features import extract_red_reflex_features

    ap = argparse.ArgumentParser(description="Build OcuSmart dioptre calibration")
    ap.add_argument("--csv", required=True, help="CSV with image_path,dioptres[,group]")
    ap.add_argument("--out", default=os.path.join(ROOT, "models", "dioptre_calibration.json"))
    ap.add_argument("--config", default=os.path.join(ROOT, "models", "ocusmart_config.json"),
                    help="uses the same preprocessing settings as the classifier")
    ap.add_argument("--axis", default="y", choices=["x", "y"],
                    help="direction of the LED offset from the lens: y = above/below (default), x = left/right")
    a = ap.parse_args()

    pre_cfg, feat_cfg = None, None
    if os.path.exists(a.config):
        cfg = json.load(open(a.config))
        pre_cfg, feat_cfg = cfg.get("preprocessing"), cfg.get("feature_extraction")
    base = os.path.dirname(os.path.abspath(a.csv))
    X, y, groups, skipped = [], [], [], 0
    with open(a.csv, newline="") as f:
        for row in csv.DictReader(f):
            p = row["image_path"] if os.path.isabs(row["image_path"]) else os.path.join(base, row["image_path"])
            img = load_image(p)
            if img is None:
                skipped += 1; continue
            prep = prepare_image(img, pre_cfg)
            feats, _ = extract_red_reflex_features(prep["gray"], prep["pupil"], feat_cfg)
            x = calibration_features(feats, a.axis)
            if x is None:
                skipped += 1; continue
            X.append(x); y.append(float(row["dioptres"])); groups.append(row.get("group") or row["dioptres"])
    print(f"Usable images: {len(X)}  (skipped {skipped}: unreadable or no pupil)")
    model = fit_calibration(np.array(X), np.array(y), np.array(groups), a.axis)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(model, open(a.out, "w"), indent=2)
    print(f"Cross-validated MAE  = {model['cv_mae_dioptres']:.2f} D")
    print(f"Cross-validated RMSE = {model['cv_rmse_dioptres']:.2f} D")
    print("MAE per lens step (D):", model["cv_mae_by_level"])
    print("Saved", a.out)


if __name__ == "__main__":
    main()
