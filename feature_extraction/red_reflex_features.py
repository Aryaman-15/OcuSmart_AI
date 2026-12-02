"""
OcuSmart - red-reflex feature extraction
========================================

Measures optical / geometrical characteristics of the reflex INSIDE the
detected pupil. These numbers are used

  * by Model B (Random Forest / SVM on features only),
  * by Model C (CNN + features hybrid),
  * and are shown to the operator with every prediction.

Optical background (photorefraction, Howland & Howland 1974 - report ref [16])
------------------------------------------------------------------------------
Light from a source placed slightly off the camera axis enters the eye, is
reflected by the retina and comes back out through the pupil. If the eye is
not focused at the camera distance, part of the returning light misses the
camera aperture, so the pupil is lit unevenly:

  * a bright CRESCENT appears on one side of the pupil,
  * the SIDE of the crescent (towards / away from the light source) depends on
    whether the eye is focused in front of or behind the camera
    (myopic vs hyperopic defocus),
  * the crescent SIZE grows with the amount of defocus,
  * small refractive errors fall in a "dead zone" with no visible crescent,
    so "no crescent" does NOT prove the eye is normal.

The brightness slope across the pupil carries the same information in a
continuous form (photoretinoscopy). This is why the features below focus on
WHERE the light is inside the pupil, not just how bright the pupil is.

Corneal reflex (glint) and the Hirschberg ratio
-----------------------------------------------
The small bright dot on the cornea (first Purkinje image) is NOT the red
reflex. Its offset from the pupil centre, d/r (report: H = d/r), mainly
describes gaze direction / eye alignment. It is extracted because the report
uses it, but it is NOT a measurement of refractive power and is only one
feature among many.

Rules followed
--------------
* If something cannot be measured reliably it is returned as NaN
  (= unavailable), never invented.
* Directions use image coordinates: +x = right, +y = DOWN.
* All geometric quantities are normalised by the pupil radius, so they do not
  depend on image size or camera distance.
"""

import math

import cv2
import numpy as np

NAN = float("nan")

# Features given to the classifiers (fixed order - do not reorder after training)
FEATURE_NAMES = [
    "reflex_mean", "reflex_std", "reflex_p10", "reflex_p90", "reflex_iris_contrast",
    "slope_x", "slope_y", "slope_mag",
    "reflex_dx", "reflex_dy", "reflex_disp",
    "crescent_present", "crescent_area_frac", "crescent_dx", "crescent_dy",
    "crescent_width", "crescent_contrast",
    "sector_0", "sector_1", "sector_2", "sector_3",
    "sector_4", "sector_5", "sector_6", "sector_7",
    "ring_inner", "ring_middle", "ring_outer",
    "glint_present", "hirschberg_ratio",
]

FEATURE_DESCRIPTIONS = {
    "reflex_mean": "Mean reflex intensity inside pupil (0-1)",
    "reflex_std": "Brightness variation inside pupil (0-1)",
    "reflex_p10": "10th percentile pupil intensity (0-1)",
    "reflex_p90": "90th percentile pupil intensity (0-1)",
    "reflex_iris_contrast": "(pupil - iris) / iris brightness",
    "slope_x": "Horizontal brightness gradient across pupil (per radius, relative)",
    "slope_y": "Vertical brightness gradient across pupil (per radius, relative, +down)",
    "slope_mag": "Magnitude of brightness gradient",
    "reflex_dx": "Brightness-weighted reflex centroid offset x / r",
    "reflex_dy": "Brightness-weighted reflex centroid offset y / r",
    "reflex_disp": "Normalised reflex displacement |offset| / r",
    "crescent_present": "1 if an asymmetric bright crescent was found, else 0",
    "crescent_area_frac": "Crescent area / pupil area (0 when no crescent)",
    "crescent_dx": "Crescent centroid offset x / r (NaN if no crescent)",
    "crescent_dy": "Crescent centroid offset y / r (NaN if no crescent)",
    "crescent_width": "Crescent width as fraction of pupil diameter",
    "crescent_contrast": "Crescent vs rest-of-pupil brightness (0-1)",
    "ring_inner": "Mean intensity 0-0.3r / pupil mean",
    "ring_middle": "Mean intensity 0.3-0.6r / pupil mean",
    "ring_outer": "Mean intensity 0.6-0.9r / pupil mean",
    "glint_present": "1 if a corneal reflex (glint) was found",
    "hirschberg_ratio": "Corneal reflex displacement / pupil radius, H = d/r",
}
for _i in range(8):
    FEATURE_DESCRIPTIONS[f"sector_{_i}"] = f"Mean intensity of angular sector {_i} (45 deg each, 0 = right, clockwise) / pupil mean"

DEFAULT_FEATURE_CONFIG = {
    "glint_min_contrast": 40,      # grey levels above pupil median to count as a glint
    "glint_max_area_frac": 0.06,   # glint must be small compared with the pupil
    "crescent_min_contrast": 20,   # grey levels between crescent and rest of pupil
    "crescent_min_offset": 0.15,   # crescent centroid must be off-centre (fraction of r)
    "crescent_area_range": (0.04, 0.85),
    "work_radius": 80,             # pupil is rescaled to about this radius (speed + consistency)
}


def empty_features():
    return {k: NAN for k in FEATURE_NAMES}


def extract_red_reflex_features(gray, pupil, cfg=None):
    """Measure red-reflex features.

    gray  : single-channel uint8 image (full resolution, NOT CLAHE-enhanced)
    pupil : dict from detect_pupil() or None
    Returns (features: dict[FEATURE_NAMES -> float], extra: dict of measurements
             such as glint position, useful for display/debugging).
    """
    cfg = {**DEFAULT_FEATURE_CONFIG, **(cfg or {})}
    feats = empty_features()
    extra = {"pupil_found": 0}
    if pupil is None:
        return feats, extra

    cx, cy, r = float(pupil["cx"]), float(pupil["cy"]), float(pupil["r"])
    extra.update({"pupil_found": 1, "pupil_cx_px": cx, "pupil_cy_px": cy, "pupil_radius_px": r,
                  "pupil_polarity": pupil.get("polarity", "unknown"),
                  "pupil_detect_score": float(pupil.get("score", NAN))})

    # --- cut a local window around the pupil and normalise its scale ---------
    s = cfg["work_radius"] / max(r, 1.0)
    half = int(math.ceil(1.7 * r))
    pad = half + 2
    padded = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    x0, y0 = int(round(cx)) - half + pad, int(round(cy)) - half + pad
    win = padded[y0:y0 + 2 * half + 1, x0:x0 + 2 * half + 1]
    if win.size == 0:
        return feats, extra
    win = cv2.resize(win, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    win = cv2.GaussianBlur(win, (3, 3), 0).astype(np.float32)
    hh, ww = win.shape
    ccx, ccy = (ww - 1) / 2.0 + (cx - round(cx)) * s, (hh - 1) / 2.0 + (cy - round(cy)) * s
    R = r * s
    yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
    u, v = (xx - ccx) / R, (yy - ccy) / R
    rho = np.sqrt(u * u + v * v)

    pupil_mask = rho <= 0.9
    ring_mask = (rho >= 1.2) & (rho <= 1.6)
    if pupil_mask.sum() < 30:
        return feats, extra
    pvals = win[pupil_mask]
    p_med = float(np.median(pvals))

    # --- corneal reflex (glint) ----------------------------------------------
    glint_mask = np.zeros_like(pupil_mask)
    search = rho <= 1.1
    peak = float(win[search].max())
    if peak - p_med >= cfg["glint_min_contrast"]:
        cand = ((win >= 0.85 * peak) & search).astype(np.uint8)
        n, lab, stats, cents = cv2.connectedComponentsWithStats(cand)
        best = None
        kernel = np.ones((7, 7), np.uint8)
        for i in range(1, n):
            area = stats[i, cv2.CC_STAT_AREA]
            if area > cfg["glint_max_area_frac"] * math.pi * R * R:
                continue
            # A corneal glint is a small, compact, LOCAL peak: it must be much brighter
            # than a thin ring around it. The bright edge of a large crescent is not.
            comp = (lab == i).astype(np.uint8)
            ring = cv2.dilate(comp, kernel).astype(bool) & ~comp.astype(bool)
            if ring.sum() == 0 or float(win[comp.astype(bool)].mean() - win[ring].mean()) < 0.5 * cfg["glint_min_contrast"]:
                continue
            bw, bh = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
            if max(bw, bh) > 3 * max(1, min(bw, bh)):      # elongated streak, not a point reflection
                continue
            if best is None or area > stats[best, cv2.CC_STAT_AREA]:
                best = i
        if best is not None:
            gx, gy = cents[best]
            gdx, gdy = (gx - ccx) / R, (gy - ccy) / R
            glint_mask = cv2.dilate((lab == best).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            feats["glint_present"] = 1.0
            feats["hirschberg_ratio"] = float(math.hypot(gdx, gdy))
            extra.update({"glint_dx": float(gdx), "glint_dy": float(gdy)})
    if np.isnan(feats["glint_present"]):
        feats["glint_present"] = 0.0     # measured: no glint (H stays NaN = unavailable)

    # --- reflex intensity inside the pupil (glint removed) --------------------
    rmask = pupil_mask & ~glint_mask
    if rmask.sum() < 30:
        return feats, extra
    vals = win[rmask]
    mean = float(vals.mean())
    feats["reflex_mean"] = mean / 255.0
    feats["reflex_std"] = float(vals.std()) / 255.0
    feats["reflex_p10"] = float(np.percentile(vals, 10)) / 255.0
    feats["reflex_p90"] = float(np.percentile(vals, 90)) / 255.0
    ring_ok = ring_mask & ~glint_mask
    if ring_ok.sum() > 30:
        iris = float(win[ring_ok].mean())
        feats["reflex_iris_contrast"] = (mean - iris) / (iris + 1.0)

    uu, vv = u[rmask], v[rmask]
    # brightness gradient: least-squares plane  I = a + b*u + c*v
    A = np.stack([np.ones_like(uu), uu, vv], axis=1)
    coef, *_ = np.linalg.lstsq(A, vals, rcond=None)
    a = max(float(coef[0]), 1.0)
    feats["slope_x"] = float(coef[1]) / a
    feats["slope_y"] = float(coef[2]) / a
    feats["slope_mag"] = float(math.hypot(feats["slope_x"], feats["slope_y"]))

    # brightness-weighted centroid -> normalised reflex displacement
    wts = vals - vals.min()
    if wts.sum() > 0:
        feats["reflex_dx"] = float((wts * uu).sum() / wts.sum())
        feats["reflex_dy"] = float((wts * vv).sum() / wts.sum())
        feats["reflex_disp"] = float(math.hypot(feats["reflex_dx"], feats["reflex_dy"]))

    # angular sectors and radial rings (relative to pupil mean)
    ang = (np.degrees(np.arctan2(vv, uu)) + 360.0) % 360.0   # 0 = right, increases clockwise on screen
    sec = (ang // 45).astype(int)
    rr = rho[rmask]
    for i in range(8):
        m = sec == i
        feats[f"sector_{i}"] = float(vals[m].mean() / (mean + 1e-3)) if m.sum() > 5 else NAN
    for name, lo, hi in (("ring_inner", 0, 0.3), ("ring_middle", 0.3, 0.6), ("ring_outer", 0.6, 0.9)):
        m = (rr >= lo) & (rr < hi)
        feats[name] = float(vals[m].mean() / (mean + 1e-3)) if m.sum() > 5 else NAN

    # --- crescent detection -----------------------------------------------------
    feats["crescent_present"] = 0.0
    feats["crescent_area_frac"] = 0.0
    if float(vals.max() - vals.min()) >= cfg["crescent_min_contrast"]:
        t, _ = cv2.threshold(vals.astype(np.uint8).reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        bright = vals > t
        frac = float(bright.mean())
        lo_a, hi_a = cfg["crescent_area_range"]
        if lo_a <= frac <= hi_a and (~bright).sum() > 0:
            bdx, bdy = float(uu[bright].mean()), float(vv[bright].mean())
            off = math.hypot(bdx, bdy)
            contrast = float(vals[bright].mean() - vals[~bright].mean())
            if off >= cfg["crescent_min_offset"] and contrast >= cfg["crescent_min_contrast"]:
                dirx, diry = bdx / off, bdy / off
                proj = uu[bright] * dirx + vv[bright] * diry
                feats.update({
                    "crescent_present": 1.0,
                    "crescent_area_frac": frac,
                    "crescent_dx": bdx,
                    "crescent_dy": bdy,
                    "crescent_width": float(np.clip((0.9 - np.percentile(proj, 5)) / 1.8, 0, 1)),
                    "crescent_contrast": contrast / 255.0,
                })
    return feats, extra


def features_to_vector(feats):
    """dict -> numpy vector in FEATURE_NAMES order (NaN kept)."""
    return np.array([feats.get(k, NAN) for k in FEATURE_NAMES], dtype=np.float32)


def pixel_to_mm(pixels, distance_mm, focal_length_mm=25.0, pixel_pitch_um=3.45, image_scale=1.0):
    """Convert an image length in pixels to millimetres at the eye (thin-lens
    / similar-triangles model from the report, Module 3).

    distance_mm   : working distance from the VL53L1X ToF sensor
    focal_length  : lens focal length (report: 25 mm)
    pixel_pitch   : IMX296 pixel size = 3.45 um
    image_scale   : sensor pixels per image pixel. The IMX296 is 1456x1088; if
                    the frame was captured at 640x480 the ISP scaled it by
                    about 1456/640 = 2.275.
    Only valid on the real device - synthetic images have no physical scale.
    """
    if distance_mm is None or not np.isfinite(distance_mm) or distance_mm <= focal_length_mm:
        return NAN
    magnification = focal_length_mm / (distance_mm - focal_length_mm)
    return pixels * pixel_pitch_um * 1e-3 * image_scale / magnification


def fit_feature_stats(X):
    """Learn normalisation statistics from the TRAINING feature matrix only.
    X : (n_samples, n_features) with NaN for unavailable values."""
    import warnings
    X = np.asarray(X, dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN column -> handled below
        med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    filled = np.where(np.isnan(X), med, X)
    mean = filled.mean(axis=0)
    std = filled.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return {"median": med.tolist(), "mean": mean.tolist(), "std": std.tolist(),
            "feature_names": list(FEATURE_NAMES)}


def normalise_features(X, stats):
    """Unavailable (NaN) values -> training median, then z-score, then append
    one 0/1 'was unavailable' flag per feature. Output width = 2 x n_features.
    Used identically in Colab and on the Raspberry Pi."""
    X = np.asarray(X, dtype=np.float32)
    single = X.ndim == 1
    if single:
        X = X[None, :]
    med = np.asarray(stats["median"], np.float32)
    mean = np.asarray(stats["mean"], np.float32)
    std = np.asarray(stats["std"], np.float32)
    missing = np.isnan(X)
    filled = np.where(missing, med, X)
    out = np.concatenate([(filled - mean) / std, missing.astype(np.float32)], axis=1)
    out = np.clip(out, -10, 10).astype(np.float32)
    return out[0] if single else out
