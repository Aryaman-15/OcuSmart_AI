"""
OcuSmart - image preprocessing
==============================

This module turns a raw eye image (from the dataset OR from the Sony IMX296
camera) into the standard input used by every OcuSmart model.

The SAME code runs in Kaggle (training) and on the Raspberry Pi
(inference). Keeping one copy of the preprocessing is what guarantees that the
model sees the same kind of image in both places.

Pipeline
--------
1. to_single_channel()  colour/BGR image  -> one grey channel
                         (the IMX296 in the report is MONOCHROME, so the model
                          must not rely on colour)
2. detect_pupil()       find pupil centre (cx, cy) and radius r
3. crop_pupil_roi()     cut a square around the pupil and resize it, so the
                         pupil always has the same size in the model input
                         (on the device the eye is small in a 640x480 frame)
4. quality_metrics()    sharpness / brightness / saturation numbers used by
                         the RETAKE IMAGE logic

Absolute intensities are NOT contrast-enhanced for the model input, because
red-reflex brightness and its distribution across the pupil carry the optical
information. CLAHE is only used internally to help find the pupil.

Only numpy + OpenCV are required.
"""

import math

import cv2
import numpy as np

DEFAULT_PREPROC_CONFIG = {
    "gray_mode": "red",        # "red" | "luminance" | "max"
    "img_size": 224,           # model input size (pixels)
    "crop_mode": "pupil",      # "pupil" = crop around detected pupil, "full" = whole image
    "roi_scale": 1.6,          # crop half-width = roi_scale * pupil radius
    "min_r_frac": 0.02,        # smallest pupil radius searched, fraction of image short side
    "max_r_frac": 0.48,        # largest pupil radius searched
    "min_pupil_score": 0.25,   # below this the pupil is reported as "not found"
    "detect_max_side": 400,    # image is downscaled to this size for pupil search (speed)
}


# --------------------------------------------------------------------------
# 1. Colour handling
# --------------------------------------------------------------------------
def to_single_channel(img, mode="red"):
    """Convert an image to a single uint8 grey channel.

    img  : numpy array, either HxW (grey), HxWx3 (OpenCV BGR) or HxWx4 (BGRA)
    mode : "red"       -> take the red channel. For visible-light red-reflex
                          images this is the channel that carries the reflex.
                          For the monochrome IMX296 (BGR888 with 3 identical
                          channels) it is identical to plain grey.
           "luminance" -> standard weighted grey conversion
           "max"       -> brightest channel per pixel
    """
    if img is None:
        raise ValueError("Image is None (file missing or unreadable).")
    img = np.asarray(img)
    if img.dtype != np.uint8:
        # e.g. 16-bit raw frames or float images
        img = img.astype(np.float32)
        hi = float(img.max()) if img.size else 1.0
        img = np.clip(img / (hi if hi > 0 else 1.0) * 255.0, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        return img
    if img.ndim == 3 and img.shape[2] == 1:
        return img[:, :, 0]
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Unsupported image shape {img.shape}")
    if mode == "red":
        return np.ascontiguousarray(img[:, :, 2])  # OpenCV order is B, G, R
    if mode == "max":
        return img.max(axis=2)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def apply_clahe(gray, clip=2.0, tiles=8):
    """Contrast Limited Adaptive Histogram Equalisation (used for detection only)."""
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(gray)


# --------------------------------------------------------------------------
# 2. Pupil detection
# --------------------------------------------------------------------------
def _boundary_score(img, cx, cy, r, img_std):
    """How strongly does a circle (cx, cy, r) look like a pupil edge?

    We sample the image just inside (0.8 r) and just outside (1.2 r) the circle
    at 72 angles. A real pupil boundary gives a consistent brightness jump all
    the way round (pupil darker OR brighter than the iris). This works for both
    a dark pupil and a glowing red-reflex pupil, and still works when only part
    of the pupil is lit by a crescent.
    """
    h, w = img.shape
    ang = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    xi = cx + 0.8 * r * np.cos(ang)
    yi = cy + 0.8 * r * np.sin(ang)
    xo = cx + 1.2 * r * np.cos(ang)
    yo = cy + 1.2 * r * np.sin(ang)
    ok = (xo >= 0) & (xo < w) & (yo >= 0) & (yo < h)
    if ok.mean() < 0.6:          # most of the outer ring is off-image
        return 0.0, "unknown"
    vin = img[yi[ok].astype(int).clip(0, h - 1), xi[ok].astype(int).clip(0, w - 1)].astype(np.float32)
    if np.median(vin) >= 235:    # saturated inside = specular glint, not a pupil
        return 0.0, "unknown"
    vout = img[yo[ok].astype(int), xo[ok].astype(int)].astype(np.float32)
    diff = vin - vout
    med = float(np.median(diff))
    if med == 0:
        return 0.0, "unknown"
    consistency = float(np.mean(np.sign(diff) == np.sign(med)))
    score = abs(med) / (img_std + 1e-3) * consistency
    return score, ("bright" if med > 0 else "dark")


def _contour_candidates(binary, min_r, max_r):
    cands = []
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        area = cv2.contourArea(c)
        if area < math.pi * min_r * min_r * 0.5:
            continue
        per = cv2.arcLength(c, True)
        if per <= 0:
            continue
        circ = 4 * math.pi * area / (per * per)
        (x, y), r = cv2.minEnclosingCircle(c)
        if circ > 0.55 and min_r <= r <= max_r:
            cands.append((x, y, r))
    return cands


def detect_pupil(gray, cfg=None):
    """Find the pupil. Returns a dict or None (= not found, never guessed).

    Returned dict: cx, cy, r (pixels, in the coordinates of `gray`),
                   score (higher = more confident), polarity ("bright" pupil
                   = visible reflex, "dark" pupil = no reflex), method.
    Three candidate generators are combined and the best-scoring circle wins:
      * Hough circle transform (as in the report, Module 2)
      * bright-blob threshold (glowing red-reflex pupil)
      * dark-blob threshold (the method used by the existing tracking code)
    """
    cfg = {**DEFAULT_PREPROC_CONFIG, **(cfg or {})}
    h0, w0 = gray.shape[:2]
    s = min(1.0, cfg["detect_max_side"] / float(max(h0, w0)))
    work = cv2.resize(gray, (max(1, int(w0 * s)), max(1, int(h0 * s))), interpolation=cv2.INTER_AREA) if s < 1 else gray
    h, w = work.shape
    short = min(h, w)
    min_r = max(3, int(cfg["min_r_frac"] * short))
    max_r = max(min_r + 2, int(cfg["max_r_frac"] * short))

    blur = cv2.GaussianBlur(work, (5, 5), 0)
    eq = apply_clahe(blur)
    img_std = float(blur.std())

    best = _best_circle(blur, eq, img_std, min_r, max_r, (0, 0))
    if best is None or best["score"] < cfg["min_pupil_score"]:
        return None

    # The iris edge is also a strong circle. The pupil is the INNERMOST
    # well-defined circle, so search once more inside the winner.
    for _ in range(1):
        x, y, r = best["cx"], best["cy"], best["r"]
        x0, y0 = int(max(0, x - r)), int(max(0, y - r))
        x1, y1 = int(min(w, x + r + 1)), int(min(h, y + r + 1))
        if x1 - x0 < 12 or y1 - y0 < 12:
            break
        inner = _best_circle(blur[y0:y1, x0:x1], eq[y0:y1, x0:x1], img_std,
                             max(3, int(0.25 * r)), int(0.8 * r), (x0, y0), full=blur)
        if (inner is None or inner["score"] < max(cfg["min_pupil_score"], 0.25 * best["score"])
                or math.hypot(inner["cx"] - x, inner["cy"] - y) > 0.5 * r):
            break
        best = inner

    best.update({"cx": best["cx"] / s, "cy": best["cy"] / s, "r": best["r"] / s})
    return best


def _best_circle(blur, eq, img_std, min_r, max_r, offset, full=None):
    """Generate circle candidates in `blur` and return the best-scoring one
    (coordinates shifted by `offset` into the full image `full`)."""
    if max_r <= min_r:
        return None
    short = min(blur.shape)
    ox, oy = offset
    full = blur if full is None else full
    cands = []
    circles = cv2.HoughCircles(eq, cv2.HOUGH_GRADIENT, dp=1.2, minDist=max(8, short // 4),
                               param1=100, param2=18, minRadius=min_r, maxRadius=max_r)
    if circles is not None:
        cands += [(float(x), float(y), float(r), "hough") for x, y, r in circles[0][:6]]
    _, b_hi = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cands += [(x, y, r, "bright_blob") for x, y, r in _contour_candidates(b_hi, min_r, max_r)]
    _, b_lo = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    cands += [(x, y, r, "dark_blob") for x, y, r in _contour_candidates(b_lo, min_r, max_r)]

    best = None
    for x, y, r, method in cands:
        score, pol = _boundary_score(full, x + ox, y + oy, r, img_std)
        if best is None or score > best["score"]:
            best = {"cx": x + ox, "cy": y + oy, "r": r, "score": float(score),
                    "polarity": pol, "method": method}
    return best


# --------------------------------------------------------------------------
# 3. Region of interest
# --------------------------------------------------------------------------
def crop_square(gray, cx, cy, half, out_size):
    """Square crop centred on (cx, cy) with half-width `half`, zero-padded at
    the borders, resized to out_size x out_size."""
    half = max(2, int(round(half)))
    pad = half + 2
    padded = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    x0 = int(round(cx)) - half + pad
    y0 = int(round(cy)) - half + pad
    crop = padded[y0:y0 + 2 * half, x0:x0 + 2 * half]
    interp = cv2.INTER_AREA if crop.shape[0] > out_size else cv2.INTER_LINEAR
    return cv2.resize(crop, (out_size, out_size), interpolation=interp)


def crop_pupil_roi(gray, pupil, cfg=None):
    cfg = {**DEFAULT_PREPROC_CONFIG, **(cfg or {})}
    return crop_square(gray, pupil["cx"], pupil["cy"], cfg["roi_scale"] * pupil["r"], cfg["img_size"])


def center_crop(gray, out_size):
    h, w = gray.shape
    return crop_square(gray, w / 2.0, h / 2.0, min(h, w) / 2.0, out_size)


# --------------------------------------------------------------------------
# 4. Image quality
# --------------------------------------------------------------------------
def quality_metrics(roi):
    """Simple, explainable quality numbers measured on the model input ROI."""
    roi = roi.astype(np.uint8)
    return {
        "sharpness": float(cv2.Laplacian(roi, cv2.CV_64F).var()),   # low = blurred / out of focus
        "mean_brightness": float(roi.mean()),                       # very low = under-exposed
        "saturated_frac": float(np.mean(roi >= 250)),               # high = over-exposed
        "dark_frac": float(np.mean(roi <= 5)),
        "dynamic_range": float(np.percentile(roi, 99) - np.percentile(roi, 1)),
    }


# --------------------------------------------------------------------------
# 5. One-call helper used by training AND by the Raspberry Pi
# --------------------------------------------------------------------------
def prepare_image(img, cfg=None):
    """Raw image (BGR / grey numpy array) -> everything the models need.

    Returns dict with:
      roi        uint8 (img_size x img_size) single-channel model input
      gray       full-resolution single-channel image
      pupil      pupil dict or None
      crop_used  "pupil" | "center" | "full"
      quality    dict from quality_metrics()
    """
    cfg = {**DEFAULT_PREPROC_CONFIG, **(cfg or {})}
    gray = to_single_channel(img, cfg["gray_mode"])
    pupil = detect_pupil(gray, cfg)
    if cfg["crop_mode"] == "pupil" and pupil is not None:
        roi = crop_pupil_roi(gray, pupil, cfg)
        used = "pupil"
    elif cfg["crop_mode"] == "pupil":
        roi = center_crop(gray, cfg["img_size"])   # fallback - flagged as such
        used = "center"
    else:
        roi = cv2.resize(gray, (cfg["img_size"], cfg["img_size"]), interpolation=cv2.INTER_AREA)
        used = "full"
    return {"roi": roi, "gray": gray, "pupil": pupil, "crop_used": used, "quality": quality_metrics(roi)}


def load_image(path):
    """Read an image file with OpenCV. Returns None if the file is corrupt."""
    data = np.fromfile(str(path), dtype=np.uint8)   # works with unicode paths too
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
