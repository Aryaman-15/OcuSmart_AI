"""
OcuSmart - Raspberry Pi inference
=================================

Loads the exported model + `ocusmart_config.json` and provides

    predict_eye(image, distance_mm=None)        -> result dict (one frame)
    predict_eye_multi(frames, distance_mm=None) -> result dict (averaged frames)

`image` is a numpy array exactly as returned by Picamera2.capture_array()
(or cv2.imread). No training happens here.

Command-line test:
    python3 inference.py --image some_eye.jpg
    python3 inference.py --image some_eye.jpg --model-dir ../models --distance 700

Install on the Pi (64-bit Raspberry Pi OS):
    pip install numpy opencv-python-headless ai-edge-litert
    # (older alternative: pip install tflite-runtime)
    # only if the selected backend is "sklearn": pip install scikit-learn joblib

THIS IS A SCREENING PROTOTYPE. It does not give a clinical diagnosis or a
spectacle prescription.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from preprocessing.image_preprocessing import prepare_image, load_image  # noqa: E402
from feature_extraction.red_reflex_features import (  # noqa: E402
    extract_red_reflex_features, features_to_vector, normalise_features, pixel_to_mm)

DISCLAIMER = ("Screening prototype only - not a clinical diagnosis or a spectacle "
              "prescription. Confirm all results with an eye-care professional.")

DISPLAY_TEXT = {"Normal": "NORMAL EYE DETECTED", "Myopia": "MYOPIA DETECTED",
                "Hyperopia": "HYPEROPIA DETECTED"}


def _load_interpreter(model_path, num_threads=4):
    """Find whichever TensorFlow Lite runtime is installed."""
    errors = []
    for mod in ("ai_edge_litert.interpreter", "tflite_runtime.interpreter"):
        try:
            m = __import__(mod, fromlist=["Interpreter"])
            return m.Interpreter(model_path=model_path, num_threads=num_threads)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{mod}: {e}")
    try:
        import tensorflow as tf
        return tf.lite.Interpreter(model_path=model_path, num_threads=num_threads)
    except Exception as e:  # noqa: BLE001
        errors.append(f"tensorflow: {e}")
    raise ImportError("No TensorFlow Lite runtime found. Install one with\n"
                      "  pip install ai-edge-litert\n" + "\n".join(errors))


class OcuSmartPredictor:
    def __init__(self, model_dir=None, num_threads=4):
        model_dir = model_dir or os.path.join(PROJECT_ROOT, "models")
        cfg_path = os.path.join(model_dir, "ocusmart_config.json")
        if not os.path.exists(cfg_path):
            raise FileNotFoundError(f"Config not found: {cfg_path}. Copy the 'models' folder "
                                    "exported from the Colab notebook.")
        with open(cfg_path) as f:
            self.cfg = json.load(f)
        self.classes = self.cfg["class_names"]
        self.preproc_cfg = self.cfg["preprocessing"]
        self.feature_cfg = self.cfg.get("feature_extraction", {})
        self.qt = self.cfg["quality_thresholds"]
        self.threshold = float(self.cfg["confidence_threshold"])
        self.backend = self.cfg["backend"]
        model_path = os.path.join(model_dir, self.cfg["model_file"])
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")

        # Optional: dioptre calibration made with calibration/dioptre_calibration.py
        self.dioptre_cal = None
        cal_path = os.path.join(model_dir, "dioptre_calibration.json")
        if os.path.exists(cal_path):
            from calibration.dioptre_calibration import load_calibration
            self.dioptre_cal = load_calibration(cal_path)

        if self.backend == "tflite":
            self.interp = _load_interpreter(model_path, num_threads)
            self.interp.allocate_tensors()
            self.inputs = self.interp.get_input_details()
            self.output = self.interp.get_output_details()[0]
        elif self.backend == "sklearn":
            import joblib
            self.sk_model = joblib.load(model_path)
        elif self.backend == "keras":           # used inside the Colab notebook for testing
            from tensorflow import keras
            self.keras_model = keras.models.load_model(model_path)
        else:
            raise ValueError(f"Unknown backend {self.backend}")

    # ------------------------------------------------------------------
    def _quality_check(self, prep, extra, distance_mm):
        q = dict(prep["quality"])
        issues = []
        t = self.qt
        if prep["pupil"] is None:
            issues.append("Pupil not detected")
        else:
            if prep["pupil"]["r"] < t.get("min_pupil_radius_px", 0):
                issues.append("Pupil too small in image (move closer / higher resolution)")
        if q["sharpness"] < t["min_sharpness"]:
            issues.append("Image blurred / out of focus")
        if q["mean_brightness"] < t["min_brightness"]:
            issues.append("Image too dark")
        if q["mean_brightness"] > t["max_brightness"]:
            issues.append("Image too bright")
        if q["saturated_frac"] > t["max_saturated_frac"]:
            issues.append("Over-exposed (saturated pixels)")
        if q["dynamic_range"] < t["min_dynamic_range"]:
            issues.append("Very low contrast")
        if distance_mm is not None:
            lo, hi = t.get("distance_range_mm", [600, 800])
            q["distance_mm"] = float(distance_mm)
            if not (lo <= distance_mm <= hi):
                issues.append(f"Distance {distance_mm:.0f} mm outside {lo}-{hi} mm")
            d_mm = extra.get("pupil_diameter_mm")
            if d_mm is not None and np.isfinite(d_mm):
                plo, phi = t.get("pupil_diameter_mm_range", [1.5, 9.0])
                if not (plo <= d_mm <= phi):
                    issues.append(f"Implausible pupil diameter {d_mm:.1f} mm")
        return {"status": "GOOD" if not issues else "POOR", "issues": issues,
                "metrics": {k: round(float(v), 4) for k, v in q.items()}}

    def _run_model(self, roi, feat_norm):
        if self.backend == "sklearn":
            return self.sk_model.predict_proba(feat_norm[None, :])[0].astype(np.float32)
        if self.backend == "keras":
            inp = {"image": roi.astype(np.float32)[None, :, :, None]}
            if len(self.keras_model.inputs) > 1:
                inp["features"] = feat_norm[None, :].astype(np.float32)
            return np.asarray(self.keras_model(inp, training=False))[0].astype(np.float32)
        for d in self.inputs:
            if "feature" in d["name"].lower() or len(d["shape"]) == 2:
                x = feat_norm[None, :].astype(np.float32)
            else:
                x = roi.astype(np.float32)[None, :, :, None]
            if d["dtype"] in (np.int8, np.uint8):
                scale, zp = d["quantization"]
                x = np.clip(np.round(x / scale + zp), np.iinfo(d["dtype"]).min,
                            np.iinfo(d["dtype"]).max)
            self.interp.set_tensor(d["index"], x.astype(d["dtype"]))
        self.interp.invoke()
        y = self.interp.get_tensor(self.output["index"])[0]
        if self.output["dtype"] in (np.int8, np.uint8):
            scale, zp = self.output["quantization"]
            y = (y.astype(np.float32) - zp) * scale
        y = np.asarray(y, np.float32)
        return y / max(float(y.sum()), 1e-6)

    def _analyse(self, image, distance_mm=None, image_scale=None):
        t0 = time.perf_counter()
        prep = prepare_image(image, self.preproc_cfg)
        feats, extra = extract_red_reflex_features(prep["gray"], prep["pupil"], self.feature_cfg)
        cal = self.cfg.get("camera_calibration", {})
        if image_scale is None:        # sensor pixels per image pixel (1.0 for full-resolution frames)
            image_scale = cal.get("image_scale", 1.0)
        if prep["pupil"] is not None and distance_mm is not None:
            extra["pupil_diameter_mm"] = pixel_to_mm(
                2 * prep["pupil"]["r"], distance_mm, cal.get("focal_length_mm", 25.0),
                cal.get("pixel_pitch_um", 3.45), image_scale)
        feat_norm = normalise_features(features_to_vector(feats), self.cfg["feature_stats"])
        t1 = time.perf_counter()
        quality = self._quality_check(prep, extra, distance_mm)
        probs = None
        t2 = t1
        if quality["status"] == "GOOD":
            probs = self._run_model(prep["roi"], feat_norm)
            t2 = time.perf_counter()
        meas = {k: (None if (isinstance(v, float) and not np.isfinite(v)) else
                    (round(v, 4) if isinstance(v, float) else v))
                for k, v in {**extra, **feats}.items()}
        meas["refractive_power_dioptres"] = None   # only filled in when a device calibration exists
        meas["refractive_power_note"] = "not calibrated (see calibration/dioptre_calibration.py)"
        if self.dioptre_cal is not None and quality["status"] == "GOOD":
            from calibration.dioptre_calibration import estimate_dioptres
            est = estimate_dioptres(feats, self.dioptre_cal)
            meas["refractive_power_dioptres"] = est["dioptres"]
            meas["refractive_power_note"] = est["note"]
        timing = {"preprocessing_ms": round((t1 - t0) * 1000, 1),
                  "model_ms": round((t2 - t1) * 1000, 1),
                  "total_ms": round((time.perf_counter() - t0) * 1000, 1)}
        return probs, quality, meas, timing

    def _decide(self, probs, quality, meas, timing, n_frames=1):
        res = {"predicted_class": None, "class_probabilities": None, "confidence": None,
               "confidence_threshold": self.threshold, "image_quality": quality,
               "red_reflex_measurements": meas, "inference_time_ms": timing,
               "frames_used": n_frames, "disclaimer": DISCLAIMER}
        if probs is None:
            res.update(status="RETAKE", display_text="RETAKE IMAGE",
                       recommendation="Image not usable: " + "; ".join(quality["issues"]))
            return res
        conf = float(np.max(probs))
        cls = self.classes[int(np.argmax(probs))]
        res["class_probabilities"] = {c: round(float(p), 4) for c, p in zip(self.classes, probs)}
        res["confidence"] = round(conf, 4)
        if conf < self.threshold:
            res.update(status="LOW_CONFIDENCE", display_text="REFER FOR FURTHER EXAMINATION",
                       recommendation=(f"Model not confident enough ({conf:.2f} < {self.threshold:.2f}). "
                                       "Retake once; if still uncertain, refer to an eye-care professional."))
            return res
        res["predicted_class"] = cls
        res["status"] = "OK"
        res["display_text"] = DISPLAY_TEXT.get(cls, cls.upper() + " DETECTED")
        if cls == "Normal":
            res["recommendation"] = "PASS - no refractive error flagged by screening."
        else:
            res["recommendation"] = f"REFER - signs consistent with {cls.lower()}; confirm with a full eye examination."
        return res

    # ------------------------------------------------------------------
    def predict_eye(self, image, distance_mm=None, image_scale=None):
        """Analyse ONE frame. Returns a dict (see README for all fields).
        image_scale: sensor pixels per image pixel (1.0 = full-resolution IMX296 frame);
                     None = value from ocusmart_config.json."""
        probs, quality, meas, timing = self._analyse(image, distance_mm, image_scale)
        return self._decide(probs, quality, meas, timing)

    def predict_eye_multi(self, frames, distance_mm=None, min_good_frames=1, image_scale=None):
        """Analyse several frames of the same eye and average the probabilities
        of the good-quality ones (report: multi-frame averaging / outlier rejection)."""
        results = [self._analyse(f, distance_mm, image_scale) for f in frames]
        good = [r for r in results if r[0] is not None]
        timing = {"total_ms": round(sum(r[3]["total_ms"] for r in results), 1),
                  "model_ms": round(sum(r[3]["model_ms"] for r in results), 1),
                  "preprocessing_ms": round(sum(r[3]["preprocessing_ms"] for r in results), 1)}
        if len(good) < min_good_frames:
            _, quality, meas, _ = results[0]
            return self._decide(None, quality, meas, timing, n_frames=0)
        probs = np.mean([r[0] for r in good], axis=0)
        return self._decide(probs, good[0][1], good[0][2], timing, n_frames=len(good))


_DEFAULT = None


def predict_eye(image, distance_mm=None, model_dir=None):
    """Module-level shortcut: predict_eye(image) as requested in the spec."""
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = OcuSmartPredictor(model_dir)
    return _DEFAULT.predict_eye(image, distance_mm)


def main():
    ap = argparse.ArgumentParser(description="OcuSmart single-image test")
    ap.add_argument("--image", required=True)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--distance", type=float, default=None, help="eye distance in mm (optional)")
    a = ap.parse_args()
    img = load_image(a.image)
    if img is None:
        sys.exit(f"Could not read image {a.image}")
    pred = OcuSmartPredictor(a.model_dir)
    pred.predict_eye(img, a.distance)            # warm-up run
    res = pred.predict_eye(img, a.distance)
    print("=" * 50)
    print(res["display_text"])
    print("=" * 50)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
