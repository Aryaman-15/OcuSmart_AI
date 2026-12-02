# OcuSmart AI – red-reflex screening model

Three-class screening (Normal / Myopia / Hyperopia) from red-reflex eye images, built for a
Raspberry Pi 4 + Sony IMX296 + 850 nm IR prototype.

> **Screening prototype only.** Not a medical device, not a diagnosis, no spectacle prescription.
> The model was trained on **synthetic** images. Its accuracy on real eyes is **unknown** until it is
> validated on real IMX296 captures with a reference measurement (autorefractor / retinoscopy).

## Folder structure
```
OcuSmart_AI/
├── OcuSmart_AI_Development.ipynb      training notebook (Kaggle / Kaggle)
├── models/
│   ├── final_model.tflite             deployed network (TFLite)
│   ├── ocusmart_config.json           class names, preprocessing, thresholds, feature statistics
│   ├── best_model.keras               best Keras network (for re-training / fine-tuning)
│   ├── model_A_mobilenetv2.keras, model_C_hybrid.keras, model_B_features.joblib
│   └── model_*_fp32/fp16/int8.tflite  all quantisation variants
├── preprocessing/image_preprocessing.py     grey conversion, pupil detection, ROI crop, quality metrics
├── feature_extraction/red_reflex_features.py  red-reflex optical/geometric features
├── calibration/dioptre_calibration.py  optional device calibration -> dioptre estimate
├── raspberry_pi/
│   ├── inference.py                   predict_eye() – AI only, no hardware
│   ├── hardware_integration.py        CAPTURE & ANALYSE, full-res capture, bright/dark pupil tracker
│   └── eye_scanner_live.py            ORIGINAL hardware code (unchanged)
├── evaluation/                        graphs, confusion matrices, CSV/JSON results
└── README.md
```

## Raspberry Pi set-up (64-bit Raspberry Pi OS)
```bash
# copy the whole OcuSmart_AI folder to the Pi, then:
sudo apt install -y python3-picamera2 python3-tk python3-pil.imagetk
pip install --break-system-packages numpy opencv-python-headless ai-edge-litert
#   (alternative runtime: pip install tflite-runtime)
#   only if ocusmart_config.json says "backend": "sklearn":  pip install scikit-learn joblib
pip install --break-system-packages vl53l1x gpiozero    # if not already installed

cd OcuSmart_AI/raspberry_pi
python3 inference.py --image test_eye.jpg      # AI test without hardware
python3 hardware_integration.py                # full GUI: align -> CAPTURE & ANALYSE
```
Training never runs on the Pi.

## predict_eye() output
```python
from inference import OcuSmartPredictor
p = OcuSmartPredictor("../models")
res = p.predict_eye(frame, distance_mm=720)   # frame = picam2.capture_array()
```
| key | meaning |
|---|---|
| `display_text` | NORMAL EYE DETECTED / MYOPIA DETECTED / HYPEROPIA DETECTED / RETAKE IMAGE / REFER FOR FURTHER EXAMINATION |
| `status` | OK, RETAKE (quality failed) or LOW_CONFIDENCE (below validated threshold) |
| `predicted_class` | class name, or `None` when no classification is given |
| `class_probabilities`, `confidence`, `confidence_threshold` | model output |
| `image_quality` | GOOD/POOR, list of issues, sharpness/brightness/saturation numbers |
| `red_reflex_measurements` | pupil, crescent, slope, displacement, Hirschberg ratio (unavailable = `null`) |
| `inference_time_ms` | preprocessing / model / total |
| `recommendation`, `disclaimer` | screening advice text |

`refractive_power_dioptres` is `null` until you calibrate the device (next section).

## Dioptre calibration (optional)
Reflex geometry → dioptres depends on your lens, LED offset, distance and sensor, so it must be measured
on the device. Capture 3–5 images per trial-lens step (e.g. −4 … +4 D) on a model eye or volunteers with
known prescriptions, write a CSV `image_path,dioptres,group`, then:
```bash
cd OcuSmart_AI/calibration
python3 dioptre_calibration.py --csv calib.csv --out ../models/dioptre_calibration.json
```
It prints cross-validated MAE/RMSE. Once `models/dioptre_calibration.json` exists, `predict_eye()` reports a
clipped screening estimate with its error. It is still not a prescription.

## Important limitations
1. **Synthetic training data.** High scores on generated images do not transfer automatically to real eyes.
2. **Modality gap.** The device records monochrome 850 nm images; the dataset may be visible-light colour.
   All models use one grey channel and IR-style augmentation, but NIR reflectance and contrast still differ.
   Best remedy: regenerate the dataset as greyscale 850 nm-style images and fine-tune on real captures.
3. **Dead zone.** Small refractive errors produce no crescent – "Normal" cannot be confirmed below a few dioptres
   with any photorefractor.
4. **Hirschberg ratio** describes eye alignment, not refractive power; it is only one feature.
5. **Pupil size in pixels.** `hardware_integration.py` captures analysis frames at full 1456×1088 resolution
   (pupil ≈ 43 px wide instead of ≈ 19 px) and then restores the preview. Each capture pauses the preview briefly
   while the camera switches mode. Set `FULL_RES_CAPTURE = False` to go back to preview-size frames.
6. Quality limits and the confidence threshold were derived from synthetic data – **recalibrate on real captures**.

## Building a real dataset
`hardware_integration.py` saves every capture and its result in `raspberry_pi/captures/`.
Label them with a reference measurement, arrange as `Real/Normal`, `Real/Myopia`, `Real/Hyperopia`
(with a subject id in the file name, e.g. `subj012_L_01.png`), and run Section 18 of the notebook.
