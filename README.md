# 👁️ OcuSmart – AI-Based Red-Reflex Screening for a Low-Cost Portable Autorefractor

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21.0-orange) ![TFLite](https://img.shields.io/badge/Deploy-TensorFlow%20Lite-green) ![Raspberry Pi](https://img.shields.io/badge/Hardware-Raspberry%20Pi%204-c51a4a) ![Status](https://img.shields.io/badge/Status-Research%20prototype-yellow) ![Data](https://img.shields.io/badge/Training%20data-synthetic-lightgrey)

**Capstone project:** *Design and Development of a Low-Cost AI-Based Portable Autorefractor for Objective Eye Screening*
**Author:** Your Name · Your College / Department · December 2026

OcuSmart classifies an eye image into **Normal, Myopia, Hyperopia** by analysing the **red reflex** (eccentric photorefraction)
and runs fully offline on a **Raspberry Pi 4** with a **Sony IMX296** global-shutter camera and **850 nm IR** illumination.

> ⚠️ **Screening prototype – not a medical device.** Results are **not** a clinical diagnosis or a spectacle prescription.
> All metrics below were measured on **synthetic** images; performance on real eyes is **not yet validated**.

---

## 📌 Highlights
| | |
|---|---|
| 🏆 **Deployed model** | **A** – MobileNetV2 on pupil crop · TFLite **FP16** |
| 🎯 **Test accuracy (synthetic)** | **92.0%** · macro-F1 **0.920** · ROC-AUC **0.992** |
| 🛡️ **Confidence gate** | threshold **0.53** (chosen on validation data) → answers **96.4%** of test images with **93.6%** accuracy; the rest → *REFER* |
| 🔬 **Optics-aware** | 30 red-reflex features: crescent geometry, brightness slope, reflex displacement, sectors, Hirschberg ratio |
| ⚡ **Edge-ready** | Single-channel input (matches the monochrome IMX296), INT8/FP16/FP32 TFLite, `predict_eye()` API |

## 🧠 How it works
```mermaid
flowchart LR
    A[IMX296 frame<br/>850 nm IR] --> B[Single channel]
    B --> C[Pupil detection<br/>bright + dark pupil]
    C -->|not found| R[RETAKE IMAGE]
    C --> D[Pupil-centred ROI<br/>224x224]
    C --> E[Red-reflex features<br/>crescent · slope · displacement]
    D --> F[MobileNetV2 CNN]
    E --> G[Classical ML]
    D & E --> H[Hybrid fusion]
    F & G & H --> Q{Quality + confidence<br/>checks}
    Q -->|low quality| R
    Q -->|low confidence| S[REFER FOR FURTHER EXAMINATION]
    Q -->|ok| T[NORMAL / MYOPIA / HYPEROPIA]
```

**Optical principle.** In eccentric photorefraction, light from an LED beside the lens returns from the retina through the pupil.
A defocused eye shows a bright **crescent / brightness gradient**; its side relative to the LED distinguishes myopic from hyperopic
defocus and its size grows with the error. Small errors fall into a *dead zone* with no crescent.

**Design choices**
- **Grey input only** – the IMX296 is monochrome; the model must not rely on colour.
- **Pupil-centred crop** – the pupil has the same scale in every input, for synthetic data and camera frames alike.
- **Optics-safe augmentation** – no vertical flips/rotations (they would swap the myopia/hyperopia signal); IR-style tone changes simulate 850 nm imaging.
- **Leak-free evaluation** – subject-disjoint train/val/test split; model and threshold selection on **validation only**; test set used once.

## 📊 Dataset
| | |
|---|---|
| Source | Synthetic 850 nm IR eccentric-photorefraction images (OcuSmart generator) |
| Images used | **11183** (Normal: 3732, Myopia: 3745, Hyperopia: 3706) |
| Split (subject-disjoint) | train 7789 · val 1715 · test 1679 |
| Excluded | 82 images without a detectable pupil (would return RETAKE on the device) |
| Detected modality | visible-light colour |
| Shortcut check | trivial image statistics alone reach 51.1% (chance 33.3%) |

![Class-average pupil crops and differences from Normal – where the class information lives](evaluation/class_mean_differences.png)
*Class-average pupil crops and differences from Normal – where the class information lives*

![Automatic red-reflex analysis: pupil (green), crop (blue), crescent direction (magenta), glint (yellow)](evaluation/red_reflex_analysis_examples.png)
*Automatic red-reflex analysis: pupil (green), crop (blue), crescent direction (magenta), glint (yellow)*


## 🏁 Results

### Model comparison (validation set – used for model selection)
| Model | Approach | Val acc | Val macro-F1 | Recall Normal | Recall Myopia | Recall Hyperopia | ROC-AUC | Size (MB) | Latency (ms)* |
|---|---|---|---|---|---|---|---|---|---|
| **A** ⭐ | MobileNetV2 on pupil crop | 93.3% | 0.933 | 93.6% | 89.4% | 96.8% | 0.994 | 8.91 | 5.3 |
| **B** | SVM_RBF on red-reflex features | 92.3% | 0.923 | 93.2% | 87.5% | 96.1% | 0.988 | 0.94 | 0.5 |
| **C** | MobileNetV2 + red-reflex features (hybrid) | 93.3% | 0.933 | 97.0% | 87.5% | 95.4% | 0.993 | 9.59 | 5.4 |

*\*Latency of the deployment format measured on the notebook CPU; the Raspberry Pi 4 is slower – see `raspberry_pi/inference.py` timings.*
Selection rule: highest validation macro-F1; models within 1% count as equal and the smaller/faster one wins.

### Final held-out test set (used once)
| Model | Test acc | Test macro-F1 | Recall Normal | Recall Myopia | Recall Hyperopia | ROC-AUC |
|---|---|---|---|---|---|---|
| **A** ⭐ | 92.1% | 0.922 | 92.6% | 88.3% | 95.5% | 0.992 |
| **B** | 90.7% | 0.907 | 92.2% | 86.3% | 93.6% | 0.984 |
| **C** | 92.3% | 0.924 | 94.8% | 87.8% | 94.5% | 0.991 |

### Deployed model – per-class performance (test)
| Class | Precision | Recall (sensitivity) | F1 |
|---|---|---|---|
| Normal | 86.1% | 90.6% | 0.883 |
| Myopia | 92.9% | 90.1% | 0.914 |
| Hyperopia | 97.4% | 95.4% | 0.964 |

![Confusion matrix, ROC curves – deployed model, test set](evaluation/confusion_matrix.png)
*Confusion matrix, ROC curves – deployed model, test set*

![Training vs validation accuracy (dashed line = start of fine-tuning)](evaluation/training_accuracy.png)
*Training vs validation accuracy (dashed line = start of fine-tuning)*

![Training vs validation loss](evaluation/training_loss.png)
*Training vs validation loss*


### Screening safety: confidence threshold
![Risk–coverage curve – accuracy on answered images vs fraction answered](evaluation/risk_coverage_final_FP16_TFLite.png)
*Risk–coverage curve – accuracy on answered images vs fraction answered*

Images with confidence below **0.53** are not classified (*REFER FOR FURTHER EXAMINATION*); images failing the quality
checks (no pupil, blur, under/over-exposure, low contrast, implausible pupil size or distance) return *RETAKE IMAGE*.

### Edge optimisation (TensorFlow Lite)
| Format | Size (MB) | Val acc | Val macro-F1 | Agreement with Keras | Latency (ms)* |
|---|---|---|---|---|---|
| **FP32** | 8.91 | 93.3% | 0.933 | 100.0% | 4.2 |
| **FP16** ⭐ | 4.52 | 93.4% | 0.933 | 98.4% | 4.3 |
| **INT8** | 2.74 | 89.1% | 0.886 | 87.8% | 6.4 |

![Model size and validation macro-F1 per TFLite format](evaluation/quantisation_comparison.png)
*Model size and validation macro-F1 per TFLite format*


### Red-reflex feature analysis
![Red-reflex features by class](evaluation/feature_distributions.png)
*Red-reflex features by class*

![Which optical features the feature-based model relies on](evaluation/model_B_feature_importance.png)
*Which optical features the feature-based model relies on*

![Example predictions from predict_eye() (last panel: degraded image → RETAKE)](evaluation/prediction_examples.png)
*Example predictions from predict_eye() (last panel: degraded image → RETAKE)*


## 🔌 Hardware
| Component | Specification |
|---|---|
| Processor | Raspberry Pi 4 (4 GB) |
| Camera | Sony IMX296 1.6 MP global shutter (monochrome) |
| Illumination | 850 nm IR LEDs via IRF520 MOSFET |
| Distance | VL53L1X ToF (600–800 mm lock window) |
| Display | Touchscreen (Tkinter GUI) |
| Power | 18650 Li-ion / official 15 W supply |

## 🚀 Quick start on the Raspberry Pi
```bash
sudo apt install -y python3-picamera2 python3-tk python3-pil.imagetk
pip install --break-system-packages numpy opencv-python-headless ai-edge-litert vl53l1x gpiozero

cd raspberry_pi
python3 inference.py --image test_eye.png     # AI only
python3 hardware_integration.py               # full GUI: align → CAPTURE & ANALYSE
```
```python
from inference import OcuSmartPredictor
res = OcuSmartPredictor("../models").predict_eye(frame, distance_mm=720)
print(res["display_text"], res["class_probabilities"], res["image_quality"]["status"])
```
`predict_eye()` returns: predicted class, class probabilities, confidence, image-quality status, red-reflex measurements,
inference time and a screening recommendation.

## 📁 Repository structure
├── models/ final_model.tflite, ocusmart_config.json, Keras/joblib models, all TFLite variants
├── preprocessing/ grey conversion, pupil detection, ROI crop, quality metrics
├── feature_extraction/ red-reflex optical & geometric features
├── raspberry_pi/ inference.py · hardware_integration.py · eye_scanner_live.py (original GUI, unchanged)
├── calibration/ optional trial-lens calibration → dioptre estimate
└── evaluation/ all graphs, confusion matrices, CSV/JSON results (summary.json)


## ⚠️ Limitations
1. **Synthetic training data** – accuracy on real eyes is unknown until validated with a reference autorefractor/retinoscopy.
2. **Main error: mild myopia → Normal** – consistent with the photorefraction dead zone near the referral cut-off.
3. **No dioptre output** unless the device is calibrated with trial lenses (`calibration/dioptre_calibration.py`).
4. **Hirschberg ratio** reflects eye alignment, not refractive power; it is one feature among many.
5. Quality limits and the confidence threshold come from synthetic data and must be **recalibrated on real IMX296 captures**.

## 🗺️ Roadmap
- [ ] Collect real IMX296 images with reference refraction (subject IDs, ethics approval)
- [ ] Real-world validation and fine-tuning
- [ ] Trial-lens dioptre calibration
- [ ] Astigmatism (multi-meridian LEDs)
- [ ] Pi 4 latency benchmark of FP32 / FP16 / INT8

## 🙏 Acknowledgements
Eccentric photorefraction (Howland & Howland, 1974) · MobileNetV2 (Sandler et al., 2018) · TensorFlow / TFLite · OpenCV · scikit-learn.

---
*README generated automatically from the training run on 2026-12-02 09:06. All numbers come from `evaluation/`.*
