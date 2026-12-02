"""
OcuSmart - hardware + AI integration
====================================

Adds AI screening to the EXISTING live GUI WITHOUT modifying it.

`eye_scanner_live.py` is your original hardware-control code, kept unchanged.
This file *subclasses* EyeScannerLive and adds:
  * a "CAPTURE & ANALYSE" button and a result panel,
  * FULL-RESOLUTION analysis capture (fix: pupil only ~19 px wide at 640x480;
    at the IMX296's native 1456x1088 it is ~43 px). The live preview keeps
    running at 640x480 / 30 fps; the camera switches to full resolution only
    for the few analysis frames and then switches back,
  * a pupil TRACKER that finds bright (glowing red-reflex) AND dark pupils
    (fix: the original overlay only looks for the darkest blob). It runs on
    the undistorted 640x480 frame, and the circle is drawn as an ellipse on
    the 480x270 display so the geometry is shown correctly,
  * optional IR-LED switching through the IRF520 MOSFET (GPIO),
  * saving of every capture + result (to build a REAL IMX296 dataset).

Workflow (matches the project spec)
  1. VL53L1X distance  -> existing background thread (self.current_distance)
  2. IR illumination   -> existing hardware / optional GPIO pin below
  3. IMX296 capture    -> full-resolution still frames
  4-7. preprocessing, red-reflex features, model, quality + confidence checks
                        -> OcuSmartPredictor.predict_eye_multi()  (worker thread)
  8. touchscreen       -> result labels (updated from the Tk main thread)

Run on the Pi:
    cd OcuSmart_AI/raspberry_pi
    python3 hardware_integration.py
"""

import json
import os
import queue
import sys
import threading
import time
import tkinter as tk

import cv2
import numpy as np
from PIL import Image, ImageTk

from eye_scanner_live import EyeScannerLive      # your original code (unchanged)
from inference import OcuSmartPredictor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from preprocessing.image_preprocessing import detect_pupil, to_single_channel  # noqa: E402

# ---------------- settings you may change ----------------
MODEL_DIR = os.path.join(HERE, "..", "models")
N_FRAMES = 3                       # frames averaged per screening
DISTANCE_RANGE_MM = (600, 800)     # same window as the existing "Locked" logic
IR_LED_GPIO = None                 # e.g. 17 if the IRF520 gate is wired to GPIO17; None = LEDs always on
SAVE_CAPTURES = True               # keep raw frames + results for validation / fine-tuning
CAPTURE_DIR = os.path.join(HERE, "captures")

# Fix 3 - full-resolution analysis frames
FULL_RES_CAPTURE = True
FULL_RES_SIZE = (1456, 1088)       # IMX296 native resolution
PREVIEW_SIZE = (640, 480)          # must match the configuration in eye_scanner_live.py
PREVIEW_FPS = 30

# Fix 4 - bright/dark pupil tracker for the live overlay
USE_NEW_TRACKER = True
TRACK_EVERY_N_FRAMES = 2           # run detection on every 2nd frame to keep the preview smooth
DISPLAY_SIZE = (480, 270)          # same as the original display resize

# Picamera2 "BGR888": for the MONOCHROME IMX296 all 3 channels are identical,
# so channel order does not matter. If you switch to a colour sensor and colours
# look swapped, set this to True.
SWAP_RB = False
# ----------------------------------------------------------

COLOURS = {"OK_Normal": "#00ff00", "OK": "#ff9900", "LOW_CONFIDENCE": "#ffff00", "RETAKE": "#ff4444"}
TRACK_CFG = {"detect_max_side": 320, "min_r_frac": 0.01, "max_r_frac": 0.25, "min_pupil_score": 0.25}


class OcuSmartApp(EyeScannerLive):
    def __init__(self, root):
        # Load the model BEFORE the GUI loop starts so the first capture is fast
        self.predictor = OcuSmartPredictor(MODEL_DIR)
        self.result_queue = queue.Queue()
        self.busy = False
        self.ir_led = None
        self._frame_count = 0
        self._last_pupil = None
        self._error_shown = False
        if IR_LED_GPIO is not None:
            try:
                from gpiozero import LED
                self.ir_led = LED(IR_LED_GPIO)
            except Exception as e:  # noqa: BLE001
                print(f"IR LED GPIO not available: {e}")

        super().__init__(root)   # original GUI, camera, ToF thread - unchanged

        self.btn_capture = tk.Button(self.frame_bottom, text="CAPTURE & ANALYSE",
                                     font=("Arial", 12, "bold"), bg="#0066cc", fg="white",
                                     width=18, command=self.capture_and_analyse)
        self.btn_capture.pack(side=tk.LEFT, padx=10)

        self.frame_result = tk.Frame(root, bg="#2d2d2d")
        self.frame_result.pack(fill=tk.X)
        self.lbl_result = tk.Label(self.frame_result, text="", font=("Arial", 16, "bold"),
                                   bg="#2d2d2d", fg="white")
        self.lbl_result.pack()
        self.lbl_detail = tk.Label(self.frame_result, text="", font=("Arial", 9),
                                   bg="#2d2d2d", fg="#cccccc", justify=tk.LEFT, wraplength=780)
        self.lbl_detail.pack()
        self.root.after(100, self._poll_results)

    # -------------------------------------------------------------
    # Fix 4: live preview with bright/dark pupil tracking.
    # Same steps as the original update_frame (capture, resize, FPS, distance
    # status, render, reschedule); only the pupil-finding part is different.
    # -------------------------------------------------------------
    def update_frame(self):
        if not USE_NEW_TRACKER:
            return super().update_frame()
        if not self.busy:
            try:
                full = self.picam2.capture_array()                # 640x480, undistorted
                frame = cv2.resize(full, DISPLAY_SIZE)

                current_time = time.time()
                fps = 1 / max(current_time - self.prev_time, 1e-6)
                self.prev_time = current_time
                self.lbl_fps.config(text=f"FPS: {fps:.1f}")

                dist = self.current_distance
                dist_color = (0, 255, 0)
                if self.is_tracking:
                    if DISTANCE_RANGE_MM[0] <= dist <= DISTANCE_RANGE_MM[1]:
                        self.lbl_status.config(text=f"Locked (Dist: {dist}mm)", fg="#00ff00")
                        dist_color = (0, 255, 0)
                    elif dist < DISTANCE_RANGE_MM[0]:
                        self.lbl_status.config(text=f"Too Close ({dist}mm)", fg="orange")
                        dist_color = (0, 165, 255)
                    else:
                        self.lbl_status.config(text=f"Too Far ({dist}mm)", fg="red")
                        dist_color = (0, 0, 255)

                    self._frame_count += 1
                    if self._frame_count % TRACK_EVERY_N_FRAMES == 0:
                        self._last_pupil = detect_pupil(to_single_channel(full, "red"), TRACK_CFG)
                    p = self._last_pupil
                    if p is not None:
                        sx = DISPLAY_SIZE[0] / full.shape[1]
                        sy = DISPLAY_SIZE[1] / full.shape[0]
                        c = (int(p["cx"] * sx), int(p["cy"] * sy))
                        axes = (int(p["r"] * sx) + 5, int(p["r"] * sy) + 5)
                        cv2.ellipse(frame, c, axes, 0, 0, 360, dist_color, 2)
                        cv2.circle(frame, c, 2, dist_color, -1)
                        cv2.line(frame, (c[0] - 15, c[1]), (c[0] + 15, c[1]), dist_color, 1)
                        cv2.line(frame, (c[0], c[1] - 15), (c[0], c[1] + 15), dist_color, 1)
                        cv2.putText(frame, f"X:{int(p['cx'])} Y:{int(p['cy'])} r:{p['r']:.0f}px {p['polarity']}",
                                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, dist_color, 2)
                    else:
                        cv2.putText(frame, "No pupil", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

                cv_img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                self.photo = ImageTk.PhotoImage(image=Image.fromarray(cv_img))
                self.lbl_video.config(image=self.photo)
                self.lbl_video.image = self.photo
            except Exception as e:  # noqa: BLE001
                if not self._error_shown:          # report once instead of hiding errors
                    print(f"Preview error: {e}")
                    self._error_shown = True
        self.root.after(15, self.update_frame)

    # -------------------------------------------------------------
    # Fix 3: full-resolution capture for analysis
    # -------------------------------------------------------------
    def _capture_frames(self):
        """Returns (frames, image_scale). image_scale = sensor px per image px."""
        if not FULL_RES_CAPTURE:
            return [self.picam2.capture_array() for _ in range(N_FRAMES)], FULL_RES_SIZE[0] / PREVIEW_SIZE[0]
        frames = []
        try:
            self.picam2.stop()
            still = self.picam2.create_still_configuration(main={"size": FULL_RES_SIZE, "format": "BGR888"})
            self.picam2.configure(still)
            self.picam2.start()
            for _ in range(N_FRAMES):
                frames.append(self.picam2.capture_array())
            scale = FULL_RES_SIZE[0] / frames[0].shape[1]
        except Exception as e:  # noqa: BLE001
            print(f"Full-resolution capture failed ({e}); using preview frames.")
            frames, scale = [], None
        finally:
            self._restore_preview()
        if not frames:
            frames = [self.picam2.capture_array() for _ in range(N_FRAMES)]
            scale = FULL_RES_SIZE[0] / PREVIEW_SIZE[0]
        return frames, scale

    def _restore_preview(self):
        """Back to the same preview mode that eye_scanner_live.py sets up."""
        try:
            self.picam2.stop()
            cfg = self.picam2.create_video_configuration(main={"size": PREVIEW_SIZE, "format": "BGR888"})
            self.picam2.configure(cfg)
            self.picam2.set_controls({"FrameRate": PREVIEW_FPS})
            self.picam2.start()
        except Exception as e:  # noqa: BLE001
            print(f"Could not restore preview mode: {e}")

    def capture_and_analyse(self):
        if self.busy:
            return
        dist = self.current_distance if self.tof_active else None
        if dist is not None and not (DISTANCE_RANGE_MM[0] <= dist <= DISTANCE_RANGE_MM[1]):
            self.lbl_result.config(text=f"ALIGN FIRST ({dist} mm)", fg="orange")
            self.lbl_detail.config(text=f"Move to {DISTANCE_RANGE_MM[0]}-{DISTANCE_RANGE_MM[1]} mm, then capture.")
            return
        self.busy = True               # also pauses the preview while the camera switches mode
        self.btn_capture.config(state=tk.DISABLED)
        self.lbl_result.config(text="ANALYSING...", fg="white")
        self.lbl_detail.config(text="")
        self.root.update_idletasks()

        try:
            if self.ir_led:
                self.ir_led.on()
                time.sleep(0.05)
            frames, scale = self._capture_frames()
            if SWAP_RB:
                frames = [f[:, :, ::-1] if f.ndim == 3 else f for f in frames]
            frames = [np.ascontiguousarray(f) for f in frames]
        except Exception as e:  # noqa: BLE001
            self._show_error(f"Camera capture failed: {e}")
            return
        finally:
            if self.ir_led:
                self.ir_led.off()

        # Inference in a worker thread so the GUI stays responsive
        threading.Thread(target=self._worker, args=(frames, dist, scale), daemon=True).start()

    def _worker(self, frames, dist, scale):
        try:
            res = self.predictor.predict_eye_multi(frames, distance_mm=dist, image_scale=scale)
            res["capture_resolution"] = f"{frames[0].shape[1]}x{frames[0].shape[0]}"
            if SAVE_CAPTURES:
                self._save(frames, res)
        except Exception as e:  # noqa: BLE001
            res = {"error": str(e)}
        self.result_queue.put(res)

    def _poll_results(self):
        try:
            while True:
                self._show_result(self.result_queue.get_nowait())
        except queue.Empty:
            pass
        if self.running:
            self.root.after(100, self._poll_results)

    def _show_result(self, res):
        self.busy = False
        self.btn_capture.config(state=tk.NORMAL)
        if "error" in res:
            self._show_error(res["error"])
            return
        status = res["status"]
        key = "OK_Normal" if (status == "OK" and res["predicted_class"] == "Normal") else status
        self.lbl_result.config(text=res["display_text"], fg=COLOURS.get(key, "white"))
        lines = []
        if res["class_probabilities"]:
            probs = "  ".join(f"{k}: {v*100:.0f}%" for k, v in res["class_probabilities"].items())
            lines.append(f"{probs}   |   confidence {res['confidence']*100:.0f}%")
        m = res["red_reflex_measurements"]
        if m.get("pupil_found"):
            d = m.get("refractive_power_dioptres")
            lines.append(f"Pupil r {m.get('pupil_radius_px', 0):.0f}px ({res.get('capture_resolution')})  "
                         f"crescent {int(m.get('crescent_present') or 0)}  H=d/r {m.get('hirschberg_ratio')}  "
                         + (f"est. {d:+.2f} D  " if d is not None else "")
                         + f"quality {res['image_quality']['status']}  time {res['inference_time_ms']['total_ms']} ms")
        lines.append(res["recommendation"])
        lines.append("Screening prototype - not a diagnosis.")
        self.lbl_detail.config(text="\n".join(lines))

    def _show_error(self, msg):
        self.busy = False
        self.btn_capture.config(state=tk.NORMAL)
        self.lbl_result.config(text="ERROR", fg="red")
        self.lbl_detail.config(text=msg)

    def _save(self, frames, res):
        os.makedirs(CAPTURE_DIR, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        for i, f in enumerate(frames):
            cv2.imwrite(os.path.join(CAPTURE_DIR, f"{stamp}_f{i}.png"), f)
        with open(os.path.join(CAPTURE_DIR, f"{stamp}_result.json"), "w") as fh:
            json.dump(res, fh, indent=2, default=str)


if __name__ == "__main__":
    root = tk.Tk()
    app = OcuSmartApp(root)
    root.mainloop()
