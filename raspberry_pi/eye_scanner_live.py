import tkinter as tk
import cv2
import time
import threading
from PIL import Image, ImageTk
import VL53L1X
from picamera2 import Picamera2

class EyeScannerLive:
    def __init__(self, root):
        self.root = root
        self.root.title("EyeScanner Pro - Live Sensor Integration")
        self.root.geometry("800x480")
        self.root.configure(bg="#2d2d2d")

        # --- TOP STATUS PANEL ---
        self.frame_top = tk.Frame(root, bg="#2d2d2d")
        self.frame_top.pack(fill=tk.X, pady=5)

        self.lbl_status = tk.Label(self.frame_top, text="System: IDLE", font=("Arial", 14, "bold"), bg="#2d2d2d", fg="white")
        self.lbl_status.pack(side=tk.LEFT, padx=20)

        self.lbl_fps = tk.Label(self.frame_top, text="FPS: 0.0", font=("Arial", 14, "bold"), bg="#2d2d2d", fg="#00ffff")
        self.lbl_fps.pack(side=tk.RIGHT, padx=20)

        # --- VIDEO FEED ---
        self.lbl_video = tk.Label(root, bg="black")
        self.lbl_video.pack(pady=5)

        # --- BOTTOM CONTROLS ---
        self.frame_bottom = tk.Frame(root, bg="#2d2d2d")
        self.frame_bottom.pack(fill=tk.X, pady=10)

        self.btn_align = tk.Button(self.frame_bottom, text="START TRACKING", font=("Arial", 12, "bold"), bg="green", fg="white", width=18, command=self.toggle_tracking)
        self.btn_align.pack(side=tk.LEFT, padx=20)

        # --- PICAMERA2 INITIALIZATION (Forced to 30 FPS) ---
        try:
            self.picam2 = Picamera2()
            config = self.picam2.create_video_configuration(main={"size": (640, 480), "format": "BGR888"})
            self.picam2.configure(config)
            self.picam2.set_controls({"FrameRate": 30})  # FIX 1: Force hardware to 30 FPS
            self.picam2.start()
        except Exception as e:
            print(f"Failed to start camera: {e}")
        
        # --- TOF SENSOR INITIALIZATION ---
        self.current_distance = 0
        try:
            self.tof = VL53L1X.VL53L1X(i2c_bus=1, i2c_address=0x29)
            self.tof.open()
            self.tof.start_ranging(2) # Medium range mode
            self.tof_active = True
        except Exception as e:
            print(f"Failed to start ToF sensor: {e}")
            self.tof_active = False
            self.lbl_status.config(text="ToF Error! Check Wiring.", fg="red")

        # FIX 2: Start background thread for ToF sensor so it doesn't freeze the video
        self.running = True
        self.tof_thread = threading.Thread(target=self.poll_tof_sensor)
        self.tof_thread.daemon = True
        self.tof_thread.start()

        self.is_tracking = False
        self.prev_time = time.time()
        
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.update_frame()

    def poll_tof_sensor(self):
        """Background thread that constantly reads distance without lagging the GUI"""
        while self.running:
            if self.tof_active:
                try:
                    self.current_distance = self.tof.get_distance()
                except:
                    pass
            time.sleep(0.05) # Rest for 50ms between reads to avoid spamming the I2C bus

    def toggle_tracking(self):
        self.is_tracking = not self.is_tracking
        if self.is_tracking:
            self.btn_align.config(text="STOP TRACKING", bg="red")
        else:
            self.btn_align.config(text="START TRACKING", bg="green")
            self.lbl_status.config(text="System: IDLE", fg="white")

    def update_frame(self):
        try:
            # Grab native frame directly into NumPy array
            frame = self.picam2.capture_array()
            frame = cv2.resize(frame, (480, 270))
            
            # FPS Calculation
            current_time = time.time()
            fps = 1 / (current_time - self.prev_time)
            self.prev_time = current_time
            self.lbl_fps.config(text=f"FPS: {fps:.1f}")

            # Instantly pull the latest distance from the background thread
            dist = self.current_distance
            dist_color = (0, 255, 0)
            
            if self.is_tracking:
                if 600 <= dist <= 800:
                    self.lbl_status.config(text=f"Locked (Dist: {dist}mm)", fg="#00ff00")
                    dist_color = (0, 255, 0)
                elif dist < 600:
                    self.lbl_status.config(text=f"Too Close ({dist}mm)", fg="orange")
                    dist_color = (0, 165, 255)
                else:
                    self.lbl_status.config(text=f"Too Far ({dist}mm)", fg="red")
                    dist_color = (0, 0, 255)

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                blurred = cv2.GaussianBlur(gray, (7, 7), 0)
                
                min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(blurred)
                _, thresh = cv2.threshold(blurred, min_val + 20, 255, cv2.THRESH_BINARY_INV)
                
                contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    c = max(contours, key=cv2.contourArea)
                    if cv2.contourArea(c) > 30:
                        (x, y), radius = cv2.minEnclosingCircle(c)
                        center = (int(x), int(y))
                        
                        cv2.circle(frame, center, int(radius) + 5, dist_color, 2)
                        cv2.circle(frame, center, 2, dist_color, -1)
                        cv2.line(frame, (center[0]-15, center[1]), (center[0]+15, center[1]), dist_color, 1)
                        cv2.line(frame, (center[0], center[1]-15), (center[0], center[1]+15), dist_color, 1)
                        cv2.putText(frame, f"X:{int(x)} Y:{int(y)}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, dist_color, 2)

            # RENDER TO TKINTER
            cv_img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(cv_img)
            self.photo = ImageTk.PhotoImage(image=pil_img)
            self.lbl_video.config(image=self.photo)
            self.lbl_video.image = self.photo
        except Exception as e:
            pass 
        
        self.root.after(15, self.update_frame)

    def on_closing(self):
        self.running = False # Stop the background thread cleanly
        if self.tof_active:
            self.tof.stop_ranging()
        try:
            self.picam2.stop()
        except:
            pass
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = EyeScannerLive(root)
    root.mainloop()
