"""
Smart Helmet Detection - YOLO Desktop Application
Supports:
1. Custom trained model (best.pt) or pre-trained YOLO
2. Live Webcam with Safety Violation Alert
3. Video File Analysis
4. Image Testing
"""

import os
import sys
import threading
import time
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import cv2
import numpy as np
from PIL import Image, ImageTk
from ultralytics import YOLO

class HelmetApp:
    def __init__(self, root):
        self.root = root
        self.root.title("🪖 Smart Helmet Detection System (YOLO)")
        self.root.geometry("1100x720")
        self.root.minsize(950, 600)
        self.root.configure(bg="#1e1e24")

        self.model = None
        self.model_path = ""
        self.running = False
        self.video_thread = None
        self.cap = None
        self.current_mode = None  # 'webcam', 'video', 'image'
        self.current_image = None

        # Try auto-detecting 'best.pt' in current folder
        default_model = "best.pt"
        if not os.path.exists(default_model):
            # check runs folder
            run_model = "runs/helmet_detect/yolo_helmet_model/weights/best.pt"
            if os.path.exists(run_model):
                default_model = run_model
            else:
                default_model = "yolov8n.pt"

        self.setup_ui(default_model)
        self.load_model(default_model)

    def setup_ui(self, initial_model_path):
        # Header
        header = tk.Frame(self.root, bg="#2b2d42", height=50)
        header.pack(fill=tk.X, side=tk.TOP)
        title_lbl = tk.Label(
            header,
            text="🪖 Smart Helmet Detection & Safety Compliance",
            font=("Segoe UI", 16, "bold"),
            fg="#edf2f4",
            bg="#2b2d42",
            padx=15,
            pady=10
        )
        title_lbl.pack(side=tk.LEFT)

        # Main Layout: Left Control Panel + Right Video/Image Display Canvas
        main_frame = tk.Frame(self.root, bg="#1e1e24")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)

        # --- LEFT PANEL (Controls) ---
        control_panel = tk.Frame(main_frame, bg="#2b2d42", width=320, padx=15, pady=15)
        control_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 15))
        control_panel.pack_propagate(False)

        # Section 1: Model Selection
        tk.Label(control_panel, text="1. YOLO Model (.pt)", font=("Segoe UI", 11, "bold"), fg="#8d99ae", bg="#2b2d42").pack(anchor=tk.W, pady=(0, 5))
        
        self.model_label_var = tk.StringVar(value=os.path.basename(initial_model_path))
        lbl_mname = tk.Label(control_panel, textvariable=self.model_label_var, font=("Consolas", 10), fg="#48cae4", bg="#1e1e24", wraplength=280, justify=tk.LEFT, padx=8, pady=6)
        lbl_mname.pack(fill=tk.X, pady=(0, 8))

        btn_browse_model = tk.Button(
            control_panel,
            text="📂 Load Model (.pt)",
            font=("Segoe UI", 10, "bold"),
            bg="#3a86ff",
            fg="white",
            relief=tk.FLAT,
            cursor="hand2",
            command=self.browse_model
        )
        btn_browse_model.pack(fill=tk.X, pady=(0, 20))

        # Section 2: Input Controls
        tk.Label(control_panel, text="2. Detection Mode", font=("Segoe UI", 11, "bold"), fg="#8d99ae", bg="#2b2d42").pack(anchor=tk.W, pady=(0, 8))

        self.btn_webcam = tk.Button(
            control_panel,
            text="🎥 Start Live Webcam",
            font=("Segoe UI", 10, "bold"),
            bg="#2a9d8f",
            fg="white",
            relief=tk.FLAT,
            cursor="hand2",
            pady=6,
            command=self.start_webcam
        )
        self.btn_webcam.pack(fill=tk.X, pady=(0, 8))

        self.btn_video = tk.Button(
            control_panel,
            text="🎬 Load Video File",
            font=("Segoe UI", 10, "bold"),
            bg="#e76f51",
            fg="white",
            relief=tk.FLAT,
            cursor="hand2",
            pady=6,
            command=self.load_video_file
        )
        self.btn_video.pack(fill=tk.X, pady=(0, 8))

        self.btn_image = tk.Button(
            control_panel,
            text="🖼️ Test on Image",
            font=("Segoe UI", 10, "bold"),
            bg="#7209b7",
            fg="white",
            relief=tk.FLAT,
            cursor="hand2",
            pady=6,
            command=self.test_image
        )
        self.btn_image.pack(fill=tk.X, pady=(0, 15))

        self.btn_stop = tk.Button(
            control_panel,
            text="⏹️ Stop Detection",
            font=("Segoe UI", 10, "bold"),
            bg="#d90429",
            fg="white",
            relief=tk.FLAT,
            state=tk.DISABLED,
            cursor="hand2",
            pady=6,
            command=self.stop_detection
        )
        self.btn_stop.pack(fill=tk.X, pady=(0, 20))

        # Section 3: Confidence Slider
        tk.Label(control_panel, text="3. Confidence Threshold", font=("Segoe UI", 11, "bold"), fg="#8d99ae", bg="#2b2d42").pack(anchor=tk.W, pady=(0, 4))
        self.conf_slider = tk.Scale(
            control_panel,
            from_=0.10,
            to=0.95,
            resolution=0.05,
            orient=tk.HORIZONTAL,
            bg="#2b2d42",
            fg="#edf2f4",
            highlightthickness=0,
            troughcolor="#1e1e24"
        )
        self.conf_slider.set(0.45)
        self.conf_slider.pack(fill=tk.X, pady=(0, 20))

        # Section 4: Live Stats Dashboard
        tk.Label(control_panel, text="4. Safety Dashboard", font=("Segoe UI", 11, "bold"), fg="#8d99ae", bg="#2b2d42").pack(anchor=tk.W, pady=(0, 6))

        stats_frame = tk.Frame(control_panel, bg="#1e1e24", padx=10, pady=10)
        stats_frame.pack(fill=tk.X)

        self.status_var = tk.StringVar(value="Status: Ready")
        self.status_lbl = tk.Label(stats_frame, textvariable=self.status_var, font=("Segoe UI", 10, "bold"), fg="#a8dadc", bg="#1e1e24")
        self.status_lbl.pack(anchor=tk.W, pady=2)

        self.helmet_count_var = tk.StringVar(value="With Helmet    : 0")
        tk.Label(stats_frame, textvariable=self.helmet_count_var, font=("Consolas", 10), fg="#2ec4b6", bg="#1e1e24").pack(anchor=tk.W, pady=2)

        self.no_helmet_count_var = tk.StringVar(value="Without Helmet : 0")
        tk.Label(stats_frame, textvariable=self.no_helmet_count_var, font=("Consolas", 10), fg="#e63946", bg="#1e1e24").pack(anchor=tk.W, pady=2)

        self.plates_count_var = tk.StringVar(value="Number Plates  : 0")
        tk.Label(stats_frame, textvariable=self.plates_count_var, font=("Consolas", 10), fg="#ffb703", bg="#1e1e24").pack(anchor=tk.W, pady=2)

        self.fps_var = tk.StringVar(value="FPS            : --")
        tk.Label(stats_frame, textvariable=self.fps_var, font=("Consolas", 10), fg="#f4a261", bg="#1e1e24").pack(anchor=tk.W, pady=2)

        # --- RIGHT DISPLAY (Canvas) ---
        display_frame = tk.Frame(main_frame, bg="#0d1117", bd=2, relief=tk.SOLID)
        display_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.canvas = tk.Label(display_frame, bg="#0d1117", text="Click 'Start Live Webcam', 'Load Video', or 'Test on Image' to begin.", font=("Segoe UI", 12), fg="#8b949e")
        self.canvas.pack(fill=tk.BOTH, expand=True)

    def load_model(self, path):
        try:
            self.model = YOLO(path)
            self.model_path = path
            self.model_label_var.set(os.path.basename(path))
            print(f"Model loaded successfully: {path}")
        except Exception as e:
            messagebox.showerror("Model Load Error", f"Failed to load YOLO model: {e}")

    def browse_model(self):
        file_path = filedialog.askopenfilename(
            title="Select YOLO Model (.pt)",
            filetypes=[("PyTorch Model Files", "*.pt"), ("All Files", "*.*")]
        )
        if file_path:
            self.load_model(file_path)

    def update_frame(self, cv_img):
        """Helper to render an OpenCV BGR image onto the Tkinter canvas."""
        canvas_width = max(self.canvas.winfo_width(), 640)
        canvas_height = max(self.canvas.winfo_height(), 480)

        h, w = cv_img.shape[:2]
        scale = min(canvas_width / w, canvas_height / h)
        new_w, new_h = int(w * scale), int(h * scale)

        resized = cv2.resize(cv_img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        rgb_img = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_img)
        img_tk = ImageTk.PhotoImage(image=pil_img)

        self.canvas.configure(image=img_tk, text="")
        self.canvas.image = img_tk

    def process_frame(self, frame):
        """Runs YOLO detection on a frame and returns annotated frame + counts."""
        conf_thresh = self.conf_slider.get()
        results = self.model(frame, conf=conf_thresh, verbose=False)[0]

        helmet_count = 0
        no_helmet_count = 0
        plates_count = 0

        for box in results.boxes:
            cls_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            class_name = self.model.names.get(cls_id, f"Class {cls_id}").lower()

            if "without" in class_name or "no" in class_name:
                color = (0, 0, 255)  # Red for violation
                label = f"NO HELMET ({confidence:.2f})"
                no_helmet_count += 1
            elif "helmet" in class_name:
                color = (0, 255, 0)  # Green for compliant
                label = f"HELMET ({confidence:.2f})"
                helmet_count += 1
            elif "plate" in class_name:
                color = (0, 215, 255)  # Yellow/Gold for Number Plate
                label = f"PLATE ({confidence:.2f})"
                plates_count += 1
            else:
                color = (255, 180, 0)
                label = f"{class_name.title()} ({confidence:.2f})"

            # Draw box & text
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            lbl_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(frame, (x1, max(y1 - 22, 0)), (x1 + lbl_size[0] + 6, max(y1, 22)), color, -1)
            cv2.putText(frame, label, (x1 + 3, max(y1 - 6, 16)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        return frame, helmet_count, no_helmet_count, plates_count

    def start_webcam(self):
        self.stop_detection()
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Webcam Error", "Cannot access webcam index 0. Make sure it is connected.")
            return

        self.running = True
        self.current_mode = "webcam"
        self.set_button_states(running=True)
        self.status_var.set("Status: Webcam Active")

        self.video_thread = threading.Thread(target=self._stream_loop, daemon=True)
        self.video_thread.start()

    def load_video_file(self):
        file_path = filedialog.askopenfilename(
            title="Select Video File",
            filetypes=[("Video Files", "*.mp4 *.avi *.mov *.mkv"), ("All Files", "*.*")]
        )
        if not file_path:
            return

        self.stop_detection()
        self.cap = cv2.VideoCapture(file_path)
        if not self.cap.isOpened():
            messagebox.showerror("Video Error", f"Cannot open video file: {file_path}")
            return

        self.running = True
        self.current_mode = "video"
        self.set_button_states(running=True)
        self.status_var.set("Status: Playing Video")

        self.video_thread = threading.Thread(target=self._stream_loop, daemon=True)
        self.video_thread.start()

    def _stream_loop(self):
        prev_time = time.time()

        while self.running and self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break

            curr_time = time.time()
            fps = 1.0 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
            prev_time = curr_time

            annotated_frame, h_count, nh_count, p_count = self.process_frame(frame)

            # Update stats variables in GUI thread safely
            self.root.after(0, self._update_stats_ui, h_count, nh_count, p_count, fps)
            self.root.after(0, self.update_frame, annotated_frame)

            # Slight delay to maintain smooth UI
            time.sleep(0.01)

        self.root.after(0, self.stop_detection)

    def _update_stats_ui(self, h_count, nh_count, p_count, fps):
        self.helmet_count_var.set(f"With Helmet    : {h_count}")
        self.no_helmet_count_var.set(f"Without Helmet : {nh_count}")
        self.plates_count_var.set(f"Number Plates  : {p_count}")
        self.fps_var.set(f"FPS            : {fps:.1f}")

        if nh_count > 0:
            self.status_var.set("⚠️ VIOLATION DETECTED!")
            self.status_lbl.configure(fg="#e63946")
        else:
            self.status_var.set("✅ ALL SAFE / COMPLIANT")
            self.status_lbl.configure(fg="#2ec4b6")

    def test_image(self):
        file_path = filedialog.askopenfilename(
            title="Select Image File",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp *.webp"), ("All Files", "*.*")]
        )
        if not file_path:
            return

        self.stop_detection()
        img = cv2.imread(file_path)
        if img is None:
            messagebox.showerror("Error", f"Failed to load image from: {file_path}")
            return

        t0 = time.time()
        annotated_img, h_count, nh_count, p_count = self.process_frame(img)
        elapsed = time.time() - t0
        fps = 1.0 / elapsed if elapsed > 0 else 0

        self._update_stats_ui(h_count, nh_count, p_count, fps)
        self.update_frame(annotated_img)
        self.status_var.set("Status: Image Analyzed")

    def stop_detection(self):
        self.running = False
        if self.cap:
            try:
                self.cap.release()
            except:
                pass
            self.cap = None

        self.set_button_states(running=False)
        self.status_var.set("Status: Stopped / Ready")
        self.status_lbl.configure(fg="#a8dadc")

    def set_button_states(self, running):
        if running:
            self.btn_webcam.config(state=tk.DISABLED)
            self.btn_video.config(state=tk.DISABLED)
            self.btn_image.config(state=tk.DISABLED)
            self.btn_stop.config(state=tk.NORMAL)
        else:
            self.btn_webcam.config(state=tk.NORMAL)
            self.btn_video.config(state=tk.NORMAL)
            self.btn_image.config(state=tk.NORMAL)
            self.btn_stop.config(state=tk.DISABLED)

    def on_closing(self):
        self.stop_detection()
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = HelmetApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()

