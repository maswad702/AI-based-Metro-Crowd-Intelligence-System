import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
import mediapipe as mp
import threading
import time
from collections import deque
import math
from datetime import datetime

class GaitAnalysisApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Gait Analysis System")
        self.root.geometry("1200x800")
        
        # MediaPipe setup
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        # Video capture
        self.cap = None
        self.is_recording = False
        self.video_source = 0  # Default webcam
        
        # Gait analysis variables
        self.left_foot_history = deque(maxlen=60)  # Store 60 frames of foot y-coordinates
        self.right_foot_history = deque(maxlen=60)
        self.stride_data = []
        self.abnormal_counter = 0
        self.abnormal_gait_flag = False
        self.current_stride = None
        
        # Tracking variables
        self.left_heel_strikes = []
        self.right_heel_strikes = []
        self.frame_count = 0
        
        self.setup_ui()
        
    def setup_ui(self):
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Control panel
        control_frame = ttk.LabelFrame(main_frame, text="Controls", padding="10")
        control_frame.grid(row=0, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))
        
        # Video source selection
        ttk.Label(control_frame, text="Video Source:").grid(row=0, column=0, padx=(0, 5))
        self.source_var = tk.StringVar(value="Webcam")
        source_combo = ttk.Combobox(control_frame, textvariable=self.source_var, 
                                   values=["Webcam", "Video File"], state="readonly")
        source_combo.grid(row=0, column=1, padx=(0, 10))
        source_combo.bind("<<ComboboxSelected>>", self.on_source_change)
        
        # File selection button (initially disabled)
        self.file_button = ttk.Button(control_frame, text="Select File", 
                                     command=self.select_video_file, state="disabled")
        self.file_button.grid(row=0, column=2, padx=(0, 10))
        
        # Control buttons
        self.start_button = ttk.Button(control_frame, text="Start Analysis", 
                                      command=self.start_analysis)
        self.start_button.grid(row=0, column=3, padx=(0, 5))
        
        self.stop_button = ttk.Button(control_frame, text="Stop", 
                                     command=self.stop_analysis, state="disabled")
        self.stop_button.grid(row=0, column=4, padx=(0, 5))
        
        # Reset button
        self.reset_button = ttk.Button(control_frame, text="Reset", 
                                      command=self.reset_analysis)
        self.reset_button.grid(row=0, column=5, padx=(0, 5))
        
        # Video display frame
        video_frame = ttk.LabelFrame(main_frame, text="Video Feed", padding="10")
        video_frame.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 10))
        
        # Canvas for video display
        self.canvas = tk.Canvas(video_frame, width=640, height=480, bg="black")
        self.canvas.pack()
        
        # Analysis panel
        analysis_frame = ttk.LabelFrame(main_frame, text="Gait Analysis", padding="10")
        analysis_frame.grid(row=1, column=1, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Status labels
        ttk.Label(analysis_frame, text="Analysis Status:").grid(row=0, column=0, sticky=tk.W, pady=(0, 5))
        self.status_label = ttk.Label(analysis_frame, text="Ready", foreground="green")
        self.status_label.grid(row=0, column=1, sticky=tk.W, pady=(0, 5))
        
        # Frame counter
        ttk.Label(analysis_frame, text="Frame Count:").grid(row=1, column=0, sticky=tk.W, pady=(0, 5))
        self.frame_label = ttk.Label(analysis_frame, text="0")
        self.frame_label.grid(row=1, column=1, sticky=tk.W, pady=(0, 5))
        
        # Abnormal counter
        ttk.Label(analysis_frame, text="Abnormal Counter:").grid(row=2, column=0, sticky=tk.W, pady=(0, 5))
        self.abnormal_label = ttk.Label(analysis_frame, text="0")
        self.abnormal_label.grid(row=2, column=1, sticky=tk.W, pady=(0, 5))
        
        # Gait flag
        ttk.Label(analysis_frame, text="Gait Status:").grid(row=3, column=0, sticky=tk.W, pady=(0, 5))
        self.gait_status_label = ttk.Label(analysis_frame, text="Normal", foreground="green")
        self.gait_status_label.grid(row=3, column=1, sticky=tk.W, pady=(0, 5))
        
        # Stride log
        ttk.Label(analysis_frame, text="Stride Log:").grid(row=4, column=0, columnspan=2, sticky=tk.W, pady=(10, 5))
        
        # Text widget for stride log with scrollbar
        log_frame = ttk.Frame(analysis_frame)
        log_frame.grid(row=5, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(0, 10))
        
        self.log_text = tk.Text(log_frame, height=15, width=50, wrap=tk.WORD)
        scrollbar = ttk.Scrollbar(log_frame, orient=tk.VERTICAL, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scrollbar.set)
        
        self.log_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S))
        
        # Clear log button
        ttk.Button(analysis_frame, text="Clear Log", 
                  command=self.clear_log).grid(row=6, column=0, columnspan=2, pady=(5, 0))
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=2)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(1, weight=1)
        analysis_frame.columnconfigure(1, weight=1)
        analysis_frame.rowconfigure(5, weight=1)
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)
    
    def on_source_change(self, event=None):
        if self.source_var.get() == "Video File":
            self.file_button.config(state="normal")
        else:
            self.file_button.config(state="disabled")
            self.video_source = 0
    
    def select_video_file(self):
        filename = filedialog.askopenfilename(
            title="Select Video File",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")]
        )
        if filename:
            self.video_source = filename
            messagebox.showinfo("File Selected", f"Selected: {filename}")
    
    def start_analysis(self):
        if self.is_recording:
            return
        
        try:
            self.cap = cv2.VideoCapture(self.video_source)
            if not self.cap.isOpened():
                raise Exception("Could not open video source")
            
            self.is_recording = True
            self.start_button.config(state="disabled")
            self.stop_button.config(state="normal")
            self.status_label.config(text="Analyzing...", foreground="orange")
            
            # Start video processing thread
            self.video_thread = threading.Thread(target=self.process_video)
            self.video_thread.daemon = True
            self.video_thread.start()
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to start analysis: {str(e)}")
            self.is_recording = False
    
    def stop_analysis(self):
        self.is_recording = False
        if self.cap:
            self.cap.release()
        
        self.start_button.config(state="normal")
        self.stop_button.config(state="disabled")
        self.status_label.config(text="Stopped", foreground="red")
    
    def reset_analysis(self):
        self.stop_analysis()
        
        # Reset all tracking variables
        self.left_foot_history.clear()
        self.right_foot_history.clear()
        self.stride_data.clear()
        self.abnormal_counter = 0
        self.abnormal_gait_flag = False
        self.current_stride = None
        self.left_heel_strikes.clear()
        self.right_heel_strikes.clear()
        self.frame_count = 0
        
        # Reset UI
        self.frame_label.config(text="0")
        self.abnormal_label.config(text="0")
        self.gait_status_label.config(text="Normal", foreground="green")
        self.status_label.config(text="Ready", foreground="green")
        self.clear_log()
        
        # Clear canvas
        self.canvas.delete("all")
    
    def clear_log(self):
        self.log_text.delete(1.0, tk.END)
    
    def log_stride(self, stride_info):
        timestamp = datetime.now().strftime("%H:%M:%S")
        log_entry = f"[{timestamp}] {stride_info}\n"
        
        self.log_text.insert(tk.END, log_entry)
        self.log_text.see(tk.END)
        self.root.update_idletasks()
    
    def calculate_angle(self, p1, p2, p3):
        """Calculate angle between three points"""
        if any(p is None for p in [p1, p2, p3]):
            return None
        
        # Vector from p2 to p1
        v1 = np.array([p1[0] - p2[0], p1[1] - p2[1]])
        # Vector from p2 to p3
        v2 = np.array([p3[0] - p2[0], p3[1] - p2[1]])
        
        # Calculate angle
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        cos_angle = np.clip(cos_angle, -1.0, 1.0)  # Handle numerical errors
        angle = np.arccos(cos_angle)
        
        return np.degrees(angle)
    
    def detect_heel_strike(self, foot_history):
        """Detect heel strike as local minima in foot y-coordinate"""
        if len(foot_history) < 5:
            return False
        
        # Convert to list for easier indexing
        history = list(foot_history)
        
        # Check if current position is a local minimum
        current_idx = len(history) - 1
        if current_idx < 2:
            return False
        
        current_y = history[current_idx]
        prev_y = history[current_idx - 1]
        prev_prev_y = history[current_idx - 2]
        
        # Local minimum detection: current < previous and previous > previous-previous
        return current_y < prev_y and prev_y > prev_prev_y
    
    def analyze_stride(self, left_knee_angle, right_knee_angle):
        """Analyze stride and classify as normal or abnormal"""
        if left_knee_angle is None or right_knee_angle is None:
            return None
        
        # Calculate range of motion for each knee
        left_rom = abs(left_knee_angle)
        right_rom = abs(right_knee_angle)
        
        # Classification criteria
        smaller_rom = min(left_rom, right_rom)
        larger_rom = max(left_rom, right_rom)
        
        is_abnormal = smaller_rom < 7.0 or larger_rom > 35.0
        
        stride_info = {
            'left_angle': left_knee_angle,
            'right_angle': right_knee_angle,
            'left_rom': left_rom,
            'right_rom': right_rom,
            'smaller_rom': smaller_rom,
            'larger_rom': larger_rom,
            'is_abnormal': is_abnormal
        }
        
        return stride_info
    
    def process_video(self):
        while self.is_recording and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break
            
            self.frame_count += 1
            
            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process frame with MediaPipe
            results = self.pose.process(rgb_frame)
            
            # Draw pose landmarks
            if results.pose_landmarks:
                self.mp_draw.draw_landmarks(
                    frame, results.pose_landmarks, self.mp_pose.POSE_CONNECTIONS)
                
                # Extract relevant landmarks
                landmarks = results.pose_landmarks.landmark
                h, w, _ = frame.shape
                
                # Get foot and knee landmarks
                left_heel = None
                right_heel = None
                left_knee = None
                right_knee = None
                left_hip = None
                right_hip = None
                
                if landmarks[self.mp_pose.PoseLandmark.LEFT_HEEL.value].visibility > 0.5:
                    left_heel = (
                        int(landmarks[self.mp_pose.PoseLandmark.LEFT_HEEL.value].x * w),
                        int(landmarks[self.mp_pose.PoseLandmark.LEFT_HEEL.value].y * h)
                    )
                
                if landmarks[self.mp_pose.PoseLandmark.RIGHT_HEEL.value].visibility > 0.5:
                    right_heel = (
                        int(landmarks[self.mp_pose.PoseLandmark.RIGHT_HEEL.value].x * w),
                        int(landmarks[self.mp_pose.PoseLandmark.RIGHT_HEEL.value].y * h)
                    )
                
                if landmarks[self.mp_pose.PoseLandmark.LEFT_KNEE.value].visibility > 0.5:
                    left_knee = (
                        int(landmarks[self.mp_pose.PoseLandmark.LEFT_KNEE.value].x * w),
                        int(landmarks[self.mp_pose.PoseLandmark.LEFT_KNEE.value].y * h)
                    )
                
                if landmarks[self.mp_pose.PoseLandmark.RIGHT_KNEE.value].visibility > 0.5:
                    right_knee = (
                        int(landmarks[self.mp_pose.PoseLandmark.RIGHT_KNEE.value].x * w),
                        int(landmarks[self.mp_pose.PoseLandmark.RIGHT_KNEE.value].y * h)
                    )
                
                if landmarks[self.mp_pose.PoseLandmark.LEFT_HIP.value].visibility > 0.5:
                    left_hip = (
                        int(landmarks[self.mp_pose.PoseLandmark.LEFT_HIP.value].x * w),
                        int(landmarks[self.mp_pose.PoseLandmark.LEFT_HIP.value].y * h)
                    )
                
                if landmarks[self.mp_pose.PoseLandmark.RIGHT_HIP.value].visibility > 0.5:
                    right_hip = (
                        int(landmarks[self.mp_pose.PoseLandmark.RIGHT_HIP.value].x * w),
                        int(landmarks[self.mp_pose.PoseLandmark.RIGHT_HIP.value].y * h)
                    )
                
                # Track foot positions
                if left_heel:
                    self.left_foot_history.append(left_heel[1])
                if right_heel:
                    self.right_foot_history.append(right_heel[1])
                
                # Detect heel strikes
                left_strike = self.detect_heel_strike(self.left_foot_history) if left_heel else False
                right_strike = self.detect_heel_strike(self.right_foot_history) if right_heel else False
                
                # Calculate knee angles if all points are available
                left_knee_angle = None
                right_knee_angle = None
                
                if all(p is not None for p in [left_hip, left_knee, left_heel]):
                    left_knee_angle = self.calculate_angle(left_hip, left_knee, left_heel)
                
                if all(p is not None for p in [right_hip, right_knee, right_heel]):
                    right_knee_angle = self.calculate_angle(right_hip, right_knee, right_heel)
                
                # Analyze stride on heel strikes
                if (left_strike or right_strike) and left_knee_angle and right_knee_angle:
                    stride_analysis = self.analyze_stride(left_knee_angle, right_knee_angle)
                    
                    if stride_analysis:
                        # Update abnormal counter
                        if stride_analysis['is_abnormal']:
                            self.abnormal_counter += 1
                        else:
                            self.abnormal_counter = max(0, self.abnormal_counter - 1)
                        
                        # Set abnormal gait flag
                        if self.abnormal_counter >= 3:
                            self.abnormal_gait_flag = True
                        
                        # Log stride
                        stride_num = len(self.stride_data) + 1
                        status = "abnormal" if stride_analysis['is_abnormal'] else "normal"
                        
                        log_message = (f"Stride #{stride_num}: "
                                     f"L={stride_analysis['left_angle']:.1f}°, "
                                     f"R={stride_analysis['right_angle']:.1f}° → "
                                     f"{status} (counter={self.abnormal_counter})")
                        
                        self.log_stride(log_message)
                        self.stride_data.append(stride_analysis)
                
                # Draw additional info on frame
                if left_strike:
                    cv2.circle(frame, left_heel, 10, (0, 255, 0), -1)
                    cv2.putText(frame, "L-STRIKE", (left_heel[0] - 30, left_heel[1] - 20),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
                if right_strike:
                    cv2.circle(frame, right_heel, 10, (0, 0, 255), -1)
                    cv2.putText(frame, "R-STRIKE", (right_heel[0] - 30, right_heel[1] - 20),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            
            # Handle case where landmarks are not detected properly
            else:
                error_msg = "Unable to detect pose landmarks properly"
                self.log_stride(f"Frame {self.frame_count}: {error_msg}")
            
            # Update UI
            self.root.after(0, self.update_ui_elements)
            
            # Display frame
            self.display_frame(frame)
            
            # Control frame rate
            time.sleep(0.033)  # ~30 FPS
        
        # Cleanup when done
        self.root.after(0, self.stop_analysis)
    
    def update_ui_elements(self):
        """Update UI elements from video processing thread"""
        self.frame_label.config(text=str(self.frame_count))
        self.abnormal_label.config(text=str(self.abnormal_counter))
        
        if self.abnormal_gait_flag:
            self.gait_status_label.config(text="ABNORMAL", foreground="red")
        else:
            self.gait_status_label.config(text="Normal", foreground="green")
    
    def display_frame(self, frame):
        """Display frame on canvas"""
        # Resize frame to fit canvas
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()
        
        if canvas_width > 1 and canvas_height > 1:
            frame_resized = cv2.resize(frame, (canvas_width, canvas_height))
            
            # Convert to RGB and then to PhotoImage
            frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
            from PIL import Image, ImageTk
            
            image = Image.fromarray(frame_rgb)
            photo = ImageTk.PhotoImage(image)
            
            # Update canvas
            self.canvas.delete("all")
            self.canvas.create_image(canvas_width//2, canvas_height//2, image=photo)
            self.canvas.image = photo  # Keep a reference
    
    def __del__(self):
        if self.cap:
            self.cap.release()

def main():
    root = tk.Tk()
    app = GaitAnalysisApp(root)
    
    def on_closing():
        app.stop_analysis()
        root.destroy()
    
    root.protocol("WM_DELETE_WINDOW", on_closing)
    root.mainloop()

if __name__ == "__main__":
    main()