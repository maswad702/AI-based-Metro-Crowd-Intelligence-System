import os
import cv2
import numpy as np
import time
import tkinter as tk
from PIL import Image, ImageTk
from tkinter import filedialog, ttk
import threading
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import mediapipe as mp
from collections import deque
import math
from datetime import datetime
import json
import uuid

pose_model = mp.solutions.pose.Pose(
    static_image_mode=False, 
    min_detection_confidence=0.7, 
    min_tracking_confidence=0.5,
    model_complexity=2
)

class StationManager:
    def __init__(self, master_json_path="bengaluru_stations.json"):
        self.master_json_path = master_json_path
        self.stations_data = self.load_master_json()
        self.active_sessions = {}
        
    def load_master_json(self):
        try:
            with open(self.master_json_path, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            default_data = {
                "stations": {
                    "Nadaprabhu_Kempegowda_Station_Majestic": {
                        "station_id": "ST001",
                        "gates": ["G1", "G2", "G3", "G4"]
                    },
                    "MG_Road": {
                        "station_id": "ST002",
                        "gates": ["G1", "G2"]
                    },
                    "Yeshwanthpur": {
                        "station_id": "ST003",
                        "gates": ["G1", "G2"]
                    }
                }
            }
            with open(self.master_json_path, 'w') as f:
                json.dump(default_data, f, indent=2)
            return default_data
    
    def get_stations(self):
        return list(self.stations_data["stations"].keys())
    
    def get_station_gates(self, station_name):
        if station_name in self.stations_data["stations"]:
            return self.stations_data["stations"][station_name]["gates"]
        return []
    
    def get_station_id(self, station_name):
        if station_name in self.stations_data["stations"]:
            return self.stations_data["stations"][station_name]["station_id"]
        return None
    
    def create_station_session(self, station_name, gate_id):
        station_id = self.get_station_id(station_name)
        if not station_id:
            return None
        
        session_id = str(uuid.uuid4())[:8]
        session_file = f"{station_id}_{session_id}.json"
        
        gates_status = {}
        for gate in self.get_station_gates(station_name):
            gates_status[gate] = {
                "status": "waiting",
                "timestamp": datetime.now().isoformat(),
                "current_count": 0,
                "total_unique": 0,
                "fall_incidents_today": 0,
                "last_updated": datetime.now().isoformat(),
                "fall_history": []
            }
        
        if gate_id in gates_status:
            gates_status[gate_id]["status"] = "in_progress"
        
        session_data = {
            "station_id": station_id,
            "station_name": station_name,
            "session_id": session_id,
            "processing_status": "in_progress",
            "active_gate": gate_id,
            "session_start": datetime.now().isoformat(),
            "gates": gates_status
        }
        
        with open(session_file, 'w') as f:
            json.dump(session_data, f, indent=2)
        
        self.active_sessions[f"{station_name}_{gate_id}"] = session_file
        return session_file
    
    def update_gate_data(self, session_file, gate_id, current_count, total_unique, fall_detected=False, detection_info=""):
        try:
            with open(session_file, 'r') as f:
                data = json.load(f)
            
            if gate_id in data["gates"]:
                data["gates"][gate_id]["current_count"] = current_count
                data["gates"][gate_id]["total_unique"] = total_unique
                data["gates"][gate_id]["last_updated"] = datetime.now().isoformat()
                
                if fall_detected:
                    incident_id = str(uuid.uuid4())[:8]
                    fall_incident = {
                        "incident_id": incident_id,
                        "timestamp": datetime.now().isoformat(),
                        "detection_info": detection_info,
                        "severity": "high" if "Body horizontal" in detection_info else "medium"
                    }
                    data["gates"][gate_id]["fall_history"].append(fall_incident)
                    data["gates"][gate_id]["fall_incidents_today"] += 1
            
            with open(session_file, 'w') as f:
                json.dump(data, f, indent=2)
                
        except Exception as e:
            print(f"Error updating gate data: {e}")
    
    def stop_session(self, session_file, gate_id):
        try:
            with open(session_file, 'r') as f:
                data = json.load(f)
            
            data["processing_status"] = "completed"
            data["session_end"] = datetime.now().isoformat()
            
            if gate_id in data["gates"]:
                data["gates"][gate_id]["status"] = "completed"
                data["gates"][gate_id]["last_updated"] = datetime.now().isoformat()
            
            with open(session_file, 'w') as f:
                json.dump(data, f, indent=2)
                
        except Exception as e:
            print(f"Error stopping session: {e}")

class FallDetectionAnalyzer:
    def __init__(self, window_size=10, fall_threshold_ratio=0.3):
        self.window_size = window_size
        self.fall_threshold_ratio = fall_threshold_ratio
        
        self.shoulder_heights = deque(maxlen=window_size)
        self.hip_heights = deque(maxlen=window_size)
        self.head_heights = deque(maxlen=window_size)
        self.body_angles = deque(maxlen=window_size)
        self.velocities = deque(maxlen=window_size)
        self.aspect_ratios = deque(maxlen=window_size)
        
        self.baseline_height = None
        self.fall_state = False
        self.fall_start_time = None
        self.recovery_counter = 0
        self.last_timestamp = time.time()
        
        self.last_fall_alert_time = 0
        self.fall_alert_cooldown = 2.0
        
        self.min_confidence = 0.5
        self.fall_duration_threshold = 1.5
        self.recovery_frames = 15
        
    def calculate_body_angle(self, landmarks):
        try:
            left_shoulder = landmarks[11]
            right_shoulder = landmarks[12]
            left_hip = landmarks[23]
            right_hip = landmarks[24]
            
            if not all([left_shoulder, right_shoulder, left_hip, right_hip]):
                return 0
            
            shoulder_mid = [(left_shoulder[0] + right_shoulder[0]) / 2,
                           (left_shoulder[1] + right_shoulder[1]) / 2]
            hip_mid = [(left_hip[0] + right_hip[0]) / 2,
                      (left_hip[1] + right_hip[1]) / 2]
            
            dx = shoulder_mid[0] - hip_mid[0]
            dy = shoulder_mid[1] - hip_mid[1]
            angle = abs(math.atan2(dx, abs(dy)) * 180 / math.pi)
            
            return angle
        except:
            return 0
    
    def calculate_aspect_ratio(self, landmarks):
        try:
            left_shoulder = landmarks[11]
            right_shoulder = landmarks[12]
            left_hip = landmarks[23]
            right_hip = landmarks[24]
            
            if not all([left_shoulder, right_shoulder, left_hip, right_hip]):
                return 0
            
            width = abs(right_shoulder[0] - left_shoulder[0])
            height = abs((left_shoulder[1] + right_shoulder[1]) / 2 - 
                        (left_hip[1] + right_hip[1]) / 2)
            
            if height > 0:
                return width / height
            return 0
        except:
            return 0
    
    def calculate_velocity(self, current_height, timestamp):
        if len(self.shoulder_heights) < 2:
            return 0
        
        dt = timestamp - self.last_timestamp
        if dt <= 0:
            return 0
        
        prev_height = list(self.shoulder_heights)[-2] if len(self.shoulder_heights) >= 2 else current_height
        velocity = (current_height - prev_height) / dt
        
        return velocity
    
    def establish_baseline(self, landmarks):
        try:
            if not landmarks[11] or not landmarks[12]:
                return
                
            shoulder_height = (landmarks[11][1] + landmarks[12][1]) / 2
            
            if self.baseline_height is None and len(self.shoulder_heights) >= self.window_size:
                heights = list(self.shoulder_heights)
                if max(heights) - min(heights) < 50:
                    self.baseline_height = np.mean(heights)
                    current_time = datetime.now().strftime("%H:%M:%S")
                    print(f"[{current_time}] ✅ BASELINE HEIGHT ESTABLISHED: {self.baseline_height:.1f} pixels")
        except:
            pass
    
    def print_fall_alert(self, detection_info):
        current_time = time.time()
        if current_time - self.last_fall_alert_time > self.fall_alert_cooldown:
            timestamp = datetime.now().strftime("%H:%M:%S")
            print("\n" + "🚨" * 30)
            print(f"⚠️  FALL DETECTED AT {timestamp}  ⚠️")
            print(f"Detection Criteria: {detection_info}")
            print(f"Duration: {current_time - self.fall_start_time:.1f}s" if self.fall_start_time else "")
            print("🚨" * 30 + "\n")
            self.last_fall_alert_time = current_time
    
    def detect_fall(self, landmarks, frame_height, timestamp):
        if not landmarks or len(landmarks) < 25:
            return False, "No landmarks detected"
        
        try:
            if not landmarks[11] or not landmarks[12] or not landmarks[0]:
                return False, "Key landmarks missing"
                
            shoulder_height = (landmarks[11][1] + landmarks[12][1]) / 2
            hip_height = (landmarks[23][1] + landmarks[24][1]) / 2 if landmarks[23] and landmarks[24] else shoulder_height
            head_height = landmarks[0][1]
            
            body_angle = self.calculate_body_angle(landmarks)
            aspect_ratio = self.calculate_aspect_ratio(landmarks)
            velocity = self.calculate_velocity(shoulder_height, timestamp)
            
            self.shoulder_heights.append(shoulder_height)
            self.hip_heights.append(hip_height)
            self.head_heights.append(head_height)
            self.body_angles.append(body_angle)
            self.velocities.append(velocity)
            self.aspect_ratios.append(aspect_ratio)
            
            self.establish_baseline(landmarks)
            
            if self.baseline_height is None:
                self.last_timestamp = timestamp
                return False, "Establishing baseline..."
            
            height_ratio = shoulder_height / self.baseline_height
            
            criteria_met = 0
            reasons = []
            
            if height_ratio > 1.4:
                criteria_met += 2
                reasons.append("Height drop")
            
            if len(self.velocities) >= 3:
                recent_velocities = list(self.velocities)[-3:]
                avg_velocity = np.mean(recent_velocities)
                if avg_velocity > 30:
                    criteria_met += 1
                    reasons.append("High velocity")
            
            if len(self.body_angles) >= 3:
                recent_angles = list(self.body_angles)[-3:]
                avg_angle = np.mean(recent_angles)
                if avg_angle > 45:
                    criteria_met += 1
                    reasons.append("Body horizontal")
            
            if len(self.aspect_ratios) >= 3:
                recent_ratios = list(self.aspect_ratios)[-3:]
                current_ratio = np.mean(recent_ratios)
                if len(self.aspect_ratios) >= self.window_size:
                    baseline_ratio = np.mean(list(self.aspect_ratios)[:5])
                    if current_ratio > baseline_ratio * 1.3:
                        criteria_met += 1
                        reasons.append("Aspect ratio change")
            
            if len(self.shoulder_heights) >= 5:
                recent_heights = list(self.shoulder_heights)[-5:]
                height_trend = np.mean(recent_heights[-3:]) - np.mean(recent_heights[:2])
                if height_trend > 0:
                    criteria_met += 1
                    reasons.append("Consistent descent")
            
            fall_detected = False
            
            if criteria_met >= 3:
                if not self.fall_state:
                    self.fall_state = True
                    self.fall_start_time = timestamp
                    fall_detected = True
                    self.print_fall_alert(", ".join(reasons))
                elif timestamp - self.fall_start_time < self.fall_duration_threshold:
                    fall_detected = True
                self.recovery_counter = 0
            else:
                if self.fall_state:
                    self.recovery_counter += 1
                    if self.recovery_counter > self.recovery_frames:
                        self.fall_state = False
                        self.fall_start_time = None
                        self.recovery_counter = 0
                        recovery_time = datetime.now().strftime("%H:%M:%S")
                        print(f"[{recovery_time}] ✅ Person recovered from fall")
                
                fall_detected = self.fall_state
            
            self.last_timestamp = timestamp
            
            reason_text = ", ".join(reasons) if reasons else "Normal posture"
            return fall_detected, reason_text
            
        except Exception as e:
            return False, f"Error in detection: {str(e)}"

def detectPose(frame, pose_model, connector_color=(0, 255, 0)):
    modified_frame = frame.copy()
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose_model.process(frame_rgb)
    height, width, _ = frame.shape
    landmarks = []
    
    if results.pose_landmarks:
        for landmark in results.pose_landmarks.landmark:
            if landmark.visibility > 0.5:
                landmarks.append((
                    int(landmark.x * width), 
                    int(landmark.y * height), 
                    landmark.z * width,
                    landmark.visibility
                ))
            else:
                landmarks.append(None)
        
        connections = mp.solutions.pose.POSE_CONNECTIONS
        for connection in connections:
            start_idx = connection[0]
            end_idx = connection[1]
            
            if (start_idx < len(landmarks) and end_idx < len(landmarks) and 
                landmarks[start_idx] is not None and landmarks[end_idx] is not None):
                
                start_point = (landmarks[start_idx][0], landmarks[start_idx][1])
                end_point = (landmarks[end_idx][0], landmarks[end_idx][1])
                
                cv2.line(modified_frame, start_point, end_point, connector_color, 2)
        
        for i, landmark in enumerate(landmarks):
            if landmark is not None:
                cv2.circle(modified_frame, (landmark[0], landmark[1]), 3, (255, 0, 0), -1)
    
    return modified_frame, landmarks

class IntegratedPeopleCounterPoseDetector:
    def __init__(self, root):
        self.root = root
        self.root.title("Integrated People Counter with Pose Detection and Station Management")
        self.root.geometry("1400x900")
        
        self.video_path = None
        self.is_running = False
        self.processing_thread = None
        self.unique_persons = set()
        self.fall_analyzer = FallDetectionAnalyzer()
        
        self.station_manager = StationManager()
        self.current_station = None
        self.current_gate = None
        self.session_file = None
        
        try:
            self.model = YOLO("yolov8n.pt")
            print("YOLOv8 model loaded successfully!")
        except Exception as e:
            print(f"Error loading YOLOv8 model: {e}")
            print("Attempting to download YOLOv8 model...")
            self.model = YOLO("yolov8n")
        
        self.tracker = DeepSort(
            max_age=30,
            n_init=3,
            max_iou_distance=0.7,
            max_cosine_distance=0.2,
            nn_budget=100
        )
        
        self.create_widgets()
        
        print("🏥 Integrated People Counter with Pose Detection and Station Management Started")
        print("=" * 50)
    
    def create_widgets(self):
        main_frame = tk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        config_frame = tk.LabelFrame(main_frame, text="Station Configuration", font=("Arial", 12, "bold"))
        config_frame.pack(fill=tk.X, pady=(0, 10))
        
        station_config_frame = tk.Frame(config_frame)
        station_config_frame.pack(fill=tk.X, padx=10, pady=10)
        
        tk.Label(station_config_frame, text="Station:", font=("Arial", 10)).pack(side=tk.LEFT, padx=5)
        self.station_var = tk.StringVar()
        self.station_combo = ttk.Combobox(station_config_frame, textvariable=self.station_var, 
                                         values=self.station_manager.get_stations(), state="readonly")
        self.station_combo.pack(side=tk.LEFT, padx=5)
        self.station_combo.bind("<<ComboboxSelected>>", self.on_station_selected)
        
        tk.Label(station_config_frame, text="Gate:", font=("Arial", 10)).pack(side=tk.LEFT, padx=(20, 5))
        self.gate_var = tk.StringVar()
        self.gate_combo = ttk.Combobox(station_config_frame, textvariable=self.gate_var, state="readonly")
        self.gate_combo.pack(side=tk.LEFT, padx=5)
        
        control_frame = tk.Frame(main_frame)
        control_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.select_btn = tk.Button(control_frame, text="Select Video", command=self.select_video)
        self.select_btn.pack(side=tk.LEFT, padx=5)
        
        self.webcam_btn = tk.Button(control_frame, text="Start Webcam", command=self.start_webcam)
        self.webcam_btn.pack(side=tk.LEFT, padx=5)
        
        self.start_btn = tk.Button(control_frame, text="Start Processing", command=self.start_processing, state=tk.DISABLED)
        self.start_btn.pack(side=tk.LEFT, padx=5)
        
        self.stop_btn = tk.Button(control_frame, text="Stop", command=self.stop_processing, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=5)
        
        self.path_label = tk.Label(control_frame, text="No video selected")
        self.path_label.pack(side=tk.LEFT, padx=20)
        
        stats_frame = tk.Frame(main_frame)
        stats_frame.pack(fill=tk.X, pady=5)
        
        self.current_count_label = tk.Label(stats_frame, text="Current people count: 0", font=("Arial", 14))
        self.current_count_label.pack(side=tk.LEFT, padx=20)
        
        self.total_count_label = tk.Label(stats_frame, text="Total unique people: 0", font=("Arial", 14))
        self.total_count_label.pack(side=tk.LEFT, padx=20)
        
        self.fall_status_label = tk.Label(stats_frame, text="Fall Status: Normal", font=("Arial", 14), fg="green")
        self.fall_status_label.pack(side=tk.LEFT, padx=20)
        
        self.session_info_label = tk.Label(stats_frame, text="Session: Not Started", font=("Arial", 12), fg="blue")
        self.session_info_label.pack(side=tk.LEFT, padx=20)
        
        self.canvas = tk.Canvas(main_frame, bg="black")
        self.canvas.pack(fill=tk.BOTH, expand=True, pady=10)
        
        self.info_label = tk.Label(main_frame, text="Detection Info: Ready", font=("Arial", 10), wraplength=600)
        self.info_label.pack(pady=5)
    
    def on_station_selected(self, event):
        selected_station = self.station_var.get()
        if selected_station:
            gates = self.station_manager.get_station_gates(selected_station)
            self.gate_combo['values'] = gates
            if gates:
                self.gate_combo.set(gates[0])
    
    def select_video(self):
        self.video_path = filedialog.askopenfilename(
            title="Select a video file",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv")]
        )
        
        if self.video_path:
            self.path_label.config(text=os.path.basename(self.video_path))
            self.start_btn.config(state=tk.NORMAL)
    
    def start_webcam(self):
        self.video_path = 0
        self.path_label.config(text="Webcam")
        self.start_btn.config(state=tk.NORMAL)
    
    def start_processing(self):
        if self.video_path is None or self.is_running:
            return
        
        if not self.station_var.get() or not self.gate_var.get():
            tk.messagebox.showerror("Error", "Please select both station and gate")
            return
        
        self.current_station = self.station_var.get()
        self.current_gate = self.gate_var.get()
        
        self.session_file = self.station_manager.create_station_session(self.current_station, self.current_gate)
        if not self.session_file:
            tk.messagebox.showerror("Error", "Failed to create station session")
            return
        
        self.is_running = True
        self.start_btn.config(state=tk.DISABLED)
        self.webcam_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.station_combo.config(state=tk.DISABLED)
        self.gate_combo.config(state=tk.DISABLED)
        
        self.unique_persons = set()
        self.fall_analyzer = FallDetectionAnalyzer()
        
        session_info = f"Station: {self.current_station} | Gate: {self.current_gate}"
        self.session_info_label.config(text=f"Session: {session_info}")
        
        self.processing_thread = threading.Thread(target=self.process_video)
        self.processing_thread.daemon = True
        self.processing_thread.start()
    
    def stop_processing(self):
        self.is_running = False
        self.stop_btn.config(state=tk.DISABLED)
        self.start_btn.config(state=tk.NORMAL)
        self.webcam_btn.config(state=tk.NORMAL)
        self.station_combo.config(state="readonly")
        self.gate_combo.config(state="readonly")
        
        if self.session_file and self.current_gate:
            self.station_manager.stop_session(self.session_file, self.current_gate)
        
        self.session_info_label.config(text="Session: Stopped")
        
        stop_time = datetime.now().strftime("%H:%M:%S")
        print(f"[{stop_time}] ⏹️  Monitoring stopped")
        print("=" * 50)
    
    def process_video(self):
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            print("Error: Could not open video.")
            self.stop_processing()
            return
        
        if self.video_path == 0:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
        
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        canvas_width = min(800, width)
        canvas_height = int((canvas_width / width) * height)
        self.canvas.config(width=canvas_width, height=canvas_height)
        
        frame_count = 0
        source_type = "Webcam" if self.video_path == 0 else "Video File"
        start_time = datetime.now().strftime("%H:%M:%S")
        print(f"[{start_time}] 📹 {source_type} started - Station: {self.current_station}, Gate: {self.current_gate}")
        
        while self.is_running:
            ret, frame = cap.read()
            
            if not ret:
                if self.video_path != 0:
                    print("End of video reached.")
                    self.stop_processing()
                break
            
            current_time = time.time()
            
            if frame_count % 2 == 0:
                display_frame = frame.copy()
                current_people_count = 0
                fall_detected = False
                pose_info = "No pose detected"
                detection_info = ""
                
                if width > 640:
                    scale = 640 / width
                    new_width = int(width * scale)
                    new_height = int(height * scale)
                    processing_frame = cv2.resize(frame, (new_width, new_height))
                else:
                    processing_frame = frame.copy()
                
                results = self.model.predict(processing_frame, conf=0.4, classes=[0])
                
                detections = []
                
                if results and len(results) > 0:
                    boxes = results[0].boxes
                    
                    for box in boxes:
                        if box.cls == 0:
                            if width > 640:
                                x1, y1, x2, y2 = map(int, box.xyxy[0])
                                x1 = int(x1 / scale)
                                y1 = int(y1 / scale)
                                x2 = int(x2 / scale)
                                y2 = int(y2 / scale)
                            else:
                                x1, y1, x2, y2 = map(int, box.xyxy[0])
                            
                            confidence = float(box.conf[0])
                            w = x2 - x1
                            h = y2 - y1
                            
                            detection = ([x1, y1, w, h], confidence, None)
                            detections.append(detection)
                
                if len(detections) > 0:
                    tracks = self.tracker.update_tracks(detections, frame=frame)
                    
                    for track in tracks:
                        if not track.is_confirmed():
                            continue
                        
                        track_id = track.track_id
                        bbox = track.to_tlbr()
                        x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
                        
                        self.unique_persons.add(track_id)
                        current_people_count += 1
                        
                        cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        id_text = f"ID: {track_id}"
                        cv2.putText(display_frame, id_text, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
                pose_frame, landmarks = detectPose(display_frame, pose_model, (0, 255, 0))
                display_frame = pose_frame
                
                if landmarks:
                    fall_detected, detection_info = self.fall_analyzer.detect_fall(
                        landmarks, frame.shape[0], current_time
                    )
                    pose_info = f"Pose: {detection_info}"
                    
                    if fall_detected:
                        display_frame, _ = detectPose(display_frame, pose_model, (0, 0, 255))
                
                total_unique_count = len(self.unique_persons)
                
                if self.session_file and self.current_gate:
                    self.station_manager.update_gate_data(
                        self.session_file, 
                        self.current_gate, 
                        current_people_count, 
                        total_unique_count, 
                        fall_detected, 
                        detection_info
                    )
                
                cv2.putText(display_frame, f"Station: {self.current_station}", (20, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(display_frame, f"Gate: {self.current_gate}", (20, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(display_frame, f"Current count: {current_people_count}", (20, 100), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.putText(display_frame, f"Total unique: {total_unique_count}", (20, 140), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                
                if fall_detected:
                    display_text = "⚠️ FALL DETECTED ⚠️"
                    text_size = cv2.getTextSize(display_text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)[0]
                    cv2.rectangle(display_frame, (10, 180), 
                                (text_size[0] + 30, text_size[1] + 220), (0, 0, 0), -1)
                    cv2.rectangle(display_frame, (10, 180), 
                                (text_size[0] + 30, text_size[1] + 220), (0, 0, 255), 3)
                    cv2.putText(display_frame, display_text, (20, 215), 
                              cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                    
                    timestamp_text = datetime.now().strftime("%H:%M:%S")
                    cv2.putText(display_frame, f"Time: {timestamp_text}", (20, 250), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                if self.fall_analyzer.baseline_height:
                    baseline_text = f"Baseline: {int(self.fall_analyzer.baseline_height)}px"
                    cv2.putText(display_frame, baseline_text, (10, frame.shape[0] - 40), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                    
                    if landmarks and landmarks[11] and landmarks[12]:
                        current_height = (landmarks[11][1] + landmarks[12][1]) / 2
                        height_text = f"Current: {int(current_height)}px"
                        cv2.putText(display_frame, height_text, (10, frame.shape[0] - 20), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                
                print(f"Frame {frame_count}: Station: {self.current_station}, Gate: {self.current_gate}, Current: {current_people_count}, Total unique: {total_unique_count}")
                
                self.root.after(0, lambda current=current_people_count: self.current_count_label.config(
                    text=f"Current people count: {current}"))
                self.root.after(0, lambda total=total_unique_count: self.total_count_label.config(
                    text=f"Total unique people: {total}"))
                
                fall_status = "FALL DETECTED!" if fall_detected else "Normal"
                fall_color = "red" if fall_detected else "green"
                self.root.after(0, lambda status=fall_status, color=fall_color: self.fall_status_label.config(
                    text=f"Fall Status: {status}", fg=color))
                
                self.root.after(0, lambda info=pose_info: self.info_label.config(
                    text=f"Detection Info: {info}"))
                
                frame_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                frame_resized = cv2.resize(frame_rgb, (canvas_width, canvas_height))
                img = Image.fromarray(frame_resized)
                img_tk = ImageTk.PhotoImage(image=img)
                
                self.img_tk = img_tk
                
                self.canvas.create_image(0, 0, anchor=tk.NW, image=img_tk)
            
            frame_count += 1
            time.sleep(0.03)
        
        cap.release()
        print("Video processing stopped.")

def main():
    try:
        import deep_sort_realtime
    except ImportError:
        print("DeepSORT package not found. Please install it using:")
        print("pip install deep-sort-realtime")
        return
    
    try:
        import mediapipe
    except ImportError:
        print("MediaPipe package not found. Please install it using:")
        print("pip install mediapipe")
        return
        
    root = tk.Tk()
    app = IntegratedPeopleCounterPoseDetector(root)
    root.mainloop()

if __name__ == "__main__":
    main()