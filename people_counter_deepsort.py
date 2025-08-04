import os
import cv2
import numpy as np
import time
import tkinter as tk
from PIL import Image, ImageTk
from tkinter import filedialog
import threading
from ultralytics import YOLO

# Import DeepSORT dependencies
from deep_sort_realtime.deepsort_tracker import DeepSort

class PeopleCounterWithTracking:
    def __init__(self, root):
        self.root = root
        self.root.title("People Counter with YOLOv8 and DeepSORT")
        self.root.geometry("900x700")
        
        # Initialize variables
        self.video_path = None
        self.is_running = False
        self.processing_thread = None
        self.unique_persons = set()  # Store unique IDs
        
        # Load YOLOv8 model
        try:
            self.model = YOLO("yolov8n.pt")  # Load the small model by default
            print("YOLOv8 model loaded successfully!")
        except Exception as e:
            print(f"Error loading YOLOv8 model: {e}")
            print("Attempting to download YOLOv8 model...")
            self.model = YOLO("yolov8n")
        
        # Initialize DeepSORT tracker
        self.tracker = DeepSort(
            max_age=30,                      # Max frames to keep track of disappeared objects
            n_init=3,                        # Frames needed to confirm a track
            max_iou_distance=0.7,            # IOU threshold for matching
            max_cosine_distance=0.2,         # Feature similarity threshold
            nn_budget=100                    # Max size of appearance descriptors gallery
        )
        
        # Create UI elements
        self.create_widgets()
    
    def create_widgets(self):
        # Top frame for buttons
        top_frame = tk.Frame(self.root)
        top_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=10)
        
        # Button to select video
        self.select_btn = tk.Button(top_frame, text="Select Video", command=self.select_video)
        self.select_btn.pack(side=tk.LEFT, padx=5)
        
        # Button to start processing
        self.start_btn = tk.Button(top_frame, text="Start Processing", command=self.start_processing, state=tk.DISABLED)
        self.start_btn.pack(side=tk.LEFT, padx=5)
        
        # Button to stop processing
        self.stop_btn = tk.Button(top_frame, text="Stop", command=self.stop_processing, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=5)
        
        # Label to display video path
        self.path_label = tk.Label(top_frame, text="No video selected")
        self.path_label.pack(side=tk.LEFT, padx=20)
        
        # Create frame for statistics
        stats_frame = tk.Frame(self.root)
        stats_frame.pack(fill=tk.X, padx=10, pady=5)
        
        # Labels to display counts
        self.current_count_label = tk.Label(stats_frame, text="Current people count: 0", font=("Arial", 14))
        self.current_count_label.pack(side=tk.LEFT, padx=20)
        
        self.total_count_label = tk.Label(stats_frame, text="Total unique people: 0", font=("Arial", 14))
        self.total_count_label.pack(side=tk.LEFT, padx=20)
        
        # Canvas to display video
        self.canvas = tk.Canvas(self.root, bg="black")
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
    
    def select_video(self):
        self.video_path = filedialog.askopenfilename(
            title="Select a video file",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv")]
        )
        
        if self.video_path:
            self.path_label.config(text=os.path.basename(self.video_path))
            self.start_btn.config(state=tk.NORMAL)
    
    def start_processing(self):
        if not self.video_path or self.is_running:
            return
        
        self.is_running = True
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.unique_persons = set()  # Reset unique person counter
        
        # Start processing in a separate thread to keep UI responsive
        self.processing_thread = threading.Thread(target=self.process_video)
        self.processing_thread.daemon = True
        self.processing_thread.start()
    
    def stop_processing(self):
        self.is_running = False
        self.stop_btn.config(state=tk.DISABLED)
        self.start_btn.config(state=tk.NORMAL)
    
    def process_video(self):
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            print("Error: Could not open video.")
            self.stop_processing()
            return
        
        # Get video properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Resize canvas to match video dimensions (with constraints)
        canvas_width = min(800, width)
        canvas_height = int((canvas_width / width) * height)
        self.canvas.config(width=canvas_width, height=canvas_height)
        
        frame_count = 0
        
        while self.is_running:
            ret, frame = cap.read()
            
            if not ret:
                print("End of video reached.")
                self.stop_processing()
                break
            
            # Process every other frame to improve performance
            if frame_count % 2 == 0:
                # Step 1: Detect people using YOLOv8
                results = self.model.predict(frame, conf=0.4, classes=[0])  # Class 0 is person in COCO dataset
                
                # Step 2: Prepare detections for DeepSORT
                detections = []
                
                if results and len(results) > 0:
                    boxes = results[0].boxes
                    
                    for box in boxes:
                        if box.cls == 0:  # Class 0 is person in COCO dataset
                            # Get box coordinates
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            confidence = float(box.conf[0])
                            
                            # Calculate width and height for DeepSORT format
                            w = x2 - x1
                            h = y2 - y1
                            
                            # DeepSORT expects detections in format ([x1,y1,w,h], confidence, feature_vector)
                            # feature_vector can be None and DeepSORT will compute it
                            detection = ([x1, y1, w, h], confidence, None)
                            detections.append(detection)
                
                # Step 3: Update DeepSORT tracker with new detections
                if len(detections) > 0:
                    tracks = self.tracker.update_tracks(detections, frame=frame)
                    
                    current_people_count = 0
                    
                    # Step 4: Process tracking results
                    for track in tracks:
                        if not track.is_confirmed():
                            continue
                        
                        track_id = track.track_id
                        bbox = track.to_tlbr()  # Get bounding box in (top, left, bottom, right) format
                        x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
                        
                        # Add to unique persons set
                        self.unique_persons.add(track_id)
                        
                        # Count current people in frame
                        current_people_count += 1
                        
                        # Draw bounding box with ID
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        
                        # Add label with track ID
                        id_text = f"ID: {track_id}"
                        cv2.putText(frame, id_text, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                else:
                    current_people_count = 0
                
                # Get total unique count
                total_unique_count = len(self.unique_persons)
                
                # Display counts on the frame
                cv2.putText(
                    frame, 
                    f"Current count: {current_people_count}", 
                    (20, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    1, 
                    (0, 0, 255), 
                    2
                )
                
                cv2.putText(
                    frame, 
                    f"Total unique: {total_unique_count}", 
                    (20, 80), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    1, 
                    (0, 0, 255), 
                    2
                )
                
                # Print counts to terminal
                print(f"Frame {frame_count}: Current: {current_people_count}, Total unique: {total_unique_count}")
                
                # Update count labels in UI
                self.root.after(0, lambda current=current_people_count: self.current_count_label.config(
                    text=f"Current people count: {current}"))
                self.root.after(0, lambda total=total_unique_count: self.total_count_label.config(
                    text=f"Total unique people: {total}"))
                
                # Convert frame to tkinter format and display
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_resized = cv2.resize(frame_rgb, (canvas_width, canvas_height))
                img = Image.fromarray(frame_resized)
                img_tk = ImageTk.PhotoImage(image=img)
                
                # Keep a reference to prevent garbage collection
                self.img_tk = img_tk
                
                # Display on canvas
                self.canvas.create_image(0, 0, anchor=tk.NW, image=img_tk)
            
            frame_count += 1
            
            # Control the display speed
            time.sleep(0.03)
        
        cap.release()
        print("Video processing stopped.")

def main():
    # Install required packages if not already installed
    try:
        import deep_sort_realtime
    except ImportError:
        print("DeepSORT package not found. Please install it using:")
        print("pip install deep-sort-realtime")
        return
        
    # Create and run the tkinter app
    root = tk.Tk()
    app = PeopleCounterWithTracking(root)
    root.mainloop()

if __name__ == "__main__":
    main()