import tkinter as tk
from tkinter import ttk, messagebox
import json
import os
import glob
from datetime import datetime, timedelta
import threading
import time
from collections import defaultdict
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.dates as mdates

class CrowdManagementSystem:
    def __init__(self, root):
        self.root = root
        self.root.title("Crowd Management Analytics System")
        self.root.geometry("1400x900")
        self.root.configure(bg='#f0f0f0')
        
        # Data storage
        self.stations_data = {}
        self.crowd_data = {}
        self.historical_data = defaultdict(list)
        
        # Auto-refresh control
        self.auto_refresh = tk.BooleanVar(value=True)
        self.refresh_interval = 5  # seconds
        
        # Load initial data
        self.load_stations_master()
        self.setup_ui()
        self.start_auto_refresh()
        
    def load_stations_master(self):
        """Load the master stations configuration"""
        try:
            with open('bengaluru_stations.json', 'r') as f:
                data = json.load(f)
                self.stations_data = data.get('stations', {})
        except FileNotFoundError:
            messagebox.showerror("Error", "bengaluru_stations.json not found!")
        except json.JSONDecodeError as e:
            messagebox.showerror("Error", f"Error parsing bengaluru_stations.json: {e}")
    
    def load_crowd_data(self):
        """Load all crowd data from station JSON files"""
        self.crowd_data = {}
        
        # Find all station data files
        for station_name, station_info in self.stations_data.items():
            station_id = station_info['station_id']
            pattern = f"{station_id}_*.json"
            files = glob.glob(pattern)
            
            if files:
                # Use the most recent file
                latest_file = max(files, key=os.path.getctime)
                try:
                    with open(latest_file, 'r') as f:
                        data = json.load(f)
                        self.crowd_data[station_id] = data
                        
                        # Store historical data for analysis
                        timestamp = datetime.now()
                        for gate_id, gate_data in data.get('gates', {}).items():
                            key = f"{station_id}_{gate_id}"
                            self.historical_data[key].append({
                                'timestamp': timestamp,
                                'current_count': gate_data.get('current_count', 0),
                                'total_unique': gate_data.get('total_unique', 0),
                                'fall_incidents': gate_data.get('fall_incidents_today', 0)
                            })
                            
                            # Keep only last 50 data points
                            if len(self.historical_data[key]) > 50:
                                self.historical_data[key] = self.historical_data[key][-50:]
                                
                except (FileNotFoundError, json.JSONDecodeError) as e:
                    print(f"Error loading {latest_file}: {e}")
    
    def setup_ui(self):
        """Setup the user interface"""
        # Main frame
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Title
        title_label = ttk.Label(main_frame, text="Crowd Management Analytics", 
                               font=('Arial', 16, 'bold'))
        title_label.pack(pady=(0, 10))
        
        # Control frame
        control_frame = ttk.Frame(main_frame)
        control_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Auto-refresh checkbox
        ttk.Checkbutton(control_frame, text="Auto Refresh", 
                       variable=self.auto_refresh).pack(side=tk.LEFT)
        
        # Manual refresh button
        ttk.Button(control_frame, text="Refresh Now", 
                  command=self.refresh_data).pack(side=tk.LEFT, padx=(10, 0))
        
        # Last updated label
        self.last_updated_label = ttk.Label(control_frame, text="Last Updated: Never")
        self.last_updated_label.pack(side=tk.RIGHT)
        
        # Create notebook for tabs
        self.notebook = ttk.Notebook(main_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        
        # Overview tab
        self.create_overview_tab()
        
        # Station details tabs
        self.create_station_tabs()
        
        # Analytics tab
        self.create_analytics_tab()
        
        # Initial data load
        self.refresh_data()
    
    def create_overview_tab(self):
        """Create the overview tab"""
        overview_frame = ttk.Frame(self.notebook)
        self.notebook.add(overview_frame, text="System Overview")
        
        # Scrollable frame
        canvas = tk.Canvas(overview_frame, bg='white')
        scrollbar = ttk.Scrollbar(overview_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        self.overview_content = scrollable_frame
        
    def create_station_tabs(self):
        """Create individual station tabs"""
        self.station_frames = {}
        
        for station_name, station_info in self.stations_data.items():
            station_id = station_info['station_id']
            
            # Create tab for this station
            station_frame = ttk.Frame(self.notebook)
            self.notebook.add(station_frame, text=f"{station_name} ({station_id})")
            
            # Store reference
            self.station_frames[station_id] = station_frame
    
    def create_analytics_tab(self):
        """Create the analytics tab with charts"""
        analytics_frame = ttk.Frame(self.notebook)
        self.notebook.add(analytics_frame, text="Analytics & Trends")
        
        # Create matplotlib figure
        self.fig, ((self.ax1, self.ax2), (self.ax3, self.ax4)) = plt.subplots(2, 2, figsize=(12, 8))
        self.fig.suptitle('Crowd Analytics Dashboard', fontsize=14, fontweight='bold')
        
        # Embed matplotlib in tkinter
        self.canvas_analytics = FigureCanvasTkAgg(self.fig, analytics_frame)
        self.canvas_analytics.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
    def refresh_data(self):
        """Refresh all data and update displays"""
        self.load_crowd_data()
        self.update_overview()
        self.update_station_displays()
        self.update_analytics()
        
        self.last_updated_label.config(text=f"Last Updated: {datetime.now().strftime('%H:%M:%S')}")
    
    def update_overview(self):
        """Update the overview tab"""
        # Clear existing content
        for widget in self.overview_content.winfo_children():
            widget.destroy()
        
        # System summary
        summary_frame = ttk.LabelFrame(self.overview_content, text="System Summary", padding=10)
        summary_frame.pack(fill=tk.X, pady=(0, 10))
        
        total_people = sum(
            sum(gate.get('current_count', 0) for gate in station.get('gates', {}).values())
            for station in self.crowd_data.values()
        )
        
        total_unique = sum(
            sum(gate.get('total_unique', 0) for gate in station.get('gates', {}).values())
            for station in self.crowd_data.values()
        )
        
        total_incidents = sum(
            sum(gate.get('fall_incidents_today', 0) for gate in station.get('gates', {}).values())
            for station in self.crowd_data.values()
        )
        
        ttk.Label(summary_frame, text=f"Total Current Occupancy: {total_people}", 
                 font=('Arial', 12, 'bold')).pack(anchor=tk.W)
        ttk.Label(summary_frame, text=f"Total Unique Visitors Today: {total_unique}", 
                 font=('Arial', 12)).pack(anchor=tk.W)
        ttk.Label(summary_frame, text=f"Total Fall Incidents Today: {total_incidents}", 
                 font=('Arial', 12)).pack(anchor=tk.W)
        
        # Station status cards
        stations_frame = ttk.LabelFrame(self.overview_content, text="Station Status", padding=10)
        stations_frame.pack(fill=tk.BOTH, expand=True)
        
        row = 0
        col = 0
        for station_name, station_info in self.stations_data.items():
            station_id = station_info['station_id']
            station_data = self.crowd_data.get(station_id, {})
            
            # Create station card
            card_frame = ttk.Frame(stations_frame, relief=tk.RIDGE, borderwidth=2)
            card_frame.grid(row=row, column=col, padx=5, pady=5, sticky="nsew")
            
            # Station header
            header_frame = ttk.Frame(card_frame)
            header_frame.pack(fill=tk.X, padx=10, pady=5)
            
            ttk.Label(header_frame, text=station_name, 
                     font=('Arial', 11, 'bold')).pack(anchor=tk.W)
            ttk.Label(header_frame, text=f"ID: {station_id}", 
                     font=('Arial', 9)).pack(anchor=tk.W)
            
            # Status indicator
            status = station_data.get('processing_status', 'offline')
            status_color = {'in_progress': 'green', 'completed': 'blue', 'offline': 'red'}.get(status, 'gray')
            
            status_frame = ttk.Frame(card_frame)
            status_frame.pack(fill=tk.X, padx=10, pady=2)
            
            status_canvas = tk.Canvas(status_frame, width=12, height=12)
            status_canvas.pack(side=tk.LEFT)
            status_canvas.create_oval(2, 2, 10, 10, fill=status_color, outline=status_color)
            
            ttk.Label(status_frame, text=f"Status: {status}").pack(side=tk.LEFT, padx=(5, 0))
            
            # Gate summary
            gates_data = station_data.get('gates', {})
            if gates_data:
                for gate_id, gate_data in gates_data.items():
                    gate_frame = ttk.Frame(card_frame)
                    gate_frame.pack(fill=tk.X, padx=10, pady=2)
                    
                    ttk.Label(gate_frame, text=f"{gate_id}:", 
                             font=('Arial', 9, 'bold')).pack(side=tk.LEFT)
                    ttk.Label(gate_frame, 
                             text=f"Current: {gate_data.get('current_count', 0)}, "
                                  f"Unique: {gate_data.get('total_unique', 0)}").pack(side=tk.LEFT, padx=(5, 0))
            else:
                ttk.Label(card_frame, text="No data available", 
                         foreground='red').pack(padx=10, pady=5)
            
            col += 1
            if col >= 2:  # 2 columns per row
                col = 0
                row += 1
        
        # Configure grid weights
        for i in range(2):
            stations_frame.columnconfigure(i, weight=1)
    
    def update_station_displays(self):
        """Update individual station displays"""
        for station_id, frame in self.station_frames.items():
            self.update_station_display(station_id, frame)
    
    def update_station_display(self, station_id, frame):
        """Update display for a specific station"""
        # Clear existing content
        for widget in frame.winfo_children():
            widget.destroy()
        
        station_data = self.crowd_data.get(station_id, {})
        station_name = station_data.get('station_name', f'Station {station_id}')
        
        # Header
        header_frame = ttk.Frame(frame)
        header_frame.pack(fill=tk.X, padx=10, pady=10)
        
        ttk.Label(header_frame, text=station_name, 
                 font=('Arial', 14, 'bold')).pack(side=tk.LEFT)
        
        status = station_data.get('processing_status', 'offline')
        ttk.Label(header_frame, text=f"Status: {status}", 
                 font=('Arial', 10)).pack(side=tk.RIGHT)
        
        if not station_data:
            ttk.Label(frame, text="No data available for this station", 
                     font=('Arial', 12), foreground='red').pack(expand=True)
            return
        
        # Gates information
        gates_data = station_data.get('gates', {})
        
        # Create scrollable frame for gates
        canvas = tk.Canvas(frame, bg='white')
        scrollbar = ttk.Scrollbar(frame, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side="left", fill="both", expand=True, padx=10)
        scrollbar.pack(side="right", fill="y")
        
        for gate_id, gate_data in gates_data.items():
            self.create_gate_display(scrollable_frame, gate_id, gate_data, station_id)
    
    def create_gate_display(self, parent, gate_id, gate_data, station_id):
        """Create display for a specific gate"""
        gate_frame = ttk.LabelFrame(parent, text=f"Gate {gate_id}", padding=15)
        gate_frame.pack(fill=tk.X, pady=10)
        
        # Current metrics row
        metrics_frame = ttk.Frame(gate_frame)
        metrics_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Current count
        current_frame = ttk.Frame(metrics_frame)
        current_frame.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Label(current_frame, text="Current Occupancy", 
                 font=('Arial', 10, 'bold')).pack()
        ttk.Label(current_frame, text=str(gate_data.get('current_count', 0)), 
                 font=('Arial', 16, 'bold'), foreground='blue').pack()
        
        # Unique visitors
        unique_frame = ttk.Frame(metrics_frame)
        unique_frame.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Label(unique_frame, text="Unique Visitors Today", 
                 font=('Arial', 10, 'bold')).pack()
        ttk.Label(unique_frame, text=str(gate_data.get('total_unique', 0)), 
                 font=('Arial', 16, 'bold'), foreground='green').pack()
        
        # Fall incidents
        incidents_frame = ttk.Frame(metrics_frame)
        incidents_frame.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Label(incidents_frame, text="Fall Incidents Today", 
                 font=('Arial', 10, 'bold')).pack()
        incident_count = gate_data.get('fall_incidents_today', 0)
        color = 'red' if incident_count > 0 else 'gray'
        ttk.Label(incidents_frame, text=str(incident_count), 
                 font=('Arial', 16, 'bold'), foreground=color).pack()
        
        # Status and capacity analysis
        analysis_frame = ttk.Frame(gate_frame)
        analysis_frame.pack(fill=tk.X, pady=(10, 0))
        
        current_count = gate_data.get('current_count', 0)
        
        # Simple capacity analysis (assuming max capacity of 50 per gate)
        max_capacity = 50
        occupancy_rate = (current_count / max_capacity) * 100
        
        ttk.Label(analysis_frame, text=f"Occupancy Rate: {occupancy_rate:.1f}%").pack(anchor=tk.W)
        
        # Status indicator
        if occupancy_rate < 60:
            status_text = "Normal"
            status_color = "green"
        elif occupancy_rate < 80:
            status_text = "Moderate"
            status_color = "orange"
        else:
            status_text = "High Density"
            status_color = "red"
        
        status_label = ttk.Label(analysis_frame, text=f"Crowd Status: {status_text}")
        status_label.pack(anchor=tk.W)
        
        # Fall incidents history
        fall_history = gate_data.get('fall_history', [])
        if fall_history:
            incidents_frame = ttk.LabelFrame(gate_frame, text="Recent Fall Incidents", padding=10)
            incidents_frame.pack(fill=tk.X, pady=(10, 0))
            
            for incident in fall_history[-3:]:  # Show last 3 incidents
                incident_frame = ttk.Frame(incidents_frame)
                incident_frame.pack(fill=tk.X, pady=2)
                
                timestamp = incident.get('timestamp', 'Unknown')
                severity = incident.get('severity', 'unknown')
                detection_info = incident.get('detection_info', 'No details')
                
                ttk.Label(incident_frame, text=f"• {timestamp} - {severity.upper()}", 
                         font=('Arial', 9, 'bold')).pack(anchor=tk.W)
                ttk.Label(incident_frame, text=f"  {detection_info}", 
                         font=('Arial', 8)).pack(anchor=tk.W, padx=(10, 0))
    
    def update_analytics(self):
        """Update the analytics charts"""
        if not self.historical_data:
            return
        
        # Clear previous plots
        for ax in [self.ax1, self.ax2, self.ax3, self.ax4]:
            ax.clear()
        
        # Plot 1: Current occupancy trends
        self.ax1.set_title('Current Occupancy Trends')
        for key, data_list in self.historical_data.items():
            if len(data_list) > 1:
                timestamps = [d['timestamp'] for d in data_list]
                counts = [d['current_count'] for d in data_list]
                self.ax1.plot(timestamps, counts, label=key, marker='o', markersize=3)
        
        self.ax1.set_xlabel('Time')
        self.ax1.set_ylabel('Current Count')
        self.ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        self.ax1.tick_params(axis='x', rotation=45)
        
        # Plot 2: Total unique visitors
        self.ax2.set_title('Unique Visitors Accumulation')
        for key, data_list in self.historical_data.items():
            if len(data_list) > 1:
                timestamps = [d['timestamp'] for d in data_list]
                unique_counts = [d['total_unique'] for d in data_list]
                self.ax2.plot(timestamps, unique_counts, label=key, marker='s', markersize=3)
        
        self.ax2.set_xlabel('Time')
        self.ax2.set_ylabel('Total Unique')
        self.ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        self.ax2.tick_params(axis='x', rotation=45)
        
        # Plot 3: Fall incidents by station
        station_incidents = defaultdict(int)
        for station_data in self.crowd_data.values():
            station_id = station_data.get('station_id', 'Unknown')
            for gate_data in station_data.get('gates', {}).values():
                station_incidents[station_id] += gate_data.get('fall_incidents_today', 0)
        
        if station_incidents:
            stations = list(station_incidents.keys())
            incidents = list(station_incidents.values())
            colors = ['red' if inc > 0 else 'gray' for inc in incidents]
            
            self.ax3.bar(stations, incidents, color=colors)
            self.ax3.set_title('Fall Incidents by Station (Today)')
            self.ax3.set_xlabel('Station ID')
            self.ax3.set_ylabel('Incident Count')
        
        # Plot 4: Current occupancy by station
        station_occupancy = defaultdict(int)
        for station_data in self.crowd_data.values():
            station_id = station_data.get('station_id', 'Unknown')
            for gate_data in station_data.get('gates', {}).values():
                station_occupancy[station_id] += gate_data.get('current_count', 0)
        
        if station_occupancy:
            stations = list(station_occupancy.keys())
            occupancy = list(station_occupancy.values())
            
            self.ax4.bar(stations, occupancy, color='skyblue')
            self.ax4.set_title('Current Occupancy by Station')
            self.ax4.set_xlabel('Station ID')
            self.ax4.set_ylabel('Current Count')
        
        # Adjust layout and refresh
        self.fig.tight_layout()
        self.canvas_analytics.draw()
    
    def start_auto_refresh(self):
        """Start the auto-refresh thread"""
        def refresh_loop():
            while True:
                if self.auto_refresh.get():
                    try:
                        self.root.after(0, self.refresh_data)
                    except:
                        break
                time.sleep(self.refresh_interval)
        
        refresh_thread = threading.Thread(target=refresh_loop, daemon=True)
        refresh_thread.start()

def main():
    root = tk.Tk()
    app = CrowdManagementSystem(root)
    
    # Handle window closing
    def on_closing():
        root.quit()
        root.destroy()
    
    root.protocol("WM_DELETE_WINDOW", on_closing)
    root.mainloop()

if __name__ == "__main__":
    main()