import tkinter as tk
from tkinter import ttk, messagebox
import json
import os
import glob
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTk
import pandas as pd

class SafetyMonitoringSystem:
    def __init__(self, root):
        self.root = root
        self.root.title("Safety Monitoring Analytics System")
        self.root.geometry("1400x900")
        self.root.configure(bg='#f0f0f0')
        
        self.stations_data = {}
        self.station_files = {}
        self.safety_metrics = {}
        
        self.load_data()
        self.create_widgets()
        self.update_display()
    
    def load_data(self):
        try:
            with open('bengaluru_stations.json', 'r') as f:
                self.stations_master = json.load(f)
        except FileNotFoundError:
            self.stations_master = {"stations": {}}
            messagebox.showwarning("Warning", "bengaluru_stations.json not found")
        
        json_files = glob.glob("ST*.json")
        
        for file in json_files:
            try:
                with open(file, 'r') as f:
                    data = json.load(f)
                    station_id = data.get('station_id')
                    if station_id:
                        self.station_files[station_id] = file
                        self.stations_data[station_id] = data
            except json.JSONDecodeError:
                continue
        
        self.calculate_safety_metrics()
    
    def calculate_safety_metrics(self):
        for station_id, data in self.stations_data.items():
            station_metrics = {
                'total_incidents': 0,
                'high_severity_incidents': 0,
                'gates_with_incidents': 0,
                'avg_incidents_per_gate': 0,
                'risk_level': 'Low',
                'last_incident_time': None,
                'gate_metrics': {}
            }
            
            gates = data.get('gates', {})
            total_gates = len(gates)
            gates_with_incidents = 0
            
            for gate_id, gate_data in gates.items():
                fall_incidents = gate_data.get('fall_incidents_today', 0)
                fall_history = gate_data.get('fall_history', [])
                
                gate_metrics = {
                    'incidents_today': fall_incidents,
                    'total_history': len(fall_history),
                    'high_severity_count': 0,
                    'last_incident': None,
                    'risk_score': 0
                }
                
                if fall_history:
                    gates_with_incidents += 1
                    high_severity = sum(1 for incident in fall_history if incident.get('severity') == 'high')
                    gate_metrics['high_severity_count'] = high_severity
                    
                    latest_incident = max(fall_history, key=lambda x: x.get('timestamp', ''))
                    gate_metrics['last_incident'] = latest_incident.get('timestamp')
                    
                    gate_metrics['risk_score'] = (fall_incidents * 2) + (high_severity * 3)
                
                station_metrics['gate_metrics'][gate_id] = gate_metrics
                station_metrics['total_incidents'] += fall_incidents
                station_metrics['high_severity_incidents'] += gate_metrics['high_severity_count']
            
            station_metrics['gates_with_incidents'] = gates_with_incidents
            if total_gates > 0:
                station_metrics['avg_incidents_per_gate'] = station_metrics['total_incidents'] / total_gates
            
            if station_metrics['total_incidents'] > 5:
                station_metrics['risk_level'] = 'High'
            elif station_metrics['total_incidents'] > 2:
                station_metrics['risk_level'] = 'Medium'
            
            all_incidents = []
            for gate_data in gates.values():
                all_incidents.extend(gate_data.get('fall_history', []))
            
            if all_incidents:
                latest = max(all_incidents, key=lambda x: x.get('timestamp', ''))
                station_metrics['last_incident_time'] = latest.get('timestamp')
            
            self.safety_metrics[station_id] = station_metrics
    
    def create_widgets(self):
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(1, weight=1)
        
        title_label = ttk.Label(main_frame, text="Safety Monitoring Analytics Dashboard", 
                               font=('Arial', 16, 'bold'))
        title_label.grid(row=0, column=0, columnspan=2, pady=(0, 20))
        
        control_frame = ttk.LabelFrame(main_frame, text="Station Selection", padding="10")
        control_frame.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 10))
        
        ttk.Label(control_frame, text="Select Station:").grid(row=0, column=0, sticky=tk.W, pady=(0, 5))
        
        self.station_var = tk.StringVar()
        self.station_combo = ttk.Combobox(control_frame, textvariable=self.station_var, width=30)
        self.station_combo.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        self.station_combo.bind('<<ComboboxSelected>>', self.on_station_change)
        
        self.overview_frame = ttk.LabelFrame(control_frame, text="Station Overview", padding="10")
        self.overview_frame.grid(row=2, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(10, 0))
        
        control_frame.rowconfigure(2, weight=1)
        control_frame.columnconfigure(0, weight=1)
        
        self.main_display = ttk.Notebook(main_frame)
        self.main_display.grid(row=1, column=1, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        self.gates_frame = ttk.Frame(self.main_display)
        self.analytics_frame = ttk.Frame(self.main_display)
        self.alerts_frame = ttk.Frame(self.main_display)
        
        self.main_display.add(self.gates_frame, text="Gate-wise Safety Data")
        self.main_display.add(self.analytics_frame, text="Safety Analytics")
        self.main_display.add(self.alerts_frame, text="Safety Alerts")
        
        self.create_gates_tab()
        self.create_analytics_tab()
        self.create_alerts_tab()
    
    def create_gates_tab(self):
        self.gates_tree = ttk.Treeview(self.gates_frame, columns=('Gate', 'Status', 'Current Count', 
                                                                 'Incidents Today', 'Risk Score', 'Last Incident'), 
                                      show='headings', height=15)
        
        headings = [('Gate', 80), ('Status', 100), ('Current Count', 100), 
                   ('Incidents Today', 120), ('Risk Score', 100), ('Last Incident', 150)]
        
        for heading, width in headings:
            self.gates_tree.heading(heading, text=heading)
            self.gates_tree.column(heading, width=width)
        
        gates_scrollbar = ttk.Scrollbar(self.gates_frame, orient=tk.VERTICAL, command=self.gates_tree.yview)
        self.gates_tree.configure(yscrollcommand=gates_scrollbar.set)
        
        self.gates_tree.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(10, 0), pady=10)
        gates_scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S), pady=10)
        
        self.gates_frame.columnconfigure(0, weight=1)
        self.gates_frame.rowconfigure(0, weight=1)
        
        details_frame = ttk.LabelFrame(self.gates_frame, text="Incident Details", padding="10")
        details_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), padx=10, pady=(5, 10))
        
        self.incident_text = tk.Text(details_frame, height=8, wrap=tk.WORD)
        incident_scrollbar = ttk.Scrollbar(details_frame, orient=tk.VERTICAL, command=self.incident_text.yview)
        self.incident_text.configure(yscrollcommand=incident_scrollbar.set)
        
        self.incident_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        incident_scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S))
        
        details_frame.columnconfigure(0, weight=1)
        details_frame.rowconfigure(0, weight=1)
        
        self.gates_tree.bind('<<TreeviewSelect>>', self.on_gate_select)
    
    def create_analytics_tab(self):
        analytics_notebook = ttk.Notebook(self.analytics_frame)
        analytics_notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        charts_frame = ttk.Frame(analytics_notebook)
        trends_frame = ttk.Frame(analytics_notebook)
        
        analytics_notebook.add(charts_frame, text="Safety Charts")
        analytics_notebook.add(trends_frame, text="Trend Analysis")
        
        self.chart_frame = ttk.Frame(charts_frame)
        self.chart_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.trends_text = tk.Text(trends_frame, wrap=tk.WORD, font=('Arial', 10))
        trends_scrollbar = ttk.Scrollbar(trends_frame, orient=tk.VERTICAL, command=self.trends_text.yview)
        self.trends_text.configure(yscrollcommand=trends_scrollbar.set)
        
        self.trends_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(10, 0), pady=10)
        trends_scrollbar.pack(side=tk.RIGHT, fill=tk.Y, pady=10)
    
    def create_alerts_tab(self):
        alerts_label = ttk.Label(self.alerts_frame, text="Safety Alerts & Recommendations", 
                                font=('Arial', 14, 'bold'))
        alerts_label.pack(pady=(10, 20))
        
        self.alerts_text = tk.Text(self.alerts_frame, wrap=tk.WORD, font=('Arial', 10))
        alerts_scrollbar = ttk.Scrollbar(self.alerts_frame, orient=tk.VERTICAL, command=self.alerts_text.yview)
        self.alerts_text.configure(yscrollcommand=alerts_scrollbar.set)
        
        self.alerts_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(10, 0), pady=10)
        alerts_scrollbar.pack(side=tk.RIGHT, fill=tk.Y, pady=10)
    
    def update_display(self):
        station_names = []
        for station_id in self.stations_data.keys():
            station_name = self.get_station_name(station_id)
            station_names.append(f"{station_name} ({station_id})")
        
        self.station_combo['values'] = station_names
        if station_names:
            self.station_combo.current(0)
            self.on_station_change(None)
    
    def get_station_name(self, station_id):
        for name, info in self.stations_master.get('stations', {}).items():
            if info.get('station_id') == station_id:
                return name
        return f"Station {station_id}"
    
    def on_station_change(self, event):
        selected = self.station_var.get()
        if not selected:
            return
        
        station_id = selected.split('(')[-1].rstrip(')')
        self.current_station_id = station_id
        
        self.update_overview(station_id)
        self.update_gates_display(station_id)
        self.update_analytics(station_id)
        self.update_alerts(station_id)
    
    def update_overview(self, station_id):
        for widget in self.overview_frame.winfo_children():
            widget.destroy()
        
        if station_id not in self.safety_metrics:
            return
        
        metrics = self.safety_metrics[station_id]
        
        overview_data = [
            ("Total Incidents Today:", metrics['total_incidents']),
            ("High Severity Incidents:", metrics['high_severity_incidents']),
            ("Gates with Incidents:", f"{metrics['gates_with_incidents']}/{len(self.stations_data[station_id].get('gates', {}))}"),
            ("Risk Level:", metrics['risk_level']),
            ("Avg Incidents/Gate:", f"{metrics['avg_incidents_per_gate']:.1f}")
        ]
        
        for i, (label, value) in enumerate(overview_data):
            ttk.Label(self.overview_frame, text=label, font=('Arial', 9, 'bold')).grid(row=i, column=0, sticky=tk.W, pady=2)
            
            color = 'red' if (label == "Risk Level:" and value == 'High') else 'black'
            value_label = ttk.Label(self.overview_frame, text=str(value), foreground=color)
            value_label.grid(row=i, column=1, sticky=tk.W, padx=(10, 0), pady=2)
    
    def update_gates_display(self, station_id):
        for item in self.gates_tree.get_children():
            self.gates_tree.delete(item)
        
        if station_id not in self.stations_data:
            return
        
        station_data = self.stations_data[station_id]
        gates = station_data.get('gates', {})
        gate_metrics = self.safety_metrics[station_id]['gate_metrics']
        
        for gate_id, gate_data in gates.items():
            metrics = gate_metrics.get(gate_id, {})
            
            last_incident = metrics.get('last_incident', 'None')
            if last_incident and last_incident != 'None':
                try:
                    dt = datetime.fromisoformat(last_incident.replace('Z', '+00:00'))
                    last_incident = dt.strftime('%Y-%m-%d %H:%M')
                except:
                    pass
            
            self.gates_tree.insert('', tk.END, values=(
                gate_id,
                gate_data.get('status', 'Unknown'),
                gate_data.get('current_count', 0),
                metrics.get('incidents_today', 0),
                metrics.get('risk_score', 0),
                last_incident
            ))
    
    def on_gate_select(self, event):
        selection = self.gates_tree.selection()
        if not selection:
            return
        
        item = self.gates_tree.item(selection[0])
        gate_id = item['values'][0]
        
        if not hasattr(self, 'current_station_id'):
            return
        
        station_data = self.stations_data[self.current_station_id]
        gate_data = station_data.get('gates', {}).get(gate_id, {})
        fall_history = gate_data.get('fall_history', [])
        
        self.incident_text.delete(1.0, tk.END)
        
        if not fall_history:
            self.incident_text.insert(tk.END, f"No incidents recorded for Gate {gate_id}")
            return
        
        self.incident_text.insert(tk.END, f"Incident History for Gate {gate_id}:\n\n")
        
        for i, incident in enumerate(fall_history, 1):
            timestamp = incident.get('timestamp', 'Unknown')
            try:
                dt = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
                formatted_time = dt.strftime('%Y-%m-%d %H:%M:%S')
            except:
                formatted_time = timestamp
            
            self.incident_text.insert(tk.END, f"Incident {i}:\n")
            self.incident_text.insert(tk.END, f"  Time: {formatted_time}\n")
            self.incident_text.insert(tk.END, f"  Severity: {incident.get('severity', 'Unknown')}\n")
            self.incident_text.insert(tk.END, f"  Detection: {incident.get('detection_info', 'No details')}\n")
            self.incident_text.insert(tk.END, f"  Incident ID: {incident.get('incident_id', 'Unknown')}\n\n")
    
    def update_analytics(self, station_id):
        for widget in self.chart_frame.winfo_children():
            widget.destroy()
        
        if station_id not in self.safety_metrics:
            return
        
        metrics = self.safety_metrics[station_id]
        gate_metrics = metrics['gate_metrics']
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))
        fig.suptitle(f'Safety Analytics - {self.get_station_name(station_id)}', fontsize=14, fontweight='bold')
        
        gates = list(gate_metrics.keys())
        incidents = [gate_metrics[gate]['incidents_today'] for gate in gates]
        
        if gates and any(incidents):
            ax1.bar(gates, incidents, color=['red' if i > 2 else 'orange' if i > 0 else 'green' for i in incidents])
            ax1.set_title('Incidents by Gate')
            ax1.set_ylabel('Number of Incidents')
        else:
            ax1.text(0.5, 0.5, 'No incident data', ha='center', va='center', transform=ax1.transAxes)
            ax1.set_title('Incidents by Gate')
        
        risk_scores = [gate_metrics[gate]['risk_score'] for gate in gates]
        if gates and any(risk_scores):
            ax2.bar(gates, risk_scores, color=['darkred' if r > 5 else 'orange' if r > 2 else 'lightblue' for r in risk_scores])
            ax2.set_title('Risk Scores by Gate')
            ax2.set_ylabel('Risk Score')
        else:
            ax2.text(0.5, 0.5, 'No risk data', ha='center', va='center', transform=ax2.transAxes)
            ax2.set_title('Risk Scores by Gate')
        
        severity_counts = {'High': 0, 'Medium': 0, 'Low': 0}
        for gate_data in self.stations_data[station_id].get('gates', {}).values():
            for incident in gate_data.get('fall_history', []):
                severity = incident.get('severity', 'Low').capitalize()
                if severity in severity_counts:
                    severity_counts[severity] += 1
        
        if any(severity_counts.values()):
            colors = ['red', 'orange', 'green']
            ax3.pie(severity_counts.values(), labels=severity_counts.keys(), autopct='%1.1f%%', colors=colors)
            ax3.set_title('Incident Severity Distribution')
        else:
            ax3.text(0.5, 0.5, 'No severity data', ha='center', va='center', transform=ax3.transAxes)
            ax3.set_title('Incident Severity Distribution')
        
        total_incidents = [sum(gate_metrics[gate]['incidents_today'] for gate in gates)]
        high_severity = [sum(gate_metrics[gate]['high_severity_count'] for gate in gates)]
        
        x = ['Today']
        width = 0.35
        ax4.bar([i - width/2 for i in range(len(x))], total_incidents, width, label='Total Incidents', color='lightblue')
        ax4.bar([i + width/2 for i in range(len(x))], high_severity, width, label='High Severity', color='red')
        ax4.set_title('Incident Summary')
        ax4.set_ylabel('Count')
        ax4.set_xticks(range(len(x)))
        ax4.set_xticklabels(x)
        ax4.legend()
        
        plt.tight_layout()
        
        canvas = FigureCanvasTk(fig, self.chart_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        self.update_trends_analysis(station_id)
    
    def update_trends_analysis(self, station_id):
        self.trends_text.delete(1.0, tk.END)
        
        if station_id not in self.safety_metrics:
            return
        
        metrics = self.safety_metrics[station_id]
        station_data = self.stations_data[station_id]
        
        analysis = f"Safety Trend Analysis for {self.get_station_name(station_id)}\n"
        analysis += "=" * 60 + "\n\n"
        
        analysis += f"Overall Safety Status: {metrics['risk_level']} Risk\n\n"
        
        analysis += "Key Safety Indicators:\n"
        analysis += f"• Total incidents recorded today: {metrics['total_incidents']}\n"
        analysis += f"• High-severity incidents: {metrics['high_severity_incidents']}\n"
        analysis += f"• Gates with safety concerns: {metrics['gates_with_incidents']}\n"
        analysis += f"• Average incidents per gate: {metrics['avg_incidents_per_gate']:.2f}\n\n"
        
        analysis += "Gate-by-Gate Analysis:\n"
        for gate_id, gate_metrics in metrics['gate_metrics'].items():
            risk_level = "HIGH" if gate_metrics['risk_score'] > 5 else "MEDIUM" if gate_metrics['risk_score'] > 2 else "LOW"
            analysis += f"• {gate_id}: Risk Level {risk_level} (Score: {gate_metrics['risk_score']})\n"
            analysis += f"  - Incidents today: {gate_metrics['incidents_today']}\n"
            analysis += f"  - High severity incidents: {gate_metrics['high_severity_count']}\n"
            if gate_metrics['last_incident']:
                analysis += f"  - Last incident: {gate_metrics['last_incident']}\n"
            analysis += "\n"
        
        analysis += "Pattern Recognition:\n"
        high_risk_gates = [gate for gate, metrics in metrics['gate_metrics'].items() if metrics['risk_score'] > 5]
        if high_risk_gates:
            analysis += f"• High-risk gates identified: {', '.join(high_risk_gates)}\n"
        else:
            analysis += "• No high-risk gates currently identified\n"
        
        total_historical = sum(len(gate_data.get('fall_history', [])) for gate_data in station_data.get('gates', {}).values())
        analysis += f"• Total historical incidents: {total_historical}\n"
        
        if metrics['last_incident_time']:
            analysis += f"• Most recent incident: {metrics['last_incident_time']}\n"
        
        self.trends_text.insert(tk.END, analysis)
    
    def update_alerts(self, station_id):
        self.alerts_text.delete(1.0, tk.END)
        
        if station_id not in self.safety_metrics:
            return
        
        metrics = self.safety_metrics[station_id]
        alerts = f"Safety Alerts and Recommendations - {self.get_station_name(station_id)}\n"
        alerts += "=" * 70 + "\n\n"
        
        alert_count = 0
        
        if metrics['risk_level'] == 'High':
            alerts += "🚨 CRITICAL ALERT: High Risk Level Detected\n"
            alerts += f"Station has recorded {metrics['total_incidents']} incidents today, exceeding safety thresholds.\n"
            alerts += "Immediate action required to review safety protocols.\n\n"
            alert_count += 1
        
        if metrics['high_severity_incidents'] > 0:
            alerts += f"⚠️  HIGH SEVERITY INCIDENTS: {metrics['high_severity_incidents']} recorded\n"
            alerts += "These incidents require immediate investigation and medical attention verification.\n\n"
            alert_count += 1
        
        high_risk_gates = [gate for gate, gate_metrics in metrics['gate_metrics'].items() if gate_metrics['risk_score'] > 5]
        if high_risk_gates:
            alerts += f"🔴 HIGH-RISK GATES: {', '.join(high_risk_gates)}\n"
            alerts += "These gates require increased monitoring and potential safety interventions.\n\n"
            alert_count += 1
        
        recent_incidents = []
        for gate_id, gate_data in self.stations_data[station_id].get('gates', {}).items():
            for incident in gate_data.get('fall_history', []):
                try:
                    incident_time = datetime.fromisoformat(incident.get('timestamp', '').replace('Z', '+00:00'))
                    if (datetime.now() - incident_time).total_seconds() < 3600:
                        recent_incidents.append((gate_id, incident))
                except:
                    pass
        
        if recent_incidents:
            alerts += f"⏰ RECENT INCIDENTS (Last Hour): {len(recent_incidents)} incidents\n"
            for gate_id, incident in recent_incidents:
                alerts += f"   • Gate {gate_id}: {incident.get('severity', 'Unknown')} severity at {incident.get('timestamp', 'Unknown time')}\n"
            alerts += "\n"
            alert_count += 1
        
        alerts += "SAFETY RECOMMENDATIONS:\n"
        alerts += "-" * 30 + "\n"
        
        if metrics['total_incidents'] > 3:
            alerts += "• Increase security personnel during peak hours\n"
            alerts += "• Review crowd management protocols\n"
        
        if high_risk_gates:
            alerts += f"• Install additional safety measures at gates: {', '.join(high_risk_gates)}\n"
            alerts += "• Consider deploying medical personnel near high-risk areas\n"
        
        if metrics['high_severity_incidents'] > 0:
            alerts += "• Conduct immediate safety audit\n"
            alerts += "• Review emergency response procedures\n"
        
        alerts += "• Implement regular safety training for staff\n"
        alerts += "• Consider installing additional safety equipment (handrails, non-slip surfaces)\n"
        alerts += "• Schedule regular maintenance checks for safety infrastructure\n\n"
        
        if alert_count == 0:
            alerts += "✅ NO CRITICAL ALERTS\n"
            alerts += "Current safety status is within acceptable parameters.\n"
            alerts += "Continue regular monitoring and preventive maintenance.\n\n"
        
        alerts += f"Next recommended safety review: {(datetime.now() + timedelta(hours=4)).strftime('%Y-%m-%d %H:%M')}\n"
        
        self.alerts_text.insert(tk.END, alerts)

def main():
    root = tk.Tk()
    app = SafetyMonitoringSystem(root)
    root.mainloop()

if __name__ == "__main__":
    main()