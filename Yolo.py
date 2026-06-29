import csv
import cv2
import numpy as np
from ultralytics import YOLO
from sort import Sort
import pandas as pd
import matplotlib.pyplot as plt
from statistics import mean, median, mode

class VehicleTracker: #Initializations
    def __init__(self, video_path, output_csv, confidence_threshold=0.4, fps=30, imgsz=960, min_size=(45, 45)):
        self.video_path = video_path
        self.output_csv = output_csv
        self.confidence_threshold = confidence_threshold
        self.model = YOLO('yolov8n.pt')
        self.tracker = Sort(max_age=50, min_hits=3)
        self.fps = fps
        self.imgsz = imgsz
        self.min_size = min_size
        self.frame_num = 0
        self.object_entry_times = {}
        self.object_exit_times = {}
        self.inference_times = []
        self.detections_data = []

    def run_detection_and_tracking(self): #to detect, track, and log data
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            print("Error: Could not open video.")
            return
        with open(self.output_csv, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Frame', 'ObjectID', 'Class', 'EntryFrame', 'ExitFrame', 'TimeInFrame'])

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                start_time = cv2.getTickCount()
                results = self.model(frame, imgsz=self.imgsz)
                end_time = cv2.getTickCount()
                inference_time = (end_time - start_time) / cv2.getTickFrequency() * 1000
                self.inference_times.append(inference_time)
                detections = []
                class_names = []
                detection_count = {}

                for result in results:
                    for box in result.boxes:
                        class_id = int(box.cls)
                        confidence = box.conf
                        class_name = self.model.names[class_id]
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        width, height = x2 - x1, y2 - y1
                        if confidence > self.confidence_threshold and width > self.min_size[0] and height > \
                                self.min_size[1]:
                            if class_name in ['car', 'truck', 'traffic light', 'stop sign']:
                                detections.append([float(x1), float(y1), float(x2), float(y2), float(confidence)])
                                class_names.append(class_name)
                                if class_name in detection_count:
                                    detection_count[class_name] += 1
                                else:
                                    detection_count[class_name] = 1
                self.detections_data.append(detection_count)

                if detections:
                    tracked_objects = self.tracker.update(np.array(detections, dtype=np.float32))
                    for i, obj in enumerate(tracked_objects):
                        obj_id = int(obj[4])
                        class_name = class_names[i]
                        if obj_id not in self.object_entry_times:
                            self.object_entry_times[obj_id] = self.frame_num
                        self.object_exit_times[obj_id] = self.frame_num
                        entry_frame = self.object_entry_times[obj_id]
                        exit_frame = self.object_exit_times[obj_id]
                        time_in_frame = (exit_frame - entry_frame) / self.fps

                        writer.writerow([self.frame_num, obj_id, class_name, entry_frame, exit_frame, time_in_frame])

                        x1, y1, x2, y2 = map(int, obj[:4])
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                        cv2.putText(frame, f'ID: {obj_id} ({class_name})', (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                    (255, 0, 0), 2)

                cv2.imshow('Vehicle Tracking', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                self.frame_num += 1
            cap.release()
            cv2.destroyAllWindows()

    def display_processing_time_stats(self): # to analyze frame processing performance.
        print("Processing Time (ms):")
        print(f"Mean: {mean(self.inference_times):.2f} ms")
        print(f"Median: {median(self.inference_times):.2f} ms")
        try:
            print(f"Mode: {mode(self.inference_times):.2f} ms")
        except:
            print("Mode: No unique mode found (multiple values with same frequency)")

    def plot_detection_counts(self): # to visualize detected object trends.
        df = pd.DataFrame(self.detections_data).fillna(0)
        df.plot(kind='line', figsize=(10, 6), marker='o')
        plt.xlabel('Frames')
        plt.ylabel('No. of Vehicles')
        plt.title('Vehicle Detection Counts Over Frames')
        plt.legend(title='Object Class')
        plt.show()

    def analyze_results(self): # to generate and save summaries for further analysis.
        df = pd.read_csv(self.output_csv)
        grouped_df = df.groupby('ObjectID').agg({
            'EntryFrame': 'min',
            'ExitFrame': 'max',
            'TimeInFrame': 'max',
            'Class': 'first'
        }).reset_index()
        print(grouped_df)
        grouped_df.to_csv('summary_vehicles_corrected.csv', index=False)

        frame_counts = df.groupby('Frame').size()
        avg_time_in_frame = df.groupby('Frame')['TimeInFrame'].mean()

        plt.figure(figsize=(10, 6))
        plt.plot(frame_counts.index, frame_counts.values, label='Vehicle Count per Frame')
        plt.plot(avg_time_in_frame.index, avg_time_in_frame.values, label='Avg Time in Frame', color='orange')
        plt.xlabel('Frames')
        plt.ylabel('Count / Time (s)')
        plt.title('Traffic Congestion Analysis')
        plt.legend()
        plt.show()

video_path = 'Traffic_Video_New.mp4'
output_csv = 'tracking_results.csv'

tracker = VehicleTracker(
    video_path=video_path,
    output_csv=output_csv,
    confidence_threshold=0.4,
    fps=30,
    imgsz=960,
    min_size=(45, 45)
)

tracker.run_detection_and_tracking()
tracker.display_processing_time_stats()
tracker.plot_detection_counts()
tracker.analyze_results()