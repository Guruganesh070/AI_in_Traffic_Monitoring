import cv2
from datetime import datetime
import csv
def save_data(car_data, csv_file="traffic_data.csv"):
    # Write data to CSV
    with open(csv_file, mode='w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=["car_id", "entry_date", "entry_time", "exit_date", "exit_time"])
        writer.writeheader()  
        for entry in car_data:
            writer.writerow(entry)
    print(f"Data written to {csv_file}")
# Load video
cap = cv2.VideoCapture("new.mp4")
# Initialize car tracking
car_id_counter = 0
active_cars = {}  
car_data = []  
# Define a background subtractor
bg_subtractor = cv2.createBackgroundSubtractorMOG2()
# Loop over frames
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    # Apply background subtraction
    fg_mask = bg_subtractor.apply(frame)
    # Find contours
    contours, _ = cv2.findContours(fg_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    # Track each contour as a car
    current_frame_cars = []
    for contour in contours:
        if cv2.contourArea(contour) > 500:  # Adjust threshold as needed
            x, y, w, h = cv2.boundingRect(contour)
            car_center = (x + w // 2, y + h // 2)
            car_detected = False
            
            # Check if the car is already being tracked
            for car_id, data in active_cars.items():
                if abs(car_center[0] - data["last_position"][0]) < 50 and abs(car_center[1] - data["last_position"][1]) < 50:
                    data["last_position"] = car_center  # Update car position
                    data["last_seen"] = datetime.now()  # Update last seen time
                    car_detected = True
                    current_frame_cars.append(car_id)
                    break
            
            # assign a new ID and entry time for new cAR
            if not car_detected:
                car_id_counter += 1
                entry_time = datetime.now()
                active_cars[car_id_counter] = {
                    "entry_time": entry_time,
                    "last_seen": entry_time,
                    "last_position": car_center
                }
                current_frame_cars.append(car_id_counter)

    # Update exit times for cars that are no longer visible
    for car_id in list(active_cars.keys()):
        if car_id not in current_frame_cars:
            exit_time = active_cars[car_id]["last_seen"]
            entry_time = active_cars[car_id]["entry_time"]
            car_data.append({
                "car_id": car_id,
                "entry_date": entry_time.strftime("%m-%d-%Y"),
                "entry_time": entry_time.strftime("%H:%M:%S"),
                "exit_date": exit_time.strftime("%m-%d-%Y"),
                "exit_time": exit_time.strftime("%H:%M:%S")
            })
            del active_cars[car_id]  # Remove car from active tracking

# Cleanup
cap.release()

# Save data to CSV
save_data(car_data)
