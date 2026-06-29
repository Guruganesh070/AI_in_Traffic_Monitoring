import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the data from the CSV
csv_file = "test.csv"
df = pd.read_csv(csv_file)

# Plot: Number of Vehicles per Frame
plt.figure(figsize=(10, 6))
sns.lineplot(x=df.index, y=df['cars_in_frame'], marker='o', color='b')
plt.title('Number of Vehicles per Frame')
plt.xlabel('Frame')
plt.ylabel('Number of Vehicles')
plt.grid(True)
plt.show()

# Traffic Congestion Analysis: Let's assume traffic congestion is the number of cars per frame
congestion_threshold = 10  # Adjust threshold as needed
df['congestion'] = df['cars_in_frame'].apply(lambda x: 'Congested' if x >= congestion_threshold else 'Not Congested')

# Plot: Traffic Congestion Analysis
plt.figure(figsize=(10, 6))
sns.countplot(x='congestion', data=df, palette='coolwarm')
plt.title('Traffic Congestion Analysis')
plt.xlabel('Traffic Condition')
plt.ylabel('Count of Frames')
plt.grid(True)
plt.show()

# Total number of vehicles across all frames
total_vehicles = df['cars_in_frame'].sum()

# Check if the 'time_in_frames' column exists
if 'time_in_frames' in df.columns:
    # Total Time Spent by Cars in a Frame: Sum of time spent by all cars in each frame
    df['total_time_in_frame'] = df['cars_in_frame'] * df['time_in_frames']
    total_time = df['total_time_in_frame'].sum()

    # Plot: Total Time Spent by Cars in a Frame
    plt.figure(figsize=(10, 6))
    sns.lineplot(x=df.index, y=df['total_time_in_frame'], marker='o', color='g')
    plt.title('Total Time Spent by Cars in a Frame')
    plt.xlabel('Frame')
    plt.ylabel('Total Time Spent (in frames)')
    plt.grid(True)
    plt.show()

    # Assuming speed is calculated as distance divided by time (you need 'distance' and 'time' columns in the dataframe)
    # Let's assume the distance traveled by each car is constant, say 1 unit per frame.
    distance_per_frame = 1  # Adjust this based on actual data
    df['speed'] = distance_per_frame / df['time_in_frames']
    average_speed = df['speed'].mean()
else:
    total_time = "No 'time_in_frames' column in the data."
    average_speed = "No 'time_in_frames' column in the data."

# Print the results
print(f"Total Number of Vehicles: {total_vehicles}")
print(f"Total Time Spent by Vehicles: {total_time}")
print(f"Average Speed of Vehicles: {average_speed}")
