import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
import numpy as np

data = pd.read_csv("summary_vehicles_corrected.csv")

# Basic data processing and feature engineering
data['duration'] = data['ExitFrame'] - data['EntryFrame']  # Duration in frames
data['frame_density'] = data.groupby(['EntryFrame'])['ObjectID'].transform('count')  # Object count per entrance frame

# Define congestion threshold (adjust as needed)
congestion_threshold = data['frame_density'].quantile(0.75)  # Top 25% frame density indicates congestion

# Create a target variable for congestion
data['congested'] = np.where(data['frame_density'] > congestion_threshold, 1, 0)

# Select features and target
X = data[['duration', 'frame_density', 'TimeInFrame']]
y = data['congested']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize features for better performance
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train a simple logistic regression model
model = LogisticRegression()
model.fit(X_train, y_train)

# Evaluate the model
y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred))

# Predict congestion on the full dataset
data['predicted_congestion'] = model.predict(scaler.transform(X))

# Filter congested segments in the video
congested_frames = data[data['predicted_congestion'] == 1]
print("Congested frame ranges:")
print(congested_frames[['EntryFrame', 'ExitFrame', 'predicted_congestion']])
