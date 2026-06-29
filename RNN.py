import numpy as np
import pandas as pd
import tensorflow
from tensorflow import keras
from keras import ops
from keras.models import Sequential, load_model
from keras.layers import LSTM, Dense
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.losses import MeanAbsoluteError

# Function to load data from CSV file
def load_data_from_csv(file_path):
    # Read the CSV file into a pandas DataFrame
    return pd.read_csv(file_path)

# Function to calculate features for each frame
def calculate_features_for_frame(df):
    # Create an empty list to store features for each frame
    frame_features = []

    # Get the unique frames in the data
    frames = df['Frame'].unique()

    for frame in frames:
        # Filter data for the current frame
        frame_data = df[df['Frame'] == frame]

        # Calculate the number of cars in this frame
        num_cars_in_frame = frame_data['VehicleID'].nunique()

        # Calculate the average time in frame
        avg_time_in_frame = frame_data['VehicleTimeInFrame'].mean()

        # Calculate the total time in frame
        total_time_in_frame = frame_data['VehicleTimeInFrame'].sum()

        # Calculate the max time in frame
        max_time_in_frame = frame_data['VehicleTimeInFrame'].max()

        # Append the calculated features for this frame
        frame_features.append([num_cars_in_frame, avg_time_in_frame, total_time_in_frame, max_time_in_frame])

    # Convert to a NumPy array
    return np.array(frame_features)

# Load data from CSV file
file_path = 'tracking_results_test.csv'  # Specify the path to your CSV file
df = load_data_from_csv(file_path)

# Calculate features for all frames
features = calculate_features_for_frame(df)

# Print the features for each frame
for idx, feature in enumerate(features):
    print(f"Frame {idx + 1} Features: Num Cars = {feature[0]}, Avg Time = {feature[1]}, Total Time = {feature[2]}, Max Time = {feature[3]}")

# Preprocess function to standardize the data
def preprocess_data_standardization(frame_features, input_sequence_length=10):
    # Initialize lists to store input and output data
    input_data = []
    output_data = []

    # Extract the features you want to standardize
    features = ['num_cars', 'avg_time', 'total_time', 'max_time']

    # If frame_features is a DataFrame, select the columns; if it's a numpy array, just slice

    features_data = frame_features
    # Standardize the feature data using StandardScaler
    scaler = StandardScaler()
    standardized_features = scaler.fit_transform(features_data)

    # Iterate over the dataset, creating sequences of 10 frames for inputs
    for i in range(len(frame_features) - input_sequence_length):
        # Extract the current sequence of 10 frames as the input data
        input_seq = standardized_features[i:i+input_sequence_length]
        input_data.append(input_seq)

        # The corresponding output data is the frame after the 10th frame in the sequence
        output_seq = standardized_features[i + input_sequence_length]
        output_data.append(output_seq)

    # Convert lists to numpy arrays for training
    input_data = np.array(input_data)
    output_data = np.array(output_data)

    return input_data, output_data, scaler  # return scaler for inverse transformation later if needed

input_data, output_data, scaler = preprocess_data_standardization(features)

# Check the shape of the input and output data
print(f"Input Data Shape: {input_data.shape}")
print(f"Output Data Shape: {output_data.shape}")

# Optionally print a sample input and output pair
i = 1
print("Sample input data (first pair):")
print(input_data[i])
print("Sample output data (first pair):")
print(output_data[i])

# Function to split input_data and output_data into training and testing sets (80/20 split)
def split_data(input_data, output_data, test_size=0.2, random_state=42):
    # Use sklearn's train_test_split function to split the data
    X_train, X_test, y_train, y_test = train_test_split(input_data, output_data, test_size=test_size, random_state=random_state)

    return X_train, X_test, y_train, y_test

X_train, X_test, y_train, y_test = split_data(input_data, output_data)

# Print the shapes of the resulting datasets
print(f"Training Input Data Shape: {X_train.shape}")
print(f"Testing Input Data Shape: {X_test.shape}")
print(f"Training Output Data Shape: {y_train.shape}")
print(f"Testing Output Data Shape: {y_test.shape}")

#Define neural network model

model = Sequential()
model.add(LSTM(units=32, input_shape = (None, 4), recurrent_dropout = .1, return_sequences=False))  #using none here allows for training of data with different number of timestamps
model.add(Dense(units=16, activation='tanh'))
model.add(Dense(units=4, activation='linear'))

model.compile(optimizer='adam', loss=MeanAbsoluteError())

model.fit(X_train, y_train, epochs=50, shuffle=True, batch_size = 1)

y_pred = model.predict(X_test)

from sklearn.metrics import mean_absolute_error

mae = mean_absolute_error(y_test, y_pred)
print(f"Mean Absolute Error (MAE): {mae}")

results = model.evaluate(X_test, y_test)
print("test loss, test acc:", results)

scaler

import matplotlib.pyplot as plt

def plot_rnn_outputs(y_test, y_pred):
    # Ensure y_test and y_pred are converted to numpy arrays for indexing
    y_test = y_test if isinstance(y_test, np.ndarray) else np.array(y_test)
    y_pred = y_pred if isinstance(y_pred, np.ndarray) else np.array(y_pred)

    # Define the number of features
    num_features = y_test.shape[1]
    feature_names = ['Number of Cars in Frame', 'Average Amount of Time Spent in Frame', 'Total Combined Vehicle Time Spent in Frame', 'Current Maximum Vehicle Time Spent in Frame']  # Adjust names as needed

    # Create subplots for each feature
    fig, axes = plt.subplots(4, 1, figsize=(15, 10))
    axes = axes.flatten()  # Flatten the 2D array of axes for easier indexing

    axes[0].set_ylabel('Cars (#)')
    axes[1].set_ylabel('Time (s)')
    axes[2].set_ylabel('Time (s)')
    axes[3].set_ylabel('Time (s)')
    for i in range(num_features):
        axes[i].plot(y_test[:, i], label='Actual', color='blue', alpha=0.7)
        axes[i].plot(y_pred[:, i], label='Predicted', color='red', alpha=0.7)
        axes[i].set_title(feature_names[i])
        axes[i].set_xlabel('Frame')
        axes[i].legend()
        axes[i].grid(True)

    # Adjust layout and show the plot
    plt.tight_layout()
    plt.show()

# Call the function to plot normalized output data
plot_rnn_outputs(y_test, y_pred)

def undo_normalization(normalized_data, scaler):
    """
    Revert normalization on the data using the original scaler.

    Parameters:
    - normalized_data: The data to revert normalization (e.g., y_pred or y_test).
    - scaler: The scaler object used for normalization (e.g., StandardScaler or MinMaxScaler).

    Returns:
    - Original data in its unnormalized form.
    """
    # Ensure the data is a 2D array for compatibility with inverse_transform
    if len(normalized_data.shape) == 1:
        normalized_data = normalized_data.reshape(-1, 1)

    # Revert normalization
    unnormalized_data = scaler.inverse_transform(normalized_data)
    return unnormalized_data

# Example usage:
y_test_original = undo_normalization(y_test, scaler)
y_pred_original = undo_normalization(y_pred, scaler)

(y_pred_original[10:20]).shape

# Call the function to plot original scale output data
plot_rnn_outputs(y_test_original[0:150], y_pred_original[0:150])