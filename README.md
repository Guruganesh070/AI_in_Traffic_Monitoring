# Artificial Intelligence in Traffic Monitoring in Large Cities

## Abstract

Traffic congestion in large cities results in economic losses, increased pollution, and reduced quality of life. In 2019, traffic delays cost the U.S. economy $87 billion, with commuters losing an average of 54 hours in traffic. This research evaluates five state-of-the-art AI methods — fuzzy logic, recurrent neural networks (RNN), YOLO (You Only Look Once), shallow machine learning, and NVIDIA DeepStream SDK — for real-time vehicle detection and traffic analysis.

Among these, YOLO emerged as particularly effective due to its accuracy in detecting multiple objects and generating actionable insights for traffic management. By leveraging the unique strengths of these methodologies, the project proposes a comprehensive AI-driven traffic management system capable of optimizing traffic light timings, improving traffic flow, and reducing congestion.

**Keywords:** Artificial Intelligence, Traffic Monitoring, Traffic Prediction, Traffic Lights, YOLO, DeepStream, RNN, Fuzzy Logic

---

## 1. Introduction

Traffic congestion affects nearly every major city globally, contributing to economic losses, environmental pollution, and reduced quality of life. Key statistics include:

- **Karachi, Pakistan:** Estimated 1 million Pakistani Rupees lost daily due to traffic congestion.
- **Kyiv, Ukraine:** An increase of 1,000 active cars is linked to 12.21 tons of additional carbon monoxide output.
- **New York City:** ~100 hours lost daily during peak traffic hours compared to off-peak hours.

This project explores the application of advanced AI methodologies to traffic monitoring and congestion analysis. The evaluated State-of-the-Art (SOTA) methods include:

- **Fuzzy Logic** — If-then rule-based probabilistic reasoning; effective but computationally taxing at scale.
- **Shallow Machine Learning (ANN)** — Simple one-layer models requiring predefined input features and large datasets.
- **Recurrent Neural Networks (RNN)** — Handles sequential data and large sample sizes; may struggle with long-term dependencies.
- **YOLO** — Real-time object detection for vehicles, traffic lights, and more; limited in low-visibility conditions.
- **NVIDIA DeepStream SDK** — AI-based video analytics toolkit; requires NVIDIA hardware/software ecosystem.

The proposed system combines YOLO/DeepStream for video analysis with fuzzy logic, shallow ML, and deep ML for decision-making to dynamically adjust traffic light timings.

---

## 2. Literature Review

### 2.1 Shallow Machine Learning

Shallow machine learning uses supervised learning with a small number of processing layers. Common models include linear regression, logistic regression, decision trees, k-nearest neighbors, and support vector machines.

- **Advantages:** Faster runtime; human-interpretable outputs.
- **Disadvantages:** Underperforms deep learning models; cannot predict non-linearity; must be parametric; requires human-created feature selection.

### 2.2 Fuzzy Logic

Fuzzy logic is a form of probabilistic reasoning for ambiguous or complex situations. Input data is expressed as overlapping fuzzy sets, processed through if-then rules to produce decisions.

- **Advantages:** Handles nuanced, multi-variable scenarios; rules can be optimized via genetic algorithms.
- **Disadvantages:** Computationally taxing as complexity grows; relies on membership functions with limited domain knowledge.

**Traffic application:** Variables such as number of cars, road length, road width, and time of day can be categorized and processed to determine optimal signal timing.

### 2.3 YOLO (You Only Look Once)

YOLO is a real-time object detection algorithm that scans an entire image in a single pass, identifying multiple objects simultaneously.

**Advantages:**
- Processes video frames in real time
- Detects and tracks multiple vehicles in dense traffic
- Grid-based prediction reduces background false positives
- Scalable across multiple traffic cameras

**Disadvantages:**
- Speed can come at the cost of accuracy
- Fixed grid limits the number of detectable objects per cell
- Fixed-size anchor boxes may limit detection of non-standard objects
- Requires large labeled datasets for training

**Comparison to alternatives:** Traditional models like R-CNN and Faster R-CNN are more accurate but require two-stage processing and greater computational power, making them unsuitable for real-time applications.

### 2.4 Recurrent Neural Networks (RNN)

RNNs are designed for sequential data but face challenges with long-term dependencies due to vanishing/exploding gradients (Bengio et al., 1994; Pascanu et al., 2013).

- **LSTM (Long Short-Term Memory):** Introduced by Hochreiter & Schmidhuber (1997); gating mechanism overcomes vanishing gradient problem.
- **GRU (Gated Recurrent Unit):** Introduced by Cho et al. (2014); fewer parameters than LSTM with comparable performance; ideal for real-time applications.

### 2.5 NVIDIA DeepStream SDK

A complete streaming analytics toolkit based on GStreamer for AI-based multi-sensor processing, video, audio, and image understanding.

**Advantages:**
- Supports multiple programming languages including Python
- Can stream over 30 concurrent video feeds
- High processing power leveraging GPUs
- Accepts video files, image files, and live camera streams
- Includes starter applications for rapid development

**Limitations:**
- Performance degrades as additional video streams are added
- Licensing costs
- Steep learning curve

---

## 3. Proposed High-Level Solution

The project targets the improvement of traffic light timing systems. Current systems (fixed timers or infrared sensors) are ill-equipped to respond to dynamic traffic changes. The proposed AI system analyzes real-time traffic conditions to dynamically adjust signal timing.

### System Architecture

SOTA methods are divided into two categories:

| Category | Methods |
|----------|---------|
| **Video Analysis** | YOLO, NVIDIA DeepStream |
| **Decision Making** | Fuzzy Logic, Shallow ML, Deep ML (RNN) |

Video analysis methods process input footage frame-by-frame, outputting vehicle counts, dwell times, and congestion metrics as CSV files. Decision-making methods consume this CSV data to recommend optimal traffic light timing adjustments.

### 3.1 YOLO Pipeline

**Libraries & Modules:**
- `cv2 (OpenCV)` — Video capture and display
- `Ultralytics` — Object detection per frame
- `sort.Sort` — SORT algorithm for cross-frame object tracking

**Key Classes & Functions:**
- `YOLO('yolov8n.pt')` — Initialized model for vehicle detection
- `Sort.update(detections)` — Assigns unique IDs to each vehicle for consistent tracking
- `DataFrame.to_csv` — Saves summarized tracking data and statistics

**YOLO Processing Logic (per frame):**
1. Divide the frame into a grid
2. For each cell, predict bounding boxes and confidence scores
3. Apply non-maximum suppression to remove overlapping boxes
4. Return final bounding boxes and class labels

**SORT Tracking Logic (per frame):**
1. Run YOLO to obtain bounding boxes and classes
2. Predict next positions of tracked objects via Kalman Filter
3. Assign detections to tracked objects via Hungarian Algorithm
4. Terminate tracking for unmatched objects

**Performance metrics collected:** Mean, median, and mode of per-frame inference times (preprocessing + inference + postprocessing).

### 3.2 NVIDIA DeepStream SDK

Deployed via Docker on a Windows desktop. The Docker container packages the full DeepStream environment for portability and reproducibility, with NVIDIA Container Toolkit enabling GPU access.

**Docker container components:**
- Base image: Python 3.9-slim
- System packages: OpenCV, Xvfb, x11vnc
- Python packages: `opencv-python-headless`
- Entry point: `car_monitor.py`

**Processing pipeline:** Docker → Video Source → Processing → Output

### 3.3 Shallow Machine Learning

Receives YOLO output, evaluates traffic density per frame, establishes congestion thresholds, and trains a classification model.

**Libraries:** `pandas`, `sklearn` (LogisticRegression, StandardScaler, classification_report), `numpy`

### 3.4 Recurrent Neural Network

Takes YOLO time-series data as input and trains an LSTM-based model to predict future traffic conditions.

**Pipeline:** Input Data (from YOLO) → Feature Transformation → Feature Standardization → Input/Output Data Structuring → Model Training → Model Prediction → Model Evaluation

**Feature engineering:**
- Number of cars per frame
- Average time vehicles spent in frame
- Total combined vehicle time in frame
- Maximum vehicle time in frame

**Model architecture:**
- LSTM layer (32 units, recurrent dropout = 0.1)
- Dense layer (16 units, tanh activation)
- Dense output layer (4 units, linear activation)
- Optimizer: Adam | Loss: Mean Absolute Error (MAE)
- Training: 50 epochs with data shuffling

**Libraries:** NumPy, Pandas, TensorFlow/Keras, Scikit-learn

### 3.5 Fuzzy Logic

Reads YOLO output CSV and uses two key metrics — number of cars and average time a car spends in the frame — to determine the recommended ratio of green light time for a given road direction.

**Fuzzy rules (example):**
```
rule1 = ctrl.Rule(timeDriving['good']  | numCars['good'],  greenLight['good'])
rule2 = ctrl.Rule(timeDriving['average'] | numCars['average'], greenLight['average'])
rule3 = ctrl.Rule(timeDriving['poor']  | numCars['poor'],  greenLight['poor'])
```

Data is sectioned into groups of ≤50 cars for consistent input. Automatic range assignment was used to simplify system tuning.

---

## 4. Experimental Results

### 4.1 YOLO Results

**Detection:** Cars were the most frequently detected class, present across all frames. Trucks ranked second. The model successfully identified cars, trucks, persons, and stop signs.

**Tracking (Traffic Congestion Analysis):** Peak congestion was identified between frames 1,000–1,500. Identifying the most congested lane could directly inform green light prioritization.

**Processing Time:**
| Metric | Time |
|--------|------|
| Mean | 30.74 ms |
| Median | 29.02 ms |
| Mode | 27.60 ms |

### 4.2 Fuzzy Logic Results

- Output recommended green light ratios close to a 50/50 split (~49.95% and ~49.68% in tested iterations), attributed to limited input channels and data quantity bias.
- Processing time: ~12 milliseconds per iteration (6 iterations).
- Note: Results may be slower in practical applications requiring more preprocessing.

### 4.3 Recurrent Neural Network Results

| Phase | MAE |
|-------|-----|
| After Epoch 1 | 0.5246 |
| After Epoch 50 | 0.0678 |
| Testing MAE | 0.0681 |

The model demonstrated strong predictive performance across all four traffic features. Visual comparison of actual vs. predicted values confirmed tight alignment. These predictions could be used to proactively adjust traffic light timing before congestion occurs.

### 4.4 NVIDIA DeepStream Results

- **Total vehicles detected:** 10,040
- **Total time spent by vehicles in frame:** 20,748 frames
- **Average vehicle speed:** 0.1270 (normalized units)

The system tracked vehicle dwell time per frame as a congestion proxy. Longer dwell times indicate slower-moving traffic and higher congestion risk. Vehicle average speed data can support proactive city planning and speed limit optimization.

---

## 5. Conclusion

All five SOTA methods were successfully implemented and produced credible results:

- Video analysis (YOLO, DeepStream) accurately detected and tracked vehicles in pre-recorded traffic footage.
- Decision-making methods (Fuzzy Logic, Shallow ML, RNN) consumed YOLO output to recommend traffic light timing adjustments.

**Limitations:**
- Methods were not cross-evaluated against each other in a unified pipeline.
- Each prediction model consumed input from only one traffic monitoring model.
- Time constraints limited optimization and refinement of individual methods.

**Future Work:**
1. Further refinement and optimization of all individual methods.
2. Cross-method integration testing to identify the fastest and most accurate pipeline combination.
3. Testing on live video feeds from real traffic intersections.
4. Real-world deployment into traffic light controllers for preliminary effectiveness testing.

---

## References

1. Bengio, Y., et al. (1994). Learning long-term dependencies with gradient descent is difficult. *IEEE Transactions on Neural Networks.*
2. Pascanu, R., et al. (2013). On the difficulty of training recurrent neural networks. *ICML.*
3. Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation.*
4. Sutskever, I., et al. (2014). Sequence to sequence learning with neural networks. *NeurIPS.*
5. Cho, K., et al. (2014). Learning phrase representations using RNN encoder-decoder for statistical machine translation. *arXiv:1406.1078.*
6. Chung, J., et al. (2014). Empirical evaluation of gated recurrent neural networks on sequence modeling. *arXiv:1412.3555.*
7. NVIDIA. (n.d.). DeepStream SDK. https://developer.nvidia.com/deepstream-sdk
8. Di Fabrizio, G., et al. (2024). A study on the energy efficiency of the object tracking algorithms in edge devices. *UCC '23 Proceedings.*
9. Abdulghafoor, N. H., & Abdullah, H. N. (2021). Real-time moving objects detection and tracking using DeepStream technology. *Journal of Engineering Science and Technology, 16*(1), 194–208.
10. Ali, M. S., et al. (2014). Estimation of traffic congestion cost — A case study of a major arterial in Karachi. *Procedia Engineering, 77*, 37–44.
11. Abduljabbar, R., et al. (2019). Applications of artificial intelligence in transport: An overview. *MDPI Sustainability, 11*(1), 189.
12. Mystakidis, A., & Tjortjis, C. Big data mining for smart cities: Predicting traffic congestion using classification. *IEEE.*