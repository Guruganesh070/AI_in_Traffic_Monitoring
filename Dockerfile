FROM python:3.9-slim
RUN apt-get update && \
    apt-get install -y python3-opencv libopencv-dev && \
    rm -rf /var/lib/apt/lists/*
RUN pip install opencv-python-headless
COPY . /app
WORKDIR /app
CMD ["python", "car_monitor.py"]
FROM python:3.9-slim
RUN apt-get update && apt-get install -y \
    python3-opencv \
    xvfb \
    x11vnc \
    && rm -rf /var/lib/apt/lists/*
RUN pip install opencv-python-headless
COPY . /app
WORKDIR /app
# Start VNC server
CMD ["sh", "-c", "xvfb-run --server-args='-screen 0 1024x768x24' x11vnc -display :0 -nopw -listen 0.0.0.0 -xkb & python car_monitor.py"]
