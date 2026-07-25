# AI Object Detection & Tracking Platform (YOLOv8 Nano)

An AI-powered computer vision platform providing real-time object detection, object tracking, second-by-second analytics, and smooth 60 FPS bounding box visualization.

## 🚀 Key Features

* **Dual Detection Engine:**
  * **YOLOv8 Nano (`yolov8n.pt`) Backend:** Deep neural network powered by Ultralytics & OpenCV for video analysis.
  * **TensorFlow.js COCO-SSD (`lite_mobilenet_v2`) Client:** Lightweight browser-based real-time object detector running directly on GPU/WebGL.
* **Persistent Object Tracking & Smoothing:**
  * Centroid Distance + IOU matching algorithm for stable object IDs.
  * Exponential Moving Average (EMA) coordinate smoother to prevent bounding box quiver and jitter.
  * Sub-second 60 FPS linear interpolation (LERP) between keyframes.
* **Interactive HUD Controls:**
  * Real-time confidence threshold slider (0% – 100%).
  * Category toggle filters (Person, Car, Bicycle, Animal, Accessory, Object).
  * Video playback controls with synchronized side-by-side original and processed video views.
  * Timeline detection matrix & CSV export capability.

## 📁 Technical Specifications & Requirements

For full list of libraries, model specifications, parameters, and algorithms, refer to:
* [`REQUIREMENTS.md`](./REQUIREMENTS.md) - Complete documentation of models, Python & NPM dependencies, and tracking math.
* [`requirements.txt`](./requirements.txt) - Python package list.
* [`package.json`](./package.json) - Frontend NPM package manifest.
