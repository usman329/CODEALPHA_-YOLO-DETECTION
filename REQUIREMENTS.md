# Requirements & Tech Stack Specifications

## 1. Computer Vision Models Used

### Primary Backend Model: YOLOv8 Nano (`yolov8n.pt`)
* **Framework:** Ultralytics YOLOv8
* **Model Variant:** `yolov8n.pt` (Nano)
* **Model Size:** ~6.5 MB (~3.2 million parameters)
* **Input Resolution:** 640x640 pixels (auto-scaled)
* **Dataset Classes:** 80 COCO categories (Person, Vehicle, Bicycle, Animal, Accessory, Electronics, Sports Equipment, Furniture, etc.)
* **Inference Pipeline:**
  * Extracts video frames using OpenCV (`cv2`).
  * Runs batch tensor prediction with NMS (Non-Maximum Suppression) filtering.
  * Draws confidence labels and color-coded bounding boxes.
  * Re-encodes annotated video stream with `H.264`/`mp4v` codec for client playback.
  * Returns JSON timeline matrices containing normalized bounding box coordinates (`x`, `y`, `width`, `height`), confidence scores, and assigned tracking IDs.

### In-Browser Real-Time Model: COCO-SSD (`lite_mobilenet_v2`)
* **Framework:** TensorFlow.js (`@tensorflow/tfjs`)
* **Model Architecture:** MobileNet v2 Lite (`@tensorflow-models/coco-ssd`)
* **Execution Target:** Client WebGL / WASM acceleration
* **Purpose:** Provides instantaneous 60 FPS real-time object detection directly inside the browser canvas without requiring server round-trips.

---

## 2. Installed Libraries & Dependencies

### Python Backend Libraries (`requirements.txt`)
1. **`ultralytics`**: Official YOLOv8 framework providing model loading, NMS filtering, and bounding box predictions.
2. **`opencv-python-headless` (`cv2`)**: Computer vision package for video decoding, frame extraction, canvas rendering, and MP4 video encoding.
3. **`fastapi`**: Async API framework serving endpoints `/api/health` and `/api/analyze-video`.
4. **`uvicorn`**: High-performance ASGI server hosting FastAPI on `http://127.0.0.1:8001`.
5. **`python-multipart`**: Form-data middleware for processing uploaded video files up to 200MB+.

### Frontend NPM Libraries (`package.json`)
1. **`react` & `react-dom` (v19.0.1)**: Core UI component framework.
2. **`typescript` (~v5.8.2)**: Type-safe application development.
3. **`@tensorflow/tfjs` (v4.22.0)**: Browser-side TensorFlow execution runtime.
4. **`@tensorflow-models/coco-ssd` (v2.2.3)**: Browser-based object detection model.
5. **`lucide-react` (v0.546.0)**: Clean, high-tech UI iconography.
6. **`motion` (v12.23.24)**: Hardware-accelerated UI animations and layout transitions.
7. **`tailwindcss` (v4.1.14)**: Utility-first CSS styling engine for dark HUD theme.
8. **`vite` (v6.2.3)**: Dev server and production builder.

---

## 3. Motion Smoothing & Object Tracking Engine

To ensure consistent and smooth bounding box tracking without quivering, jittering, or ID flickering:
* **Exponential Moving Average (EMA) Coordinate Smoother:**
  $$\text{Pos}_{\text{smoothed}} = \text{Pos}_{\text{prev}} \times (1 - \alpha) + \text{Pos}_{\text{raw}} \times \alpha$$
  where $\alpha = 0.35$ provides optimal balance between rapid responsiveness and smooth motion.
* **Greedy / Hungarian Matcher:** Matches raw detection bounding boxes with previous frame objects using **Intersection Over Union (IOU)** combined with **Centroid Euclidean Distance**.
* **Sub-Second 60 FPS LERP Interpolation:** Linearly interpolates coordinates between second-by-second keyframes during smooth video playback.

---

## 4. Setup & Running Instructions

### Automated Start (Node + Vite + Python)
The `npm run dev` command automatically checks for Python dependencies, installs missing packages if necessary, launches the FastAPI server in the background, and boots the Vite web server on port `3000`:

```bash
npm run dev
```

### Manual Python Backend Start (Optional)
```bash
pip install -r requirements.txt
python3 app.py
```
