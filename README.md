# 🔥 FireSentinel — Real-Time Fire Detection System

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://python.org)
[![Flask](https://img.shields.io/badge/Flask-3.1%20000?logo=flask)](https://flask.palletsprojects.com)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.11-green?logo=opencv)](https://opencv.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-MobileNetV3-red?logo=pytorch)](https://pytorch.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A web-based fire detection system with **dual-mode detection** — a fast HSV/LAB color-space method and a high-accuracy **MobileNetV3-Small CNN** (95.4% accuracy, 0.992 AUC). Features live camera monitoring, photo/video analysis, and animated water splash effects via a particle physics engine.

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🎥 **Live Camera** | Monitor from a server-connected webcam **or** your phone/device camera via `getUserMedia()` |
| 🖼️ **Photo Upload** | Drag-and-drop or click to upload images for instant fire analysis |
| 🎬 **Video Upload** | Upload videos for frame-by-frame fire detection with smart frame skipping |
| 🔍 **Dual Detection** | Switch between **HSV color-space** mode (fast) and **ML mode** (MobileNetV3, 95.4% accurate) |
| 🎯 **Smart Targeting** | Water target dots scatter across actual fire pixels (not uniform circles) |
| 💧 **Water Splash FX** | Physics-based particle system — gravity, drag, alpha fading for realistic water animation |
| 🟢 **Fire Pixel Overlay** | Semi-transparent green tint shows exactly which pixels are flagged as fire |
| 📸 **Snapshot Capture** | Save annotated frames with one click |
| 🎛️ **Sensitivity Control** | Adjust detection threshold in real-time (works for both HSV and ML modes) |
| 📋 **Event Logging** | Timestamped event log for all detection activity |
| 🌐 **Public Access** | Works with localtunnel for mobile/remote testing |

---

## 🧠 Detection Modes

### HSV Mode (Classic)
Color-space based fire detection using **HSV + LAB segmentation**:
- Multi-color-space validation (HSV fire mask + LAB verification)
- Temporal consistency tracking across frames
- Good for bright, clear fire scenes
- Lower latency (CPU-only, no GPU needed)

### ML Mode (Deep Learning)
**MobileNetV3-Small** CNN trained with transfer learning:
- **95.4% accuracy**, **0.992 AUC** on validation set
- Trained with **Focal Loss** (α=0.75, γ=2.0) to handle class imbalance
- Three-phase training: frozen backbone → full fine-tune → focal gradual
- Adaptive fire localization with intensity percentile filtering and shape-based validation
- **False positive rate: 4.4%** with hardened fallback logic

---

## 📦 Project Structure

```
fire-detection-webapp/
├── app.py                          # Flask web server (main entry point)
├── requirements.txt                # Python dependencies
├── train.py                        # Initial CNN training script
├── train_transfer.py               # Transfer learning training script
├── detection/
│   ├── __init__.py
│   └── fire_detector.py            # HSV+LAB fire detection engine
├── effects/
│   ├── __init__.py
│   └── water_splash.py             # Particle physics water splash engine
├── ml_model/
│   ├── __init__.py
│   ├── config.py                   # Training configuration dataclass
│   ├── fire_classifier.py          # Original compact CNN classifier
│   └── fire_classifier_transfer.py # MobileNetV3 transfer learning classifier
├── saved_models/
│   ├── fire_cnn.pth                # Trained compact CNN weights
│   ├── fire_transfer_mobilenet.pth # Trained MobileNetV3 weights
│   └── best_threshold.json         # Optimal threshold (Youden's J)
├── training_plots/
│   ├── training_curves.png         # Initial CNN training curves
│   └── transfer_training_curves.png # Transfer learning curves
├── static/
│   ├── css/
│   │   └── style.css               # Dark-themed UI styles
│   └── js/
│       └── app.js                  # Frontend application logic
├── templates/
│   └── index.html                  # Single-page application HTML
└── uploads/                        # Uploaded and processed files
```

---

## 🚀 Installation

### Prerequisites
- Python 3.9 or higher
- pip (Python package manager)
- A webcam (optional, for server camera mode)

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/fire-detection-webapp.git
cd fire-detection-webapp
```

### 2. Create a Virtual Environment (Recommended)

```bash
python3 -m venv venv
source venv/bin/activate   # Linux/Mac
# or
venv\Scripts\activate      # Windows
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

The core dependencies are:
- **Flask** — Web framework
- **OpenCV** — Image/video processing and camera access
- **NumPy** — Numerical computation
- **Pillow** — Unicode-capable text rendering on frames

> **For ML mode**, you also need PyTorch:
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
> ```
> The app gracefully falls back to HSV-only mode if PyTorch is unavailable.

### 4. Run the Application

```bash
python3 app.py
```

The server starts on **http://127.0.0.1:5000**.

### 5. (Optional) Public Access with localtunnel

```bash
npx localtunnel --port 5000
```

Or use the installed version:
```bash
lt --port 5000
```

This gives you a public URL to access the app from your phone or other devices.

---

## 📖 How to Use

### 💻 Desktop: Server Camera
1. Open the app in your browser
2. Click **"🖥️ Server Cam"** to start the connected webcam
3. The live feed shows:
   - 🟢 **Green overlay** on fire pixels
   - 🟧 **Orange bounding boxes** with confidence % on detected regions
   - 🎯 **Blue/amber target dots** (center crosshair + satellite scatter)
   - 💧 **Animated water splash particles** (physics-based)
   - 📊 **Status HUD** with FPS, region count, and mode indicator

### 📱 Mobile: Phone/Device Camera
1. Open the app on your phone (use localtunnel URL)
2. Click **"📱 Phone Cam"** and grant camera permission
3. Frames are sent to the server at ~4 FPS for detection
4. Annotations appear overlaid on the live video feed
5. The rear/environment camera is used by default

### 🖼️ Photo Analysis
1. Switch to the **"Photo Upload"** tab
2. Drag-and-drop an image, or click to select one
3. View the original and processed result side-by-side
4. Detection results show region count and confidence per region

### 🎬 Video Analysis
1. Switch to the **"Video Upload"** tab
2. Upload a video file (MP4, AVI, MOV, MKV, WEBM — max 500MB)
3. The video is processed frame-by-frame with smart frame skipping
4. Stream the annotated result once processing completes

### ⚙️ Controls
| Control | Description |
|---------|-------------|
| **Sensitivity slider** | Adjust detection sensitivity (HSV threshold or ML confidence cutoff) |
| **Mode toggle** | Switch between HSV and ML detection modes |
| **📸 Capture** | Save the current annotated frame as a snapshot (opens in new tab) |
| **⏹ Stop** | Stop the active camera |
| **Event Log** | Timestamped log of all detection events |

---

## 🧪 Training Your Own Model

Two training scripts are included:

### Compact CNN (`train.py`)
A lightweight convolutional network for baseline fire classification.

```bash
python3 train.py
```

### MobileNetV3 Transfer Learning (`train_transfer.py`)
Higher accuracy model with transfer learning (recommended):

```bash
python3 train_transfer.py
```

Training configuration can be modified in `ml_model/config.py`:
- Dataset path
- Batch size, learning rate, epochs
- Focal loss parameters (α, γ)
- Data augmentation settings
- Model save location

---

## 🔧 API Endpoints

| Method | Route | Description |
|--------|-------|-------------|
| GET | `/` | Main application page |
| GET | `/video_feed` | MJPEG stream from server webcam |
| POST | `/camera/start` | Start the server webcam |
| POST | `/camera/stop` | Stop the server webcam |
| POST | `/camera/snapshot` | Capture snapshot of latest frame |
| GET | `/camera/status` | Get camera FPS and active status |
| POST | `/detect/frame` | Send a single frame for detection (phone camera) |
| POST | `/upload/photo` | Upload an image for fire detection |
| POST | `/upload/video` | Upload a video for processing |
| GET | `/video/status/<file_id>` | Get video processing status |
| GET | `/processed_video_feed/<file_id>` | MJPEG stream of processed video |
| GET | `/result/photo/<file_id>` | Retrieve a processed image |
| POST | `/settings/sensitivity` | Adjust detection sensitivity |
| GET/POST | `/settings/detection_mode` | Get/set detection mode (hsv/ml) |

---

## 📊 Performance

| Metric | HSV Mode | ML Mode |
|--------|----------|---------|
| **Accuracy** | ~85-90% (scene-dependent) | **95.4%** |
| **AUC** | N/A | **0.992** |
| **False Positive Rate** | Varies (more sensitive to sunlight) | **4.4%** |
| **Latency** | ~5-15ms per frame | ~50-150ms per frame (CPU) |
| **GPU Required** | No | No (runs on CPU) |
| **Best For** | Clear, bright flames | Complex scenes, varying lighting |

---

## 🛠️ Tech Stack

- **Backend**: Python, Flask, OpenCV, NumPy, Pillow
- **Machine Learning**: PyTorch, MobileNetV3-Small, Focal Loss, Transfer Learning
- **Frontend**: HTML5, CSS3, JavaScript (vanilla), Canvas API
- **Camera**: OpenCV VideoCapture (server) + WebRTC getUserMedia (phone)
- **Streaming**: MJPEG over HTTP (multipart/x-mixed-replace)

---

## 📝 License

MIT License — feel free to use, modify, and distribute.

---

## 🙏 Acknowledgments

- Fire detection dataset used for training: [Fire Detection Dataset](https://www.kaggle.com/datasets/phylake1337/fire-dataset) on Kaggle
- MobileNetV3 architecture by Howard et al., 2019
- Built with OpenCV and PyTorch
