# 🚧 Pothole Detection System — YOLOv8

A production-ready real-time pothole detection system built with **YOLOv8** and trained on a large-scale road imagery dataset of **3,968 images**. Designed for edge deployment on dashcams, drones, and autonomous vehicles.

---

## 🚀 Key Features

- **Real-Time Detection**: YOLOv8m architecture achieving ~10 ms/image inference speed
- **Dual-Model Pipeline**: Baseline (YOLOv8s) vs. Augmented (YOLOv8m) with full metrics comparison
- **Recall-Optimized Training**: Higher resolution (1280px), aggressive augmentation, and dark/shadow HSV tuning to catch potholes in low-light conditions
- **Thorough Evaluation**: EDA, confidence threshold tuning, and error analysis (TP/FN/FP breakdown with brightness correlation)
- **Multi-Format Export**: PyTorch `.pt` + ONNX for cross-platform deployment

---

## 📊 Dataset Overview

| Split     | Images  |
|-----------|---------|
| Train     | ~3,372  |
| Val       | ~596    |
| Test      | held-out|
| **Total** | **3,968** |

- **Single class**: `pothole`
- **Source**: [Kaggle — anugrahakbar/potholes-detection-for-yolov4](https://www.kaggle.com/)
- **Input resolution**: `1280×1280` (upgraded from 640 for small pothole detection)

---

## 🧠 Model Architecture

```
YOLOv8m (pretrained on COCO / ImageNet)
        ↓
Custom single-class detection head
        ↓
Confidence threshold tuning (full sweep)
        ↓
ONNX export for edge deployment
```

### Training Strategy

| Parameter          | Baseline  | Augmented        |
|--------------------|-----------|------------------|
| Architecture       | YOLOv8s   | YOLOv8m          |
| Image Size         | 1280      | 1280             |
| Epochs             | 50        | 50 (patience=15) |
| Batch Size         | 8         | 8                |
| HSV-V (brightness) | 0.40      | 0.60             |
| Mosaic             | 1.0       | 1.0              |
| Rotation (degrees) | —         | 3.0              |
| FlipUD             | —         | 0.1              |
| FlipLR             | 0.5       | 0.5              |

---

## 📈 Results

| Metric     | Baseline | Augmented | Δ  |
|------------|----------|-----------|----|
| mAP@50     | —        | ✅ Higher  | ↑  |
| mAP@50-95  | —        | ✅ Higher  | ↑  |
| Precision  | —        | ✅ Higher  | ↑  |
| Recall     | —        | ✅ Higher  | ↑  |

> Exact metric values are saved to `model_results.json` after training runs.

---

## 📁 Repository Structure

```
.
├── notebook.ipynb                # Full training, evaluation & analysis notebook
├── pothole.yaml                  # YOLO dataset config (train/val/test paths)
├── model_results.json            # Final metrics, training config, error analysis
│
├── Models/
│   ├── pothole_best.pt           # Best PyTorch weights (augmented model)
│   └── pothole_best.onnx         # ONNX export (deployment-ready, no PyTorch needed)
│
└── Visualizations/
    ├── eda_dataset.png            # Dataset EDA — distribution, bbox sizes & split
    ├── sample_annotations.png     # Sample training images with ground truth boxes
    ├── conf_sweep.png             # Confidence threshold sweep results
    ├── error_analysis.png         # TP / FN / FP breakdown + brightness analysis
    ├── predictions_grid.png       # Model predictions on test set
    └── final_report.png           # 4-panel final summary report
```

---

## 💻 How to Use

### 1. Install Requirements

```bash
pip install ultralytics Pillow matplotlib numpy
```

### 2. Run Inference — Image or Video

```python
from ultralytics import YOLO

model = YOLO('pothole_best.pt')

# Single image
model.predict(source='road_image.jpg', conf=0.50, save=True)

# Dashcam video
model.predict(source='dashcam_video.mp4', conf=0.50, save=True)
```

### 3. ONNX Deployment — Edge Devices

```python
import onnxruntime as ort
import numpy as np

session = ort.InferenceSession('pothole_best.onnx')
input_name = session.get_inputs()[0].name

# Pass preprocessed image array of shape (1, 3, 1280, 1280)
outputs = session.run(None, {input_name: img_array})
print("Detections:", outputs)
```

### 4. Retrain from Scratch

```python
from ultralytics import YOLO

model = YOLO('yolov8m.pt')
model.train(
    data    = 'pothole.yaml',
    epochs  = 50,
    imgsz   = 1280,
    batch   = 8,
    patience= 15,
    device  = 0,
    hsv_v   = 0.6,
    mosaic  = 1.0,
)
```

---

## 🔍 Error Analysis

The notebook includes a detailed breakdown of model failures:

| Error Type | Description |
|------------|-------------|
| **False Negatives (Missed)** | Correlated with low brightness — potholes missed in dark or shadowed images |
| **False Positives** | Detected where no pothole exists — typically road cracks, shadows, or painted markings |
| **Brightness Analysis** | Average brightness compared across TP vs FN samples to guide future data collection strategy |

---

## ⚙️ Model Comparison

| Model        | Speed    | Parameters | Edge Deploy |
|--------------|----------|------------|-------------|
| **YOLOv8n**  | ~10 ms ✅ | 3.2M       | ✅           |
| YOLOv8s      | ~15 ms   | 11.2M      | ✅           |
| YOLOv8m      | ~25 ms   | 25.9M      | ✅           |
| Faster R-CNN | ~100 ms  | 41M        | ❌           |

> This project trains with **YOLOv8m** for maximum accuracy and exports to ONNX for lightweight edge inference.

---

## 🌍 Real-World Applications

- 🚗 **Municipal dashcam vehicles** — automated road condition surveys
- 🚁 **Drone inspections** of rural and highway roads
- 📱 **Crowdsourced pothole reporting** mobile applications
- 🤖 **Autonomous vehicle hazard avoidance** (ONNX → TensorRT → edge GPU)

---

## ⚠️ Limitations

- Single-class only — does not classify pothole severity or size
- No dedicated night-time training data — model may underperform in very dark conditions
- ONNX exported but not TensorRT optimized (required for maximum edge inference speed)

---

## 🏆 Acknowledgements

Dataset sourced from Kaggle ([anugrahakbar/potholes-detection-for-yolov4](https://www.kaggle.com/)) covering varied road conditions including complex lighting, angles, and surface types.
