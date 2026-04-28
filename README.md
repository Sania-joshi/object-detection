# Real-Time Object Detection System

A comprehensive Python-based object detection system implementing both **Haar Cascade Classifiers** (classical machine learning) and **YOLO v3** (deep learning) for real-time object detection from webcam, images, and videos.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8.0-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## 🎯 Project Overview

This project demonstrates the practical implementation and comparison of two fundamental object detection techniques:

- **Haar Cascade**: Fast, classical machine learning approach (Viola-Jones algorithm)
- **YOLO v3**: State-of-the-art deep learning approach (You Only Look Once)

### Key Features

✅ Real-time face detection (Haar Cascade)  
✅ Multi-class object detection (YOLO v3 - 80 classes)  
✅ Eye and smile detection  
✅ Image and video file processing  
✅ Webcam stream processing  
✅ FPS performance monitoring  
✅ Comprehensive documentation  
✅ Educational viva questions included  

---

## 📋 Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager
- Webcam (optional, for real-time detection)

### Step 1: Clone the Repository

```bash
git clone https://github.com/Sania-joshi/object-detection.git
cd object-detection
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

This installs:
- `opencv-python==4.8.0.74`
- `numpy==1.24.3`

### Step 3: Download YOLO Files (One-Time Setup)

For YOLO v3 object detection, download these files and place them in the project directory:

**Automatic Download:**
```bash
python -c "
import urllib.request
import os

files = [
    ('https://pjreddie.com/media/files/yolov3.weights', 'yolov3.weights'),
    ('https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov3.cfg', 'yolov3.cfg'),
    ('https://raw.githubusercontent.com/AlexeyAB/darknet/master/data/coco.names', 'coco.names')
]

for url, filename in files:
    if not os.path.exists(filename):
        print(f'Downloading {filename}...')
        urllib.request.urlretrieve(url, filename)
        print(f'{filename} downloaded')
"
```

**Manual Download:**
- **yolov3.weights** (236 MB): [Direct Link](https://pjreddie.com/media/files/yolov3.weights)
- **yolov3.cfg**: [GitHub](https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov3.cfg)
- **coco.names**: [GitHub](https://raw.githubusercontent.com/AlexeyAB/darknet/master/data/coco.names)

---

## 🚀 Quick Start

### Run the System

```bash
python main.py
```

### Choose Detection Method

```
OBJECT DETECTION SYSTEM - MAIN MENU
==================================================
1. Haar Cascade Face Detection
2. YOLO Object Detection
3. Exit
==================================================

Enter your choice (1-3): 
```

---

## 📖 Usage Guide

### Haar Cascade Face Detection

```bash
python main.py
# Select Option 1
```

**Features:**
1. Real-time Webcam Detection
2. Face Detection with Eyes
3. Face Detection with Smiles
4. Face Detection with Eyes and Smiles
5. Detect Faces in Image
6. Detect Faces in Video

**Example:**
```python
from haar_cascade_detection import HaarCascadeDetector

detector = HaarCascadeDetector()
detector.detect_from_webcam(detect_eyes=True, detect_smiles=True)
```

### YOLO Object Detection

```bash
python main.py
# Select Option 2
```

**Features:**
1. Real-time Webcam Detection (80 object classes)
2. Detect Objects in Image
3. Detect Objects in Video

**Example:**
```python
from yolo_detection import YOLODetector

detector = YOLODetector()
detector.detect_from_webcam()
```

### Keyboard Controls

- **q** - Quit detection window
- **p** - Pause/Resume (video mode only)

---

## 📁 Project Structure

```
object-detection/
├── main.py                          # Main entry point
├── haar_cascade_detection.py        # Haar Cascade implementation
├── yolo_detection.py                # YOLO implementation
├── config.py                        # Configuration settings
├── utils.py                         # Utility functions
├── examples.py                      # 12+ example scripts
│
├── yolov3.weights                  # YOLO model weights (236 MB)
├── yolov3.cfg                      # YOLO configuration
├── coco.names                      # YOLO class labels
│
├── README.md                       # Full documentation
├── QUICK_START.md                  # Fast setup guide
├── VIVA_QUESTIONS.md               # Interview prep (Q&A + theory)
├── TROUBLESHOOTING.md              # Common issues & solutions
├── requirements.txt                # Python dependencies
└── LICENSE                         # MIT License
```

---

## 🎓 Theory & Concepts

### Haar Cascade Classifier

**Algorithm:** Viola-Jones (2001)

**Key Components:**
- Haar-like features (rectangular features)
- Integral images for fast computation (O(1) time)
- AdaBoost for feature selection
- Cascade of classifiers for speed

**Advantages:**
- Very fast (30-60+ FPS)
- Low computational requirements
- Easy to implement
- Good for face/eye detection

**Limitations:**
- Limited to pre-trained objects
- Sensitive to lighting and pose variations
- Poor performance on complex backgrounds

**Formula - Integral Image:**
$$I(x,y) = I(x-1,y) + I(x,y-1) - I(x-1,y-1) + f(x,y)$$

### YOLO v3 (You Only Look Once)

**Algorithm:** Redmon et al. (2016)

**Key Features:**
- Treats detection as regression problem
- Single forward pass (detects all objects at once)
- Convolutional Neural Network (CNN) based
- Non-Maximum Suppression (NMS) for post-processing

**Architecture:**
- Input: 416×416 image
- 53 convolutional layers
- 80 object classes (COCO dataset)
- 3 detection scales

**Advantages:**
- High accuracy (mAP ~57%)
- Detects 80 object classes
- Robust to scale and lighting variations
- Real-time performance

**Limitations:**
- Requires higher computational power
- Needs GPU for optimal performance
- Higher setup complexity

**Formula - Confidence Score:**
$$\text{Confidence} = P(\text{Object}) \times IoU(\text{pred, truth})$$

**Non-Maximum Suppression:**
$$IoU = \frac{|A \cap B|}{|A \cup B|}$$

---

## 📊 Performance Comparison

| Aspect | Haar Cascade | YOLO v3 |
|--------|--------------|---------|
| **Speed** | 30-60+ FPS | 5-15 FPS (CPU) |
| **Accuracy** | Moderate | High (mAP ~57%) |
| **Classes** | 1 (Face) | 80 classes |
| **Robustness** | Low | High |
| **CPU Usage** | 5-15% | 80-95% |
| **Memory** | ~20 MB | ~500 MB |
| **Setup** | Ready to use | Requires download |

---

## 🔧 Configuration

Edit `config.py` to customize parameters:

```python
# Haar Cascade Sensitivity
HAAR_SCALE_FACTOR = 1.3          # Lower = more thorough
HAAR_MIN_NEIGHBORS = 5            # Lower = more sensitive
HAAR_MIN_SIZE = (30, 30)          # Minimum face size

# YOLO Accuracy
YOLO_CONFIDENCE_THRESHOLD = 0.5   # Lower = more detections
YOLO_NMS_THRESHOLD = 0.4          # NMS filtering

# Display & Performance
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
FPS_DISPLAY = True
```

---

## 📚 Documentation

- **README.md** - Complete project documentation
- **QUICK_START.md** - 5-minute setup guide
- **VIVA_QUESTIONS.md** - Interview prep with 12+ Q&A + theory explanations
- **TROUBLESHOOTING.md** - Solutions for common issues
- **examples.py** - 12+ working code examples

---

## 🎓 Viva Questions Included

1. Explain the working principle of Haar Cascade classifiers
2. Compare Haar Cascade and YOLO object detection
3. Define integral image and its role in Haar features
4. Explain Non-Maximum Suppression (NMS) in YOLO
5. List real-world applications of object detection
6. Why is YOLO faster than traditional algorithms?
7. What are the limitations of Haar Cascades?
8. How does OpenCV support real-time vision tasks?

👉 See `VIVA_QUESTIONS.md` for detailed answers!

---

## 💡 Use Cases

### Computer Vision Applications

- **Surveillance & Security**: Real-time monitoring, intrusion detection
- **Autonomous Vehicles**: Traffic sign detection, pedestrian tracking
- **Smart Retail**: Customer counting, shelf monitoring
- **Healthcare**: Medical imaging, tumor detection
- **Manufacturing**: Quality control, defect detection
- **Smart Home**: Activity recognition, presence detection
- **Sports Analytics**: Player tracking, action recognition

---

## 🛠️ Troubleshooting

### Webcam Not Opening
- Check if another application is using the camera
- Verify camera permissions
- Restart the application

### YOLO Files Not Found
- Ensure all 3 files are downloaded
- Check file names: `yolov3.weights`, `yolov3.cfg`, `coco.names`
- See TROUBLESHOOTING.md for detailed help

### Low FPS Performance
- Reduce frame resolution in `config.py`
- Close other applications
- For YOLO, consider GPU acceleration (requires CUDA)

👉 See `TROUBLESHOOTING.md` for more solutions!

---

## 📖 References

### Textbooks
1. Gonzalez, R. C., & Woods, R. E. (2018). *Digital Image Processing* (4th ed.). Pearson.
2. Bradski, G., & Kaehler, A. (2008). *Learning OpenCV*. O'Reilly Media.
3. Szeliski, R. (2010). *Computer Vision: Algorithms and Applications*. Springer.

### Research Papers
- Viola, P., & Jones, M. (2001). Rapid Object Detection using a Boosted Cascade of Simple Features
- Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). You Only Look Once: Unified, Real-Time Object Detection

### Resources
- [OpenCV Official Documentation](https://docs.opencv.org/)
- [YOLO Official Repository](https://github.com/AlexeyAB/darknet)
- [OpenCV Cascade Classifier Docs](https://docs.opencv.org/master/db/d28/tutorial_cascade_classifier.html)

---

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## 👤 Author

**Sania Joshi**

- GitHub: [@Sania-joshi](https://github.com/Sania-joshi)
- Project: Real-Time Object Detection System

---

## 🤝 Contributing

Contributions are welcome! Please feel free to:
1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## ⭐ Star This Repository

If you found this project helpful, please consider giving it a star! ⭐

---

## 📧 Support

For questions or issues, please open an issue on GitHub or contact through the repository.

---

## 📈 Project Status

- ✅ Haar Cascade Implementation - Complete
- ✅ YOLO v3 Integration - Complete
- ✅ Real-time Webcam Detection - Complete
- ✅ Image/Video Processing - Complete
- ✅ Documentation - Complete
- ✅ Example Scripts - Complete
- 🚀 Ready for Production Use

---

## 🎯 Next Steps

1. Clone the repository
2. Install dependencies: `pip install -r requirements.txt`
3. Download YOLO files (see installation guide)
4. Run: `python main.py`
5. Choose detection method and explore!

---

**Version:** 1.0  
**Last Updated:** April 2026  
**Status:** Production Ready ✅

