# Quick Start Guide

## 5-Minute Setup

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Run the Program
```bash
python main.py
```

### Step 3: Choose Detection Method
- Select **Option 1** for Haar Cascade (Face Detection)
- Select **Option 2** for YOLO (General Object Detection)

---

## For Haar Cascade (Immediate Use)

**No additional setup needed!** OpenCV provides cascades by default.

```bash
python haar_cascade_detection.py
```

**Try these options:**
1. Real-time Webcam Detection
2. Face Detection with Eyes

---

## For YOLO (One-Time Setup)

### Download YOLO Files
Download these files and place them in the project folder:

1. **yolov3.weights** (236 MB)
   - [Direct Download](https://pjreddie.com/media/files/yolov3.weights)

2. **yolov3.cfg**
   - From: https://github.com/AlexeyAB/darknet/blob/master/cfg/yolov3.cfg

3. **coco.names**
   - From: https://github.com/AlexeyAB/darknet/blob/master/data/coco.names

### Verify Setup
```bash
python -c "from utils import validate_yolo_files; validate_yolo_files()"
```

### Run YOLO
```bash
python yolo_detection.py
```

---

## Basic Usage Examples

### Face Detection from Webcam
```python
from haar_cascade_detection import HaarCascadeDetector

detector = HaarCascadeDetector()
detector.detect_from_webcam()
```

### Face Detection in Image
```python
detector.detect_from_image('photo.jpg')
```

### Object Detection from Webcam
```python
from yolo_detection import YOLODetector

detector = YOLODetector()
detector.detect_from_webcam()
```

### Object Detection in Image
```python
detector.detect_from_image('photo.jpg')
```

---

## Keyboard Controls

### Haar Cascade & YOLO
- **q** - Quit the detection window
- **p** - Pause/Resume (video mode only)

---

## Common Issues & Solutions

| Issue | Solution |
|-------|----------|
| Webcam not opening | Check if another app uses camera, restart |
| YOLO files not found | Download and place in project directory |
| Low FPS | Reduce frame resolution in config.py |
| No detections | Lower confidence threshold in config.py |
| High CPU usage | Reduce resolution or close other apps |

---

## File Locations

Your project should look like this after YOLO setup:

```
object detection/
├── main.py
├── haar_cascade_detection.py
├── yolo_detection.py
├── config.py
├── utils.py
├── requirements.txt
├── README.md
├── QUICK_START.md
├── yolov3.weights          ← Download this
├── yolov3.cfg              ← Download this
└── coco.names              ← Download this
```

---

## Performance Tips

### For Faster Detection
1. Lower resolution: `FRAME_WIDTH = 480, FRAME_HEIGHT = 360`
2. Reduce accuracy: `HAAR_MIN_NEIGHBORS = 3`
3. Increase thresholds: `YOLO_CONFIDENCE_THRESHOLD = 0.7`

### For Better Accuracy
1. Higher resolution: `FRAME_WIDTH = 1280, FRAME_HEIGHT = 720`
2. More neighbors: `HAAR_MIN_NEIGHBORS = 7`
3. Lower thresholds: `YOLO_CONFIDENCE_THRESHOLD = 0.3`

---

## Next Steps

1. ✅ Run basic detection
2. ✅ Experiment with different settings
3. ✅ Try on your own images/videos
4. ✅ Read full documentation in README.md
5. ✅ Check VIVA_QUESTIONS.md for theory

---

**Ready to detect?** Run: `python main.py`
