# Troubleshooting Guide

## Installation Issues

### Issue: `ModuleNotFoundError: No module named 'cv2'`

**Solution:**
```bash
pip install opencv-python
# or
pip install -r requirements.txt
```

---

## Haar Cascade Issues

### Issue: Webcam opens but no faces are detected

**Possible Causes & Solutions:**

1. **Poor lighting conditions**
   - Increase lighting around yourself
   - Move to brighter area
   - Adjust webcam angle

2. **Face too small or too far**
   - Move closer to camera
   - Adjust `HAAR_MIN_SIZE` in config.py (default: (30, 30))

3. **Face at unusual angle**
   - Face the camera directly
   - Haar Cascade works best with frontal faces

4. **Too strict parameters**
   - Lower `HAAR_MIN_NEIGHBORS` in config.py (default: 5 → try 3)
   - Lower scale factor (1.3 → 1.1)

```python
# In config.py - Make more sensitive:
HAAR_MIN_NEIGHBORS = 3        # Lower = more detections
HAAR_SCALE_FACTOR = 1.1       # Lower = more thorough
HAAR_MIN_SIZE = (20, 20)      # Smaller = detects smaller faces
```

### Issue: Too many false positives (detecting non-faces)

**Solution - Increase strictness:**
```python
# In config.py:
HAAR_MIN_NEIGHBORS = 7        # Higher = stricter
HAAR_SCALE_FACTOR = 1.4       # Higher = faster but less thorough
```

### Issue: Very low FPS / Slow performance

**Solutions:**
1. Reduce frame resolution in config.py:
```python
FRAME_WIDTH = 480
FRAME_HEIGHT = 360
```

2. Skip frames:
```python
frame_count = 0
while True:
    frame_count += 1
    if frame_count % 2 == 0:  # Process every 2nd frame
        # Run detection
```

3. Close other applications using CPU

---

## YOLO Issues

### Issue: `FileNotFoundError: yolov3.weights not found`

**Solution:**
1. Download the three required files:
   - yolov3.weights (236 MB)
   - yolov3.cfg
   - coco.names

2. Place them in the project directory:
```
object detection/
├── yolov3.weights
├── yolov3.cfg
└── coco.names
```

3. Verify:
```bash
python -c "from utils import validate_yolo_files; validate_yolo_files()"
```

**Download Links:**
- Weights: https://pjreddie.com/media/files/yolov3.weights
- Config & Names: https://github.com/AlexeyAB/darknet

### Issue: YOLO is very slow (1-2 FPS)

**Causes & Solutions:**

1. **Running on CPU (normal)**
   - Use smaller YOLO variant (YOLOv3-tiny)
   - Reduce input size:
```python
# In config.py:
YOLO_INPUT_SIZE = (320, 320)  # From (416, 416)
```

2. **GPU acceleration** (if available):
   - Install CUDA and cuDNN
   - Modify in yolo_detection.py:
```python
self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
```

3. **Reduce resolution:**
```python
FRAME_WIDTH = 480
FRAME_HEIGHT = 360
```

### Issue: YOLO not detecting any objects

**Solutions:**

1. **Lower confidence threshold:**
```python
# In config.py:
YOLO_CONFIDENCE_THRESHOLD = 0.3  # From 0.5
```

2. **Check NMS threshold:**
```python
YOLO_NMS_THRESHOLD = 0.3  # From 0.4
```

3. **Verify model files**
```bash
python -c "import cv2; net = cv2.dnn.readNet('yolov3.weights', 'yolov3.cfg'); print('Model loaded')"
```

### Issue: Incorrect object classification

**Possible Reasons:**
- YOLO accuracy varies by object type
- Some objects trained better than others in COCO dataset
- Low lighting affects accuracy

**Solutions:**
- Improve lighting
- Ensure objects are clearly visible
- Try different confidence thresholds

---

## Webcam Issues

### Issue: `cv2.error: (-215:Assertion failed) !empty() in function 'cvtColor'`

**Cause:** Webcam is not returning frames properly

**Solutions:**
1. Restart the application
2. Check if another app is using the camera
3. Try different camera index:
```python
# In your code:
cap = cv2.VideoCapture(1)  # Try index 1, 2, etc.
```

### Issue: Webcam opens but freezes after a few seconds

**Solutions:**
1. Release resources properly:
```python
cap.release()
cv2.destroyAllWindows()
```

2. Add error checking:
```python
while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to read frame")
        break
```

3. Restart webcam:
```python
cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)  # Disable autofocus
```

---

## Image/Video File Issues

### Issue: `cv2.error: unknown file format` when reading image

**Solutions:**
1. Check file path is correct:
```python
import os
print(os.path.exists('image.jpg'))  # Should print True
```

2. Verify file format is supported:
   - Supported: JPG, PNG, BMP, TIFF
   - Use absolute path:
```python
detector.detect_from_image('C:/Users/YourName/image.jpg')
```

3. Check file is not corrupted:
```bash
# Test with valid image first
python -c "import cv2; print(cv2.imread('test.jpg').shape)"
```

### Issue: Video plays too fast or too slow

**Solution - Adjust frame delay:**
```python
fps = cap.get(cv2.CAP_PROP_FPS)
frame_delay = int(1000 / fps)  # in milliseconds
cv2.waitKey(frame_delay)  # Adjust playback speed
```

---

## Performance Tuning

### For Maximum Speed:
```python
# In config.py
HAAR_MIN_NEIGHBORS = 3
HAAR_SCALE_FACTOR = 1.5
YOLO_INPUT_SIZE = (320, 320)
YOLO_CONFIDENCE_THRESHOLD = 0.7
FRAME_WIDTH = 480
FRAME_HEIGHT = 360
```

### For Maximum Accuracy:
```python
# In config.py
HAAR_MIN_NEIGHBORS = 8
HAAR_SCALE_FACTOR = 1.1
YOLO_INPUT_SIZE = (416, 416)
YOLO_CONFIDENCE_THRESHOLD = 0.3
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
```

---

## Memory Issues

### Issue: High memory usage / Out of memory error

**Solutions:**
1. Skip frames:
```python
skip_frames = 5
while True:
    for _ in range(skip_frames):
        cap.read()
    ret, frame = cap.read()
    # Process frame
```

2. Reduce frame size:
```python
frame = cv2.resize(frame, (320, 240))
```

3. Process single frame instead of keeping history:
```python
# Don't store frames in lists
frames = []  # Bad - accumulates memory
frame    # Good - single frame
```

---

## Display Issues

### Issue: Window shows but doesn't update

**Solution:**
```python
cv2.imshow("Title", frame)
cv2.waitKey(1)  # Required for display update
```

### Issue: Cannot see output - window off-screen

**Solution - Reposition window:**
```python
cv2.namedWindow('Detection', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Detection', 800, 600)
cv2.moveWindow('Detection', 100, 100)  # Move to top-left
cv2.imshow('Detection', frame)
```

---

## Debugging Tips

### Enable Verbose Output:
```python
import cv2
print(f"OpenCV version: {cv2.__version__}")
print(f"Available backends: {cv2.dnn.getAvailableBackends()}")
```

### Test Cascade Loading:
```python
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)
print(f"Cascade loaded: {not face_cascade.empty()}")
```

### Save Detection Results:
```python
output_path = 'detections/output.jpg'
cv2.imwrite(output_path, frame)
print(f"Saved to {output_path}")
```

---

## Common Error Messages

| Error | Cause | Solution |
|-------|-------|----------|
| `CAP_PROP_FRAME_WIDTH` type error | Integer index issue | Use `cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)` |
| No such file | Path incorrect | Check absolute path |
| Segmentation fault | Memory corruption | Restart Python |
| CUDA error | GPU issue | Use CPU backend |
| Shape mismatch | Image format wrong | Verify image dimensions |

---

## Getting Help

1. **Check OpenCV docs:** https://docs.opencv.org/
2. **Check YOLO docs:** https://github.com/AlexeyAB/darknet
3. **Review examples.py** for working code
4. **Enable debug output** to identify issues
5. **Test with sample code** before custom code

---

**Last Updated:** April 2026
**Version:** 1.0
