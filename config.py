"""
Configuration file for object detection system
"""

# Haar Cascade paths (Built-in with OpenCV)
HAAR_FACE_CASCADE = 'face_detector'  # Built-in
HAAR_EYE_CASCADE = 'eye_detector'    # Built-in

# Haar Cascade parameters
HAAR_SCALE_FACTOR = 1.3
HAAR_MIN_NEIGHBORS = 5
HAAR_MIN_SIZE = (30, 30)

# YOLO configuration paths (Download from official source)
YOLO_CONFIG = 'yolov3.cfg'
YOLO_WEIGHTS = 'yolov3.weights'
YOLO_NAMES = 'coco.names'

# YOLO parameters
YOLO_INPUT_SIZE = (416, 416)
YOLO_SCALE = 1/255.0
YOLO_CONFIDENCE_THRESHOLD = 0.5
YOLO_NMS_THRESHOLD = 0.4

# Drawing parameters
BOUNDING_BOX_COLOR = (0, 255, 0)
BOUNDING_BOX_THICKNESS = 2
TEXT_COLOR = (255, 255, 255)
TEXT_FONT = 'HERSHEY_SIMPLEX'
TEXT_SCALE = 0.5
TEXT_THICKNESS = 2

# Video parameters
WEBCAM_INDEX = 0
FPS_DISPLAY = True
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
