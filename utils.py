"""
Utility functions for object detection
"""

import cv2
import numpy as np
from config import (
    BOUNDING_BOX_COLOR, BOUNDING_BOX_THICKNESS,
    TEXT_COLOR, TEXT_FONT, TEXT_SCALE, TEXT_THICKNESS
)


def draw_bounding_boxes(frame, boxes, labels=None):
    """
    Draw bounding boxes and labels on frame
    
    Args:
        frame: Input frame
        boxes: List of bounding boxes [(x, y, w, h), ...]
        labels: List of labels for each box (optional)
    
    Returns:
        Frame with drawn boxes
    """
    for i, (x, y, w, h) in enumerate(boxes):
        cv2.rectangle(frame, (x, y), (x + w, y + h), 
                     BOUNDING_BOX_COLOR, BOUNDING_BOX_THICKNESS)
        
        if labels and i < len(labels):
            cv2.putText(frame, labels[i], (x, y - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, TEXT_SCALE,
                       TEXT_COLOR, TEXT_THICKNESS)
    
    return frame


def display_fps(frame, fps):
    """
    Display FPS on frame
    
    Args:
        frame: Input frame
        fps: Frames per second
    
    Returns:
        Frame with FPS displayed
    """
    cv2.putText(frame, f"FPS: {fps:.2f}", (10, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    return frame


def resize_frame(frame, width=640, height=480):
    """
    Resize frame to specified dimensions
    
    Args:
        frame: Input frame
        width: Target width
        height: Target height
    
    Returns:
        Resized frame
    """
    return cv2.resize(frame, (width, height))


def validate_yolo_files():
    """
    Check if YOLO files exist
    
    Returns:
        Boolean indicating if all files are present
    """
    import os
    from config import YOLO_CONFIG, YOLO_WEIGHTS, YOLO_NAMES
    
    files = [YOLO_CONFIG, YOLO_WEIGHTS, YOLO_NAMES]
    missing = [f for f in files if not os.path.exists(f)]
    
    if missing:
        print("Missing YOLO files:")
        for f in missing:
            print(f"  - {f}")
        print("\nDownload from: https://github.com/AlexeyAB/darknet")
        return False
    return True


def get_system_info():
    """
    Display system and OpenCV information
    """
    print("=" * 50)
    print("OBJECT DETECTION SYSTEM")
    print("=" * 50)
    print(f"OpenCV Version: {cv2.__version__}")
    print(f"NumPy Version: {np.__version__}")
    print("=" * 50)
