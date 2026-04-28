"""
Real-Time Object Detection using YOLO (You Only Look Once)
Implements general object detection from webcam, images, and videos
"""

import cv2
import numpy as np
import time
import os
from config import (
    YOLO_CONFIG, YOLO_WEIGHTS, YOLO_NAMES,
    YOLO_INPUT_SIZE, YOLO_SCALE, YOLO_CONFIDENCE_THRESHOLD,
    YOLO_NMS_THRESHOLD, BOUNDING_BOX_COLOR, BOUNDING_BOX_THICKNESS,
    TEXT_COLOR, TEXT_FONT, TEXT_SCALE, TEXT_THICKNESS,
    WEBCAM_INDEX, FPS_DISPLAY, FRAME_WIDTH, FRAME_HEIGHT
)
from utils import display_fps, validate_yolo_files


class YOLODetector:
    """YOLO based object detector"""
    
    def __init__(self):
        """Initialize YOLO network"""
        if not validate_yolo_files():
            raise FileNotFoundError("YOLO files not found. Please download them first.")
        
        print("Loading YOLO network...")
        self.net = cv2.dnn.readNet(YOLO_WEIGHTS, YOLO_CONFIG)
        
        # Set backend and target
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        
        # Load class names
        with open(YOLO_NAMES, 'r') as f:
            self.classes = f.read().strip().split('\n')
        
        # Generate random colors for classes
        np.random.seed(42)
        self.colors = np.random.uniform(0, 255, size=(len(self.classes), 3))
        
        # Get output layer names
        layer_names = self.net.getLayerNames()
        self.output_layers = [layer_names[i - 1] for i in self.net.getUnconnectedOutLayers()]
        
        print(f"YOLO loaded successfully!")
        print(f"Classes: {len(self.classes)}")
        print(f"Output layers: {len(self.output_layers)}")
    
    def detect_objects(self, frame):
        """
        Detect objects in frame
        
        Args:
            frame: Input frame
        
        Returns:
            boxes: List of bounding boxes
            confidences: List of confidence scores
            class_ids: List of class IDs
        """
        height, width, _ = frame.shape
        
        # Create blob from frame
        blob = cv2.dnn.blobFromImage(
            frame,
            YOLO_SCALE,
            YOLO_INPUT_SIZE,
            swapRB=True,
            crop=False
        )
        
        # Forward pass
        self.net.setInput(blob)
        outputs = self.net.forward(self.output_layers)
        
        boxes = []
        confidences = []
        class_ids = []
        
        # Parse outputs
        for output in outputs:
            for detection in output:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                
                if confidence > YOLO_CONFIDENCE_THRESHOLD:
                    # Get bounding box
                    cx, cy, w, h = (detection[0:4] * np.array([width, height, width, height])).astype('int')
                    x = int(cx - w / 2)
                    y = int(cy - h / 2)
                    
                    boxes.append([x, y, int(w), int(h)])
                    confidences.append(float(confidence))
                    class_ids.append(class_id)
        
        # Apply Non-Maximum Suppression
        indexes = cv2.dnn.NMSBoxes(boxes, confidences, YOLO_CONFIDENCE_THRESHOLD, YOLO_NMS_THRESHOLD)
        
        return boxes, confidences, class_ids, indexes
    
    def draw_detections(self, frame, boxes, confidences, class_ids, indexes):
        """
        Draw detections on frame
        
        Args:
            frame: Input frame
            boxes: List of bounding boxes
            confidences: List of confidence scores
            class_ids: List of class IDs
            indexes: Indexes of boxes to draw (from NMS)
        
        Returns:
            Frame with drawn detections
        """
        if len(indexes) > 0:
            for i in indexes.flatten():
                x, y, w, h = boxes[i]
                
                # Get color for this class
                color = self.colors[class_ids[i]]
                
                # Draw box
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, BOUNDING_BOX_THICKNESS)
                
                # Prepare label
                label = f"{self.classes[class_ids[i]]}: {confidences[i]:.2f}"
                
                # Draw label background
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, TEXT_SCALE, TEXT_THICKNESS)
                cv2.rectangle(frame, (x, y - label_size[1] - 4), (x + label_size[0], y), color, -1)
                
                # Draw label text
                cv2.putText(frame, label, (x, y - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, TEXT_SCALE,
                           (255, 255, 255), TEXT_THICKNESS)
        
        return frame
    
    def detect_from_webcam(self):
        """Real-time object detection from webcam"""
        cap = cv2.VideoCapture(WEBCAM_INDEX)
        
        if not cap.isOpened():
            print("Error: Cannot open webcam")
            return
        
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        
        print("YOLO Object Detection Started (Press 'q' to quit)")
        
        prev_time = time.time()
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                print("Error: Failed to capture frame")
                break
            
            boxes, confidences, class_ids, indexes = self.detect_objects(frame)
            frame = self.draw_detections(frame, boxes, confidences, class_ids, indexes)
            
            # Display FPS
            if FPS_DISPLAY:
                current_time = time.time()
                fps = 1 / (current_time - prev_time)
                prev_time = current_time
                frame = display_fps(frame, fps)
            
            # Display object count
            object_count = len(indexes.flatten()) if len(indexes) > 0 else 0
            cv2.putText(frame, f"Objects: {object_count}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            cv2.imshow("YOLO Real-Time Object Detection", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
    
    def detect_from_image(self, image_path):
        """
        Detect objects in image
        
        Args:
            image_path: Path to image file
        """
        if not os.path.exists(image_path):
            print(f"Error: Image not found at {image_path}")
            return
        
        frame = cv2.imread(image_path)
        
        if frame is None:
            print(f"Error: Cannot read image from {image_path}")
            return
        
        boxes, confidences, class_ids, indexes = self.detect_objects(frame)
        frame = self.draw_detections(frame, boxes, confidences, class_ids, indexes)
        
        # Display object count
        object_count = len(indexes.flatten()) if len(indexes) > 0 else 0
        cv2.putText(frame, f"Objects: {object_count}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.imshow("YOLO Object Detection - Image", frame)
        print(f"Detected {object_count} objects. Press any key to close.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    def detect_from_video(self, video_path):
        """
        Detect objects in video
        
        Args:
            video_path: Path to video file
        """
        if not os.path.exists(video_path):
            print(f"Error: Video not found at {video_path}")
            return
        
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"Error: Cannot open video {video_path}")
            return
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_delay = int(1000 / fps) if fps > 0 else 30
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"Playing video: {fps} FPS, {total_frames} frames")
        print("Press 'q' to quit or 'p' to pause")
        
        paused = False
        
        while True:
            if not paused:
                ret, frame = cap.read()
                
                if not ret:
                    print("End of video reached")
                    break
                
                boxes, confidences, class_ids, indexes = self.detect_objects(frame)
                frame = self.draw_detections(frame, boxes, confidences, class_ids, indexes)
                
                # Display frame info
                current_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
                cv2.putText(frame, f"Frame: {current_frame}/{total_frames}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            cv2.imshow("YOLO Object Detection - Video", frame)
            
            key = cv2.waitKey(frame_delay) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('p'):
                paused = not paused
        
        cap.release()
        cv2.destroyAllWindows()


def main():
    """Main function"""
    try:
        detector = YOLODetector()
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return
    
    print("\n" + "=" * 60)
    print("YOLO OBJECT DETECTION")
    print("=" * 60)
    
    while True:
        print("\nOptions:")
        print("1. Real-time Webcam Detection")
        print("2. Detect Objects in Image")
        print("3. Detect Objects in Video")
        print("4. Exit")
        
        choice = input("\nEnter choice (1-4): ").strip()
        
        if choice == '1':
            detector.detect_from_webcam()
        elif choice == '2':
            image_path = input("Enter image path: ").strip()
            detector.detect_from_image(image_path)
        elif choice == '3':
            video_path = input("Enter video path: ").strip()
            detector.detect_from_video(video_path)
        elif choice == '4':
            print("Exiting...")
            break
        else:
            print("Invalid choice. Please try again.")


if __name__ == "__main__":
    main()
