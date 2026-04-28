"""
Example usage scripts for the Object Detection System
Demonstrates how to use both Haar Cascade and YOLO detectors programmatically
"""

# ============================================================================
# EXAMPLE 1: Haar Cascade - Simple Face Detection
# ============================================================================

def example_haar_simple_webcam():
    """Simple face detection from webcam"""
    from haar_cascade_detection import HaarCascadeDetector
    
    detector = HaarCascadeDetector()
    detector.detect_from_webcam()


# ============================================================================
# EXAMPLE 2: Haar Cascade - Advanced with Eyes and Smiles
# ============================================================================

def example_haar_advanced_webcam():
    """Face detection with eyes and smile detection"""
    from haar_cascade_detection import HaarCascadeDetector
    
    detector = HaarCascadeDetector()
    detector.detect_from_webcam(detect_eyes=True, detect_smiles=True)


# ============================================================================
# EXAMPLE 3: Haar Cascade - Image Processing
# ============================================================================

def example_haar_image():
    """Detect faces in an image file"""
    from haar_cascade_detection import HaarCascadeDetector
    
    detector = HaarCascadeDetector()
    
    # Detect faces with eyes
    detector.detect_from_image('path/to/image.jpg', detect_eyes=True)


# ============================================================================
# EXAMPLE 4: Haar Cascade - Video Processing
# ============================================================================

def example_haar_video():
    """Detect faces in a video file"""
    from haar_cascade_detection import HaarCascadeDetector
    
    detector = HaarCascadeDetector()
    detector.detect_from_video('path/to/video.mp4', detect_eyes=True)


# ============================================================================
# EXAMPLE 5: YOLO - Webcam Detection
# ============================================================================

def example_yolo_webcam():
    """Real-time object detection from webcam using YOLO"""
    from yolo_detection import YOLODetector
    
    try:
        detector = YOLODetector()
        detector.detect_from_webcam()
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please download YOLO files first (see README.md)")


# ============================================================================
# EXAMPLE 6: YOLO - Image Detection
# ============================================================================

def example_yolo_image():
    """Detect objects in an image using YOLO"""
    from yolo_detection import YOLODetector
    
    try:
        detector = YOLODetector()
        detector.detect_from_image('path/to/image.jpg')
    except FileNotFoundError as e:
        print(f"Error: {e}")


# ============================================================================
# EXAMPLE 7: YOLO - Video Detection
# ============================================================================

def example_yolo_video():
    """Detect objects in a video using YOLO"""
    from yolo_detection import YOLODetector
    
    try:
        detector = YOLODetector()
        detector.detect_from_video('path/to/video.mp4')
    except FileNotFoundError as e:
        print(f"Error: {e}")


# ============================================================================
# EXAMPLE 8: Comparison - Both Methods on Same Image
# ============================================================================

def example_compare_methods():
    """Compare Haar Cascade and YOLO on the same image"""
    from haar_cascade_detection import HaarCascadeDetector
    from yolo_detection import YOLODetector
    import cv2
    
    image_path = 'path/to/image.jpg'
    
    print("=" * 60)
    print("COMPARING HAAR CASCADE AND YOLO")
    print("=" * 60)
    
    # Haar Cascade
    print("\n1. Running Haar Cascade...")
    haar_detector = HaarCascadeDetector()
    haar_detector.detect_from_image(image_path)
    
    # YOLO
    print("\n2. Running YOLO...")
    try:
        yolo_detector = YOLODetector()
        yolo_detector.detect_from_image(image_path)
    except FileNotFoundError:
        print("YOLO files not found")


# ============================================================================
# EXAMPLE 9: Performance Benchmarking
# ============================================================================

def example_benchmark():
    """Benchmark both methods"""
    import time
    import cv2
    from haar_cascade_detection import HaarCascadeDetector
    from yolo_detection import YOLODetector
    
    # Load test image
    frame = cv2.imread('path/to/image.jpg')
    if frame is None:
        print("Image not found")
        return
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    print("=" * 60)
    print("PERFORMANCE BENCHMARK")
    print("=" * 60)
    
    # Benchmark Haar Cascade
    print("\nHaar Cascade - Face Detection:")
    haar_detector = HaarCascadeDetector()
    
    start = time.time()
    for _ in range(10):
        faces = haar_detector.detect_faces(gray)
    haar_time = (time.time() - start) / 10
    print(f"Average time: {haar_time*1000:.2f}ms")
    print(f"Faces found: {len(faces)}")
    
    # Benchmark YOLO
    print("\nYOLO - Object Detection:")
    try:
        yolo_detector = YOLODetector()
        
        start = time.time()
        for _ in range(10):
            boxes, confidences, class_ids, indexes = yolo_detector.detect_objects(frame)
        yolo_time = (time.time() - start) / 10
        print(f"Average time: {yolo_time*1000:.2f}ms")
        print(f"Objects found: {len(indexes.flatten()) if len(indexes) > 0 else 0}")
    except FileNotFoundError:
        print("YOLO files not found")


# ============================================================================
# EXAMPLE 10: Custom Configuration
# ============================================================================

def example_custom_config():
    """Use custom detection parameters"""
    import cv2
    from haar_cascade_detection import HaarCascadeDetector
    from config import (
        HAAR_SCALE_FACTOR, HAAR_MIN_NEIGHBORS,
        FRAME_WIDTH, FRAME_HEIGHT
    )
    
    # Create detector
    detector = HaarCascadeDetector()
    
    # Custom parameters for more sensitive detection
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    
    print("Custom configuration test (Press 'q' to quit):")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Use custom parameters for higher sensitivity
        faces = detector.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,      # Lower = more thorough
            minNeighbors=3,       # Lower = more sensitive
            minSize=(20, 20)      # Smaller minimum size
        )
        
        frame = detector.draw_detections(frame, faces)
        cv2.imshow("Custom Configuration", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()


# ============================================================================
# EXAMPLE 11: Error Handling
# ============================================================================

def example_error_handling():
    """Demonstrate proper error handling"""
    import os
    from haar_cascade_detection import HaarCascadeDetector
    from yolo_detection import YOLODetector
    
    # Example 1: Handle missing image
    print("Example 1: Handle missing image")
    try:
        detector = HaarCascadeDetector()
        detector.detect_from_image('nonexistent.jpg')
    except Exception as e:
        print(f"Caught error: {e}")
    
    # Example 2: Handle missing YOLO files
    print("\nExample 2: Handle missing YOLO files")
    try:
        detector = YOLODetector()
    except FileNotFoundError as e:
        print(f"Setup required: {e}")
        print("Please download YOLO files first")
    
    # Example 3: Handle webcam errors
    print("\nExample 3: Handle webcam errors")
    import cv2
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Webcam not available")
    else:
        print("Webcam available")
        cap.release()


# ============================================================================
# EXAMPLE 12: Running in Batch Mode
# ============================================================================

def example_batch_processing():
    """Process multiple images in batch"""
    import os
    import glob
    from haar_cascade_detection import HaarCascadeDetector
    
    image_directory = 'path/to/images'
    
    detector = HaarCascadeDetector()
    
    # Process all JPG images in directory
    image_files = glob.glob(os.path.join(image_directory, '*.jpg'))
    
    results = {}
    for image_path in image_files:
        import cv2
        frame = cv2.imread(image_path)
        if frame is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detector.detect_faces(gray)
            results[image_path] = len(faces)
            print(f"{image_path}: {len(faces)} faces")
    
    print(f"\nProcessed {len(results)} images")
    print(f"Total faces: {sum(results.values())}")


# ============================================================================
# MAIN - Choose an example to run
# ============================================================================

if __name__ == "__main__":
    import sys
    
    print("\n" + "=" * 60)
    print("OBJECT DETECTION - EXAMPLE USAGE")
    print("=" * 60)
    
    examples = {
        '1': ('Haar Cascade - Simple Webcam', example_haar_simple_webcam),
        '2': ('Haar Cascade - Advanced (Eyes + Smiles)', example_haar_advanced_webcam),
        '3': ('YOLO - Webcam Detection', example_yolo_webcam),
        '4': ('Performance Benchmark', example_benchmark),
        '5': ('Error Handling', example_error_handling),
    }
    
    print("\nAvailable Examples:")
    for key, (name, _) in examples.items():
        print(f"{key}. {name}")
    print("0. Exit")
    
    choice = input("\nSelect example (0-5): ").strip()
    
    if choice in examples:
        print(f"\nRunning: {examples[choice][0]}")
        print("=" * 60)
        try:
            examples[choice][1]()
        except Exception as e:
            print(f"Error: {e}")
    elif choice == '0':
        print("Exiting...")
    else:
        print("Invalid choice")
