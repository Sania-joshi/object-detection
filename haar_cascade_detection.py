"""
Real-Time Object Detection using Haar Cascade Classifiers
Implements face and eye detection from webcam, images, and videos
"""

import cv2
import sys
import time
from config import (
    HAAR_SCALE_FACTOR, HAAR_MIN_NEIGHBORS, HAAR_MIN_SIZE,
    BOUNDING_BOX_COLOR, BOUNDING_BOX_THICKNESS,
    TEXT_COLOR, TEXT_FONT, TEXT_SCALE, TEXT_THICKNESS,
    WEBCAM_INDEX, FPS_DISPLAY, FRAME_WIDTH, FRAME_HEIGHT
)
from utils import draw_bounding_boxes, display_fps, resize_frame


class HaarCascadeDetector:
    """Haar Cascade based object detector"""
    
    def __init__(self):
        """Initialize Haar Cascade classifiers"""
        # Load cascades from OpenCV data
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml'
        )
        self.smile_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_smile.xml'
        )
        
        if self.face_cascade.empty():
            raise RuntimeError("Failed to load face cascade")
    
    def detect_faces(self, gray_frame):
        """
        Detect faces in grayscale frame
        
        Args:
            gray_frame: Grayscale image
        
        Returns:
            List of (x, y, w, h) tuples for detected faces
        """
        faces = self.face_cascade.detectMultiScale(
            gray_frame,
            scaleFactor=HAAR_SCALE_FACTOR,
            minNeighbors=HAAR_MIN_NEIGHBORS,
            minSize=HAAR_MIN_SIZE
        )
        return faces
    
    def detect_eyes(self, gray_face):
        """
        Detect eyes in a face region
        
        Args:
            gray_face: Grayscale face region
        
        Returns:
            List of (x, y, w, h) tuples for detected eyes
        """
        eyes = self.eye_cascade.detectMultiScale(
            gray_face,
            scaleFactor=1.1,
            minNeighbors=10,
            minSize=(15, 15)
        )
        return eyes
    
    def detect_smiles(self, gray_face):
        """
        Detect smiles in a face region
        
        Args:
            gray_face: Grayscale face region
        
        Returns:
            List of (x, y, w, h) tuples for detected smiles
        """
        smiles = self.smile_cascade.detectMultiScale(
            gray_face,
            scaleFactor=1.8,
            minNeighbors=20,
            minSize=(25, 25)
        )
        return smiles
    
    def draw_detections(self, frame, faces, draw_eyes=False, draw_smiles=False):
        """
        Draw face detections on frame
        
        Args:
            frame: Input frame
            faces: Detected faces
            draw_eyes: Whether to detect and draw eyes
            draw_smiles: Whether to detect and draw smiles
        
        Returns:
            Frame with drawn detections
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        for (x, y, w, h) in faces:
            # Draw face box
            cv2.rectangle(frame, (x, y), (x + w, y + h),
                         BOUNDING_BOX_COLOR, BOUNDING_BOX_THICKNESS)
            cv2.putText(frame, 'Face', (x, y - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, TEXT_SCALE,
                       TEXT_COLOR, TEXT_THICKNESS)
            
            # Detect eyes
            if draw_eyes:
                roi_gray = gray[y:y + h, x:x + w]
                eyes = self.detect_eyes(roi_gray)
                for (ex, ey, ew, eh) in eyes:
                    cv2.circle(frame, (x + ex + ew // 2, y + ey + eh // 2),
                              eh // 2, (255, 0, 0), 2)
            
            # Detect smiles
            if draw_smiles:
                roi_gray = gray[y:y + h, x:x + w]
                smiles = self.detect_smiles(roi_gray)
                for (sx, sy, sw, sh) in smiles:
                    cv2.rectangle(frame, (x + sx, y + sy),
                                 (x + sx + sw, y + sy + sh),
                                 (0, 255, 255), 2)
        
        return frame
    
    def detect_from_webcam(self, detect_eyes=False, detect_smiles=False):
        """
        Real-time face detection from webcam
        
        Args:
            detect_eyes: Whether to detect eyes
            detect_smiles: Whether to detect smiles
        """
        cap = cv2.VideoCapture(WEBCAM_INDEX)
        
        if not cap.isOpened():
            print("Error: Cannot open webcam")
            return
        
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        
        print("Face Detection Started (Press 'q' to quit)")
        print("Features enabled:")
        print(f"  - Eye Detection: {detect_eyes}")
        print(f"  - Smile Detection: {detect_smiles}")
        
        prev_time = time.time()
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                print("Error: Failed to capture frame")
                break
            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.detect_faces(gray)
            
            frame = self.draw_detections(frame, faces, detect_eyes, detect_smiles)
            
            # Display FPS
            if FPS_DISPLAY:
                current_time = time.time()
                fps = 1 / (current_time - prev_time)
                prev_time = current_time
                frame = display_fps(frame, fps)
            
            # Display face count
            cv2.putText(frame, f"Faces: {len(faces)}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            cv2.imshow("Real-Time Face Detection (Haar Cascade)", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
    
    def detect_from_image(self, image_path, detect_eyes=False, detect_smiles=False):
        """
        Detect faces in an image
        
        Args:
            image_path: Path to image file
            detect_eyes: Whether to detect eyes
            detect_smiles: Whether to detect smiles
        """
        frame = cv2.imread(image_path)
        
        if frame is None:
            print(f"Error: Cannot read image from {image_path}")
            return
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.detect_faces(gray)
        
        frame = self.draw_detections(frame, faces, detect_eyes, detect_smiles)
        
        # Display face count
        cv2.putText(frame, f"Faces: {len(faces)}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.imshow("Face Detection - Image", frame)
        print(f"Detected {len(faces)} faces. Press any key to close.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    def detect_from_video(self, video_path, detect_eyes=False, detect_smiles=False):
        """
        Detect faces in a video
        
        Args:
            video_path: Path to video file
            detect_eyes: Whether to detect eyes
            detect_smiles: Whether to detect smiles
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"Error: Cannot open video {video_path}")
            return
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_delay = int(1000 / fps) if fps > 0 else 30
        
        print(f"Playing video at {fps} FPS")
        print("Press 'q' to quit")
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                print("End of video reached")
                break
            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.detect_faces(gray)
            
            frame = self.draw_detections(frame, faces, detect_eyes, detect_smiles)
            
            cv2.putText(frame, f"Faces: {len(faces)}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.imshow("Face Detection - Video", frame)
            
            if cv2.waitKey(frame_delay) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()


def main():
    """Main function"""
    detector = HaarCascadeDetector()
    
    print("\n" + "=" * 60)
    print("HAAR CASCADE FACE DETECTION")
    print("=" * 60)
    
    while True:
        print("\nOptions:")
        print("1. Real-time Webcam Detection")
        print("2. Face Detection with Eyes")
        print("3. Face Detection with Smiles")
        print("4. Face Detection with Eyes and Smiles")
        print("5. Detect Faces in Image")
        print("6. Detect Faces in Video")
        print("7. Exit")
        
        choice = input("\nEnter choice (1-7): ").strip()
        
        if choice == '1':
            detector.detect_from_webcam()
        elif choice == '2':
            detector.detect_from_webcam(detect_eyes=True)
        elif choice == '3':
            detector.detect_from_webcam(detect_smiles=True)
        elif choice == '4':
            detector.detect_from_webcam(detect_eyes=True, detect_smiles=True)
        elif choice == '5':
            image_path = input("Enter image path: ").strip()
            detector.detect_from_image(image_path)
        elif choice == '6':
            video_path = input("Enter video path: ").strip()
            detector.detect_from_video(video_path)
        elif choice == '7':
            print("Exiting...")
            break
        else:
            print("Invalid choice. Please try again.")


if __name__ == "__main__":
    main()
