"""
Main entry point for the Object Detection System
Provides menu to choose between Haar Cascade and YOLO detection
"""

import cv2
from utils import get_system_info


def main_menu():
    """Display main menu and handle user selection"""
    get_system_info()
    
    while True:
        print("\nOBJECT DETECTION SYSTEM - MAIN MENU")
        print("=" * 50)
        print("1. Haar Cascade Face Detection")
        print("2. YOLO Object Detection")
        print("3. Exit")
        print("=" * 50)
        
        choice = input("\nEnter your choice (1-3): ").strip()
        
        if choice == '1':
            print("\n" + "=" * 50)
            print("Starting Haar Cascade Face Detection...")
            print("=" * 50)
            try:
                from haar_cascade_detection import main as haar_main
                haar_main()
            except Exception as e:
                print(f"Error: {e}")
        
        elif choice == '2':
            print("\n" + "=" * 50)
            print("Starting YOLO Object Detection...")
            print("=" * 50)
            print("\nNote: YOLO requires pre-downloaded model files:")
            print("  - yolov3.weights")
            print("  - yolov3.cfg")
            print("  - coco.names")
            print("\nDownload from: https://github.com/AlexeyAB/darknet")
            try:
                from yolo_detection import main as yolo_main
                yolo_main()
            except FileNotFoundError as e:
                print(f"Error: {e}")
            except Exception as e:
                print(f"Error: {e}")
        
        elif choice == '3':
            print("\nThank you for using Object Detection System!")
            print("Exiting...")
            break
        
        else:
            print("Invalid choice. Please try again.")


if __name__ == "__main__":
    try:
        main_menu()
    except KeyboardInterrupt:
        print("\n\nProgram interrupted by user. Exiting...")
    except Exception as e:
        print(f"An error occurred: {e}")
