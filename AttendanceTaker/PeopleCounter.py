import cv2
import numpy as np
from ultralytics import YOLO  # type:ignore
from collections import Counter


class PeopleCounter:
    def __init__(self, model_path="yolov8n.pt", total_frames=10):
        """
        Initialize the CountPeople class.
        
        Args:
            model_path (str): Path to the YOLO model
            total_frames (int): Number of frames to capture for stable detection
        """
        self.model = YOLO(model_path)
        self.total_frames = total_frames
        self.cap = None
    
    def _initialize_camera(self):
        """Initialize camera if not already initialized"""
        if self.cap is None or not self.cap.isOpened():
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                raise RuntimeError("Failed to open camera")
    
    def _release_camera(self):
        """Release camera resources"""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
    
    def capture_and_count(self):
        """
        Capture frames and return the most stable detection.
        
        Returns:
            tuple: (stable_frame, people_count, all_counts)
                - stable_frame: numpy array with rectangles drawn around detected people
                - people_count: the most stable count of people
                - all_counts: list of all detected counts for debugging
        """
        try:
            self._initialize_camera()
            
            frame_data = []
            print(f"Capturing {self.total_frames} frames for stable detection...")
            
            # Capture frames
            for i in range(self.total_frames):
                ret, camera_frame = self.cap.read()
                if not ret:
                    print(f"Warning: Failed to read frame {i+1}")
                    continue
                
                # Flip for natural movement
                camera_frame = cv2.flip(camera_frame, flipCode=1)
                
                # Run YOLO detection
                results = self.model(camera_frame)
                people_count = 0
                boxes = []
                
                for r in results[0].boxes:
                    cls = int(r.cls[0])
                    if cls == 0:  # class 0 = person
                        people_count += 1
                        x1, y1, x2, y2 = r.xyxy[0].int().tolist()
                        boxes.append((x1, y1, x2, y2))
                
                # Store frame data
                frame_data.append((camera_frame.copy(), people_count, boxes))
                print(f"Frame {i+1}/{self.total_frames}: Detected {people_count} people")
            
            if not frame_data:
                raise RuntimeError("No frames were captured successfully")
            
            # Find most stable count
            people_counts = [data[1] for data in frame_data]
            count_frequency = Counter(people_counts)
            most_stable_count = count_frequency.most_common(1)[0][0]
            
            print(f"\nMost stable people count: {most_stable_count}")
            print(f"Frequency: {count_frequency[most_stable_count]}/{len(frame_data)} frames")
            print(f"All counts: {people_counts}")
            
            # Find frame with stable count
            stable_frame = None
            stable_boxes = None
            
            for frame, count, boxes in frame_data:
                if count == most_stable_count:
                    stable_frame = frame
                    stable_boxes = boxes
                    break
            
            if stable_frame is None:
                raise RuntimeError("Could not find stable frame")
            
            # Draw rectangles on stable frame
            for (x1, y1, x2, y2) in stable_boxes:
                cv2.rectangle(stable_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Add text overlay
            cv2.putText(stable_frame,
                        f"People Count: {most_stable_count}",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2)
            
            return stable_frame, most_stable_count, people_counts
        
        finally:
            self._release_camera()
    
    def __del__(self):
        """Cleanup when object is destroyed"""
        self._release_camera()


# Example usage
if __name__ == "__main__":
    counter = PeopleCounter()
    
    try:
        stable_image, count, all_counts = counter.capture_and_count()
        
        print(f"\n=== Detection Complete ===")
        print(f"Stable people count: {count}")
        print(f"All detections: {all_counts}")
        
        # Display the result
        cv2.imshow("People Counter", stable_image)
        print("\nPress any key to exit...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
    except Exception as e:
        print(f"Error: {e}")