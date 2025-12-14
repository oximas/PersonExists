import cv2
import numpy as np
from ultralytics import YOLO  # type:ignore
from collections import Counter


class PeopleCounter:
    def __init__(self, model_path="yolov8n.pt", total_frames=10,url=0):
        """
        Initialize the CountPeople class.
        
        Args:
            model_path (str): Path to the YOLO model
            total_frames (int): Number of frames to capture for stable detection
        """
        self.model = YOLO(model_path)
        self.total_frames = total_frames
        self.cap = None
        self.url=url
    
    def _initialize_camera(self):
        """Initialize camera if not already initialized"""
        if self.cap is None or not self.cap.isOpened():
            self.cap = cv2.VideoCapture(self.url)
            if not self.cap.isOpened():
                raise RuntimeError("Failed to open camera")
    
    def _release_camera(self):
        """Release camera resources"""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
    
    def capture(self):
        """
        Capture frames from the camera.
        
        Returns:
            list: List of captured frames (numpy arrays)
        """
        try:
            self._initialize_camera()
            
            frames = []
            print(f"Capturing {self.total_frames} frames...")
            
            for i in range(self.total_frames):
                ret, camera_frame = self.cap.read()
                if not ret:
                    print(f"Warning: Failed to read frame {i+1}")
                    continue
                
                # Flip for natural movement
                camera_frame = cv2.flip(camera_frame, flipCode=1)
                frames.append(camera_frame.copy())
                print(f"Frame {i+1}/{self.total_frames}: Captured")
            
            if not frames:
                raise RuntimeError("No frames were captured successfully")
            
            return frames
        
        finally:
            self._release_camera()
    
    def stable_detect(self, frames):
        """
        Perform detection on frames and return the most stable detection.
        
        Args:
            frames (list): List of frames (numpy arrays) to process
        
        Returns:
            tuple: (stable_frame_with_rects, people_count, rects_list, all_counts)
                - stable_frame_with_rects: Image with rectangles drawn
                - people_count: Most stable count of people
                - rects_list: List of rectangles [(x1, y1, x2, y2), ...]
                - all_counts: List of all detected counts for debugging
        """
        frame_data = []
        
        print(f"Running detection on {len(frames)} frames...")
        
        for i, frame in enumerate(frames):
            # Run YOLO detection
            results = self.model(frame)
            people_count = 0
            boxes = []
            
            for r in results[0].boxes:
                cls = int(r.cls[0])
                if cls == 0:  # class 0 = person
                    people_count += 1
                    x1, y1, x2, y2 = r.xyxy[0].int().tolist()
                    boxes.append((x1, y1, x2, y2))
            
            # Store frame data
            frame_data.append((frame, people_count, boxes))
            print(f"Frame {i+1}/{len(frames)}: Detected {people_count} people")
        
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
                stable_frame = frame.copy()
                stable_boxes = boxes
                break
        
        if stable_frame is None:
            raise RuntimeError("Could not find stable frame")
        
        # Draw rectangles on stable frame
        stable_frame_with_rects = stable_frame.copy()
        for (x1, y1, x2, y2) in stable_boxes:
            cv2.rectangle(stable_frame_with_rects, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        
        
        return stable_frame_with_rects, most_stable_count, stable_boxes, people_counts
    
    def get_people_images_as_list(self, image, rects):
        """
        Extract individual people from image based on bounding boxes.
        
        Args:
            image (numpy.ndarray): The full image containing people
            rects (list): List of rectangles [(x1, y1, x2, y2), ...] for each person
        
        Returns:
            list: List of cropped images, each containing one person
        """
        people_images = []
        
        for i, (x1, y1, x2, y2) in enumerate(rects):
            # Ensure coordinates are within image bounds
            height, width = image.shape[:2]
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(width, x2)
            y2 = min(height, y2)
            
            # Crop the person from the image
            person_image = image[y1:y2, x1:x2].copy()
            
            if person_image.size > 0:  # Check if crop is valid
                people_images.append(person_image)
                print(f"Extracted person {i+1}: {person_image.shape}")
            else:
                print(f"Warning: Invalid crop for person {i+1}")
        
        print(f"\nExtracted {len(people_images)} people images")
        return people_images
    
    def label_faces_in_image(self, image, rects):
        """
        Label each person in the image with their detected name.
        
        Args:
            image (numpy.ndarray): The full image containing people
            rects (list): List of rectangles [(x1, y1, x2, y2), ...] for each person    
        Returns:
            numpy.ndarray: The original image with names labeled above each person
        """
        # Create a copy of the image to draw on
        labeled_image = image.copy()
        
        print("\n=== Labeling Faces in Image ===")
        
        for i, (x1, y1, x2, y2) in enumerate(rects):
            # Ensure coordinates are within image bounds
            height, width = image.shape[:2]
            x1_crop = max(0, x1)
            y1_crop = max(0, y1)
            x2_crop = min(width, x2)
            y2_crop = min(height, y2)
            
            # Crop the person from the image
            person_image = image[y1_crop:y2_crop, x1_crop:x2_crop].copy()
            
            if person_image.size == 0:
                print(f"Warning: Invalid crop for person {i+1}")
                continue
            
            # Get the person's name using the black box function
            name = self.get_person_name(person_image)
            print(f"Person {i+1}: {name}")
            
            # Calculate text position (above the bounding box)
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.8
            thickness = 2
            text_size = cv2.getTextSize(name, font, font_scale, thickness)[0]
            
            # Position text above the bounding box
            text_x = x1
            text_y = y1 - 10
            
            # Make sure text doesn't go off the top of the image
            if text_y < text_size[1] + 10:
                text_y = y1 + text_size[1] + 10  # Place it inside the box instead
            
            # Draw background rectangle for text
            padding = 5
            cv2.rectangle(labeled_image,
                        (text_x - padding, text_y - text_size[1] - padding),
                        (text_x + text_size[0] + padding, text_y + padding),
                        (0, 0, 0),
                        -1)
            
            # Draw the name on the image
            cv2.putText(labeled_image,
                    name,
                    (text_x, text_y),
                    font,
                    font_scale,
                    (0, 255, 0),
                    thickness)
        
        print(f"Labeled {len(rects)} people in the image")
        return labeled_image
    
    def get_person_name(self,image):
        """
        Black box function that returns person's name from image.
        This is just a placeholder for demonstration.
        """
        return "Unknown Person"
    
    def add_names_to_images(self, people_images):
        """
        Add person names to their respective images.
        
        Args:
            people_images (list): List of cropped person images
        
        Returns:
            list: List of images with names overlaid on them
        """
        labeled_images = []
        
        print("\n=== Identifying People ===")
        for i, person_img in enumerate(people_images):
            # Get the person's name using the black box function
            name = self.get_person_name(person_img)
            print(f"Person {i+1}: {name}")
            
            # Create a copy to draw on
            labeled_img = person_img.copy()
            
            # Get image dimensions
            height, width = labeled_img.shape[:2]
            
            # Calculate text size for background
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            thickness = 2
            text_size = cv2.getTextSize(name, font, font_scale, thickness)[0]
            
            # Draw background rectangle for text
            text_x = 5
            text_y = 25
            padding = 5
            cv2.rectangle(labeled_img, 
                         (text_x - padding, text_y - text_size[1] - padding),
                         (text_x + text_size[0] + padding, text_y + padding),
                         (0, 0, 0),
                         -1)
            
            # Draw the name on the image
            cv2.putText(labeled_img,
                       name,
                       (text_x, text_y),
                       font,
                       font_scale,
                       (0, 255, 0),
                       thickness)
            
            labeled_images.append(labeled_img)
        
        return labeled_images
    
    def capture_and_count(self):
        """
        Convenience method that combines capture and stable_detect.
        
        Returns:
            tuple: (stable_frame, people_count, rects, all_counts)
        """
        frames = self.capture()
        stable_frame, count, rects, all_counts = self.stable_detect(frames)
        return stable_frame, count, rects, all_counts
    
    def __del__(self):
        """Cleanup when object is destroyed"""
        self._release_camera()


# Example usage
if __name__ == "__main__":
    
    counter = PeopleCounter()
    
    try:
        # Method 1: Using the all-in-one function
        stable_image, count, rects, all_counts = counter.capture_and_count()
        
        print(f"\n=== Detection Complete ===")
        print(f"Stable people count: {count}")
        print(f"All detections: {all_counts}")
        
        # Extract individual people images
        people_images = counter.get_people_images_as_list(stable_image, rects)
        # Add text overlay
        
        # Add names to each person's image
        labeled_people_images = counter.add_names_to_images(people_images)
        
        labeld_people_image = counter.label_faces_in_image(stable_image,rects)

        cv2.putText(stable_image,
                    f"Stable Count: {count} people",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2)
        # Display the result
        cv2.imshow("Stable Detection", stable_image)
        
        # Display individual people with their names
        for i, labeled_img in enumerate(labeled_people_images):
            cv2.imshow(f"Person {i+1}", labeled_img)
        
        cv2.imshow("Single image with faces", labeld_people_image)
        
        print("\nPress any key to exit...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
    except Exception as e:
        print(f"Error: {e}")
    
    # Method 2: Using modular approach
    """print("\n\n=== Alternative: Modular Approach ===")
    try:
        counter2 = PeopleCounter()
        
        # Step 1: Capture frames
        frames = counter2.capture()
        
        # Step 2: Detect people in frames
        stable_img, count, rects, counts = counter2.stable_detect(frames)
        
        # Step 3: Extract individual people
        people_imgs = counter2.get_people_images_as_list(stable_img, rects)
        
        print(f"Found {len(people_imgs)} people")
        
    except Exception as e:
        print(f"Error: {e}")"""