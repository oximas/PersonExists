import cv2
import numpy as np
from cvzone.FaceMeshModule import FaceMeshDetector

# --- Initialization ---
cap = cv2.VideoCapture(0)
detector = FaceMeshDetector(maxFaces=1)

# Window & UI settings
DISPLAY_SIZE = (500, 500)
TEXT_POS = (150, 250)


# --- Main Loop ---
while True:

    # Prepare display frame
    display_frame = np.zeros((*DISPLAY_SIZE, 3), dtype=np.uint8)

    # Read camera frame
    ret, camera_frame = cap.read()
    if not ret:
        print("Error: Failed to read camera.")
        break

    # Flip for natural movement
    camera_frame = cv2.flip(camera_frame, flipCode=1)

    # Detect face mesh
    frame, faces = detector.findFaceMesh(camera_frame, draw=True)

    # --- Face Count Display ---
    people_count = len(faces) if faces else 0
    color = (20, 255, 20) if people_count > 0 else (255, 20, 20)

    cv2.putText(display_frame,
                f"People Count = {people_count}",
                TEXT_POS,
                cv2.FONT_HERSHEY_COMPLEX,
                0.7,
                color,
                2)

    # --- Footer Info ---
    cv2.putText(display_frame,
                "Person Detector",
                (10, DISPLAY_SIZE[1] - 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2)

    cv2.putText(display_frame,
                "By Omar Ahmed and Omar Ashraf - Embedded Systems",
                (10, DISPLAY_SIZE[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1)

    # --- Show Windows ---
    cv2.imshow("Camera Feed", frame)
    cv2.imshow("Counter Display", display_frame)

    # Exit key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# --- Cleanup ---
cap.release()
cv2.destroyAllWindows()
