import cv2
import numpy as np
import os

# 1. Load the pre-trained AI classifiers (Haar Cascades)
# These are built into OpenCV to detect faces and eyes specifically with glasses.
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
# Note: ‘eye_tree_eyeglasses’ is designed to find eyes specifically through glasses.
eye_glass_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye_tree_eyeglasses.xml')

def main():
    # 2. Open the camera using DirectShow (more stable on Windows)
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    
    # Set explicitly to 640x480 for consistent results
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Live Specs Detection Active!")
    print("Press 'q' on your keyboard to quit.")

    while True:
        # 3. Capture a single frame from the live video
        ret, frame = cap.read()
        if not ret:
            break

        # Convert to grayscale for faster processing by the AI
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 4. Detect Faces
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        person_count = len(faces)

        # UI: Draw a Black Banner at the top for the text to live in
        cv2.rectangle(frame, (0, 0), (640, 50), (0, 0, 0), -1)
        # Person Count on Banner
        cv2.putText(frame, f"TOTAL PERSONS: {person_count}", (10, 35), 
                    cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 255), 2)

        for (x, y, w, h) in faces:
            # Draw a box around the face
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            
            roi_gray = gray[y:y+h, x:x+w]
            roi_color = frame[y:y+h, x:x+w]

            # 5. Detect Eye-Glasses (Strictness 30)
            glasses = eye_glass_cascade.detectMultiScale(roi_gray, 1.1, 30, minSize=(30, 30))

            if len(glasses) > 0:
                label = "Wearing Specs"
                color = (0, 255, 0) # Green
            else:
                label = "No Specs"
                color = (0, 0, 255) # Red

            # Thick, bold label on screen
            cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_DUPLEX, 0.9, color, 2)

        # 6. Show the single, clear output window
        cv2.imshow('Project 2 AI: Final Live Detection', frame)

        # 7. Check if the user pressed 'q' to stop recording
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # 8. Clean up and close
    cap.release()
    cv2.destroyAllWindows()
    print("Live detection stopped.")

if __name__ == "__main__":
    main()
