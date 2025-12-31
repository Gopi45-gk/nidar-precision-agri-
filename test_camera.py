from ultralytics import YOLO
import cv2
import cvzone
import math
import time

def test_camera():
    # Load the trained model
    # Adjust path if necessary to point to the correct best.pt
    model_path = r'c:\Users\gopik\OneDrive\Desktop\pricision agri detection\runs\train\yellow_plant_yolov8n\weights\best.pt'
    print(f"Loading model from: {model_path}")
    
    try:
        model = YOLO(model_path)
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # Class names (must match training data.yaml)
    # 0: healthy_plant, 1: yellow_leaf, 2: yellow_plant, 3: stressed_plant
    class_names = ['healthy_plant', 'yellow_leaf', 'yellow_plant', 'stressed_plant']

    # Initialize Camera
    urls_to_try = [
        'http://10.52.198.152:8889/stream/',
        'http://10.52.198.152:8889/stream',
        'http://10.52.198.152:8889/?action=stream',
        'http://10.52.198.152:8889/pid_mjpeg'
    ]
    
    cap = None
    for url in urls_to_try:
        print(f"Trying connection to: {url}")
        cap = cv2.VideoCapture(url)
        if cap.isOpened():
             print(f"Success: Connected to {url}")
             break
        cap.release() # Release failed capture
    # cap = cv2.VideoCapture(0) # Default webcam backup 
    
    cap.set(3, 1280) # Width
    cap.set(4, 720)  # Height

    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    print("Starting camera feed. Press 'q' to exit.")

    prev_frame_time = 0
    new_frame_time = 0

    while True:
        new_frame_time = time.time()
        success, img = cap.read()
        
        if not success:
            print("Failed to read frame.")
            break

        # Run inference
        results = model(img, stream=True)

        for r in results:
            boxes = r.boxes
            for box in boxes:
                # Bounding Box
                x1, y1, x2, y2 = box.xyxy[0]
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                w, h = x2 - x1, y2 - y1
                
                # Confidence
                conf = math.ceil((box.conf[0] * 100)) / 100
                
                # Class Name
                cls = int(box.cls[0])
                current_class = class_names[cls] if cls < len(class_names) else f"Class {cls}"

                # Draw Visuals if confidence is high enough
                if conf > 0.3:
                    # Color based on class
                    color = (0, 255, 0) # Default Green
                    if current_class == 'yellow_leaf':
                        color = (0, 255, 255) # Yellow
                    elif current_class == 'stressed_plant':
                        color = (0, 0, 255) # Red
                    elif current_class == 'yellow_plant':
                         color = (0, 165, 255) # Orange-ish

                    cvzone.cornerRect(img, (x1, y1, w, h), l=9, rt=2, colorR=color)
                    cvzone.putTextRect(img, f'{current_class} {conf}', (max(0, x1), max(35, y1)), scale=1, thickness=1, offset=5, colorR=color)

        # FPS Calculation
        fps = 1 / (new_frame_time - prev_frame_time)
        prev_frame_time = new_frame_time
        cv2.putText(img, f'FPS: {int(fps)}', (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

        cv2.imshow("Plant Disease Detection", img)

        # Exit on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    test_camera()
