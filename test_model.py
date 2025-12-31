from ultralytics import YOLO
import os
import glob
import random
import cv2

def test_model():
    # Load the best trained model
    model_path = r'c:\Users\gopik\OneDrive\Desktop\pricision agri detection\runs\train\yellow_plant_yolov8n\weights\best.pt'
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        return

    model = YOLO(model_path)

    # Test directory
    test_images_dir = r'c:\Users\gopik\OneDrive\Desktop\pricision agri detection\dataset\test\images'
    
    # Run validation on the test set to get metrics
    print("Running validation on test set...")
    metrics = model.val(data='data.yaml', split='test')
    print("Map50:", metrics.box.map50)
    print("Map50-95:", metrics.box.map)

    # Run inference on a few sample images
    jpg_files = glob.glob(os.path.join(test_images_dir, '*.jpg')) + glob.glob(os.path.join(test_images_dir, '*.png'))
    
    if jpg_files:
        # Pick 3 random images
        sample_images = random.sample(jpg_files, min(3, len(jpg_files)))
        
        print(f"\nRunning prediction on {len(sample_images)} sample images...")
        results = model.predict(sample_images, save=True, show=True)
        
        for result in results:
            print(f"Results saved to {result.save_dir}")
    else:
        print("No images found in test directory to predict.")

if __name__ == '__main__':
    test_model()
