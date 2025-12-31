from ultralytics import YOLO
import torch

def train_model():
    # Check GPU availability
    if torch.cuda.is_available():
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        device = 0
    else:
        print("WARNING: GPU not found. Training will be slow on CPU.")
        device = 'cpu'

    # Load the model
    # Using yolov8n.pt for stability and testing (yolov8x is likely too heavy for CPU)
    print("Loading YOLOv8n model...")
    model = YOLO('yolov8n.pt')

    # Training Configuration
    # Merging User requirements:
    # - Model: yolov8n (was x)
    # - Image Size: 640 (was 1024, reduced for CPU)
    # - Epochs: 200
    # - Batch: 8 (Fixed small batch)
    # - Optimizer: AdamW
    # - LR: cos_lr=True
    # - Pretrained: True
    # - Augmentations: (HSV, Mosaic, MixUp etc are default or tuned below)
    # - Patience: 0 (Disable early stopping)
    
    # Augmentation Hyperparameters (Approximate based on request and standard high-aug settings)
    # hsv_h, hsv_s, hsv_v, degrees, translate, scale, shear, perspective, flipud, fliplr, mosaic, mixup
    
    print("Starting training...")
    try:
        results = model.train(
            data='data.yaml',
            epochs=200,
            imgsz=640,          # Reduced from 1024
            batch=8,            # Fixed batch size
            workers=0,          # Required for Windows to avoid multiprocessing errors
            device=device,
            optimizer='AdamW',
            lr0=0.001,
            lrf=0.01,
            cos_lr=True,
            
            # Augmentations
            hsv_h=0.015,
            hsv_s=0.7,
            hsv_v=0.4,
            degrees=0.0,
            translate=0.1,
            scale=0.5,
            shear=0.0,
            perspective=0.0,
            flipud=0.0,
            fliplr=0.5,
            mosaic=1.0,
            mixup=0.1,
            copy_paste=0.0,
            
            patience=0,
            save=True,
            exist_ok=True,
            project='runs/train',
            name='yellow_plant_yolov8n', # Updated name
            verbose=True,
            plots=True,
            val=True,
        )
        print("Training completed successfully.")
        print(f"Results saved to {results.save_dir}")
        
    except Exception as e:
        print(f"An error occurred during training: {e}")

if __name__ == '__main__':
    # Ensure this is run within if __name__ == '__main__': for multiprocessing (Windows)
    train_model()
