import os
import shutil
import csv
import yaml
from pathlib import Path

# Paths
DATASET1_DIR = Path("c:/Users/gopik/Downloads/stressed plant detection.v4i.yolov8")
DATASET2_DIR = Path("c:/Users/gopik/Downloads/yellow leaves data")
OUTPUT_DIR = Path("c:/Users/gopik/OneDrive/Desktop/pricision agri detection/dataset")

# Class Mappings
# Dataset 1: 0 (stressed-plants) -> 3 (stressed_plant)
DS1_MAPPING = {0: 3}

# Dataset 2: 'Stressed Leaves' -> 1 (yellow_leaf)
# We handle the text label mapping manually
DS2_TEXT_MAPPING = {
    'Stressed Leaves': 1,
    'yellow_leaf': 1,
    'yellow_plant': 2,
    'stressed_plant': 3,
    'unhealthy_plant': 3,
    'healthy': 0
}

def create_structure():
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    for split in ['train', 'valid', 'test']:
        (OUTPUT_DIR / split / 'images').mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / split / 'labels').mkdir(parents=True, exist_ok=True)

def process_dataset1():
    print("Processing Dataset 1 (Stressed Plant Detection)...")
    splits = {'train': 'train', 'valid': 'valid', 'test': 'test'} # Folder names might vary slightly, but standard is train/valid/test
    # Check actual folder names in dataset1
    # User listing showed: test, train, valid.
    
    for split_name, folder_name in splits.items():
        src_images = DATASET1_DIR / folder_name / 'images'
        src_labels = DATASET1_DIR / folder_name / 'labels'
        
        dest_images = OUTPUT_DIR / split_name / 'images'
        dest_labels = OUTPUT_DIR / split_name / 'labels'
        
        if not src_images.exists():
            print(f"  Warning: {src_images} does not exist.")
            continue

        for img_file in src_images.glob('*.*'):
            if img_file.suffix.lower() not in ['.jpg', '.jpeg', '.png', '.bmp']: 
                continue
                
            # Copy Image
            shutil.copy2(img_file, dest_images / img_file.name)
            
            # Process Label
            label_file = src_labels / f"{img_file.stem}.txt"
            if label_file.exists():
                new_lines = []
                with open(label_file, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if not parts: continue
                        class_id = int(parts[0])
                        new_class_id = DS1_MAPPING.get(class_id, class_id) # Default to 3 if mapping works? No, explicit mapping.
                        # Wait, if class_id is 0, map to 3.
                        
                        # Reconstruct line
                        new_line = f"{new_class_id} {' '.join(parts[1:])}\n"
                        new_lines.append(new_line)
                
                with open(dest_labels / label_file.name, 'w') as f:
                    f.writelines(new_lines)
            else:
                # Create empty label file if image exists but no label? YOLO convention.
                # Or maybe it's background.
                pass

def convert_bbox_to_yolo(size, box):
    dw = 1. / size[0]
    dh = 1. / size[1]
    x = (box[0] + box[1]) / 2.0
    y = (box[2] + box[3]) / 2.0
    w = box[1] - box[0]
    h = box[3] - box[2]
    x = x * dw
    w = w * dw
    y = y * dh
    h = h * dh
    return (x, y, w, h)

def process_dataset2():
    print("Processing Dataset 2 (Yellow Leaves Data)...")
    splits = ['train', 'valid', 'test']
    
    for split in splits:
        src_dir = DATASET2_DIR / split
        csv_file = src_dir / '_annotations.csv'
        
        dest_images = OUTPUT_DIR / split / 'images'
        dest_labels = OUTPUT_DIR / split / 'labels'
        
        if not csv_file.exists():
            print(f"  Warning: {csv_file} does not exist.")
            continue
            
        print(f"  Processing {split}...")
        
        # Read CSV and group by filename
        file_annotations = {}
        with open(csv_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                filename = row['filename']
                if filename not in file_annotations:
                    file_annotations[filename] = []
                file_annotations[filename].append(row)
        
        # Process files
        for filename, anns in file_annotations.items():
            src_img_path = src_dir / filename
            if not src_img_path.exists():
                # Try finding it? Sometimes CSV filename differs slightly or path issues.
                # Assuming simple relation for now.
                print(f"    Missing image: {filename}")
                continue
            
            # Copy Image with prefix to avoid collision if any (though likely unique)
            # Prefixing ds2_ just in case
            new_filename = f"ds2_{filename}"
            shutil.copy2(src_img_path, dest_images / new_filename)
            
            # Create Label File
            label_filename = Path(new_filename).stem + ".txt"
            with open(dest_labels / label_filename, 'w') as f:
                for ann in anns:
                    label_text = ann['class']
                    class_id = DS2_TEXT_MAPPING.get(label_text, -1)
                    
                    if class_id == -1:
                        print(f"    Warning: Unknown class '{label_text}' in {filename}. Skipping annotation.")
                        continue
                        
                    width = int(ann['width'])
                    height = int(ann['height'])
                    xmin = int(ann['xmin'])
                    ymin = int(ann['ymin'])
                    xmax = int(ann['xmax'])
                    ymax = int(ann['ymax'])
                    
                    b = (xmin, xmax, ymin, ymax)
                    bb = convert_bbox_to_yolo((width, height), b)
                    
                    f.write(f"{class_id} {bb[0]:.6f} {bb[1]:.6f} {bb[2]:.6f} {bb[3]:.6f}\n")

def create_yaml():
    yaml_content = {
        'path': str(OUTPUT_DIR.resolve()),
        'train': 'train/images',
        'val': 'valid/images',
        'test': 'test/images',
        'nc': 4,
        'names': ['healthy_plant', 'yellow_leaf', 'yellow_plant', 'stressed_plant']
    }
    
    with open(OUTPUT_DIR.parent / 'data.yaml', 'w') as f:
        yaml.dump(yaml_content, f, default_flow_style=False)

if __name__ == "__main__":
    create_structure()
    process_dataset1()
    process_dataset2()
    create_yaml()
    print("Data preparation complete.")
