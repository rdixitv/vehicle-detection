import json
import os
import shutil
from pathlib import Path

from ultralytics import YOLO


def convert_coco_json_to_yolo(json_path, output_labels_dir):
    os.makedirs(output_labels_dir, exist_ok=True)
    
    with open(json_path, 'r') as f:
        coco_data = json.load(f)
        
    # Map COCO category IDs to contiguous 0-indexed YOLO IDs
    # COCO original vehicle IDs: 3 (car), 4 (motorcycle), 6 (bus), 8 (truck)
    coco_cat_ids = sorted([cat['id'] for cat in coco_data['categories']])
    cat_id_map = {cat_id: idx for idx, cat_id in enumerate(coco_cat_ids)}
    
    # Map image IDs to image metadata
    images = {img['id']: img for img in coco_data['images']}

    # Group annotations by image ID
    img_annotations = {}
    for ann in coco_data['annotations']:
        img_id = ann['image_id']
        if img_id not in img_annotations:
            img_annotations[img_id] = []
        img_annotations[img_id].append(ann)

    # Process each image and write its corresponding .txt file
    for img_id, anns in img_annotations.items():
        img_info = images.get(img_id)
        if not img_info:
            continue

        file_name = img_info['file_name']
        img_width = img_info['width']
        img_height = img_info['height']

        label_file_name = Path(file_name).stem + '.txt'
        label_file_path = os.path.join(output_labels_dir, label_file_name)

        with open(label_file_path, 'w') as lf:
            for ann in anns:
                # continuous mapped class ID
                coco_cat_id = ann['category_id']
                yolo_class_id = cat_id_map[coco_cat_id]

                # COCO bbox format: [xmin, ymin, width, height]
                xmin, ymin, w, h = ann['bbox']

                # normalized coordinates: [x_center, y_center, width, height]
                x_center = (xmin + w / 2.0) / img_width
                y_center = (ymin + h / 2.0) / img_height
                w_norm = w / img_width
                h_norm = h / img_height

                # Write to file (ensuring values don't overflow 0-1 bounds)
                lf.write(f"{yolo_class_id} {max(0.0, min(1.0, x_center))} {max(0.0, min(1.0, y_center))} {max(0.0, min(1.0, w_norm))} {max(0.0, min(1.0, h_norm))}\n")

    # Return the explicit class names mapped in order
    class_names = {idx: cat['name'] for cat in coco_data['categories'] for cat_id, idx in cat_id_map.items() if cat['id'] == cat_id}
    return [class_names[i] for i in range(len(class_names))]

def main():
    # Define paths based on your file structure
    base_data_dir = "./data"

    train_json = os.path.join(base_data_dir, "instances_train2017_vehicles.json")
    val_json = os.path.join(base_data_dir, "instances_val2017_vehicles.json")

    train_images = os.path.join(base_data_dir, "train2017_vehicles")
    val_images = os.path.join(base_data_dir, "val2017_vehicles")

    # Output directories for YOLO format labels
    train_labels = os.path.join(base_data_dir, "train2017_vehicles_labels")
    val_labels = os.path.join(base_data_dir, "val2017_vehicles_labels")

    print("Converting COCO JSON annotations to YOLO text format...")
    classes = convert_coco_json_to_yolo(train_json, train_labels)
    _ = convert_coco_json_to_yolo(val_json, val_labels)
    print(f"Conversion complete. Found classes: {classes}")

    os.makedirs("./yolo_dataset/images/train", exist_ok=True)
    os.makedirs("./yolo_dataset/images/val", exist_ok=True)
    os.makedirs("./yolo_dataset/labels/train", exist_ok=True)
    os.makedirs("./yolo_dataset/labels/val", exist_ok=True)

    print("Organizing files into YOLO standard directory structure...")
    # Symlink or copy images and generated labels into a unified directory structure
    for f in os.listdir(train_images):
        if f.endswith('.jpg'):
            shutil.copy(os.path.join(train_images, f), "./yolo_dataset/images/train/")
            lbl = Path(f).stem + '.txt'
            if os.path.exists(os.path.join(train_labels, lbl)):
                shutil.copy(os.path.join(train_labels, lbl), "./yolo_dataset/labels/train/")

    for f in os.listdir(val_images):
        if f.endswith('.jpg'):
            shutil.copy(os.path.join(val_images, f), "./yolo_dataset/images/val/")
            lbl = Path(f).stem + '.txt'
            if os.path.exists(os.path.join(val_labels, lbl)):
                shutil.copy(os.path.join(val_labels, lbl), "./yolo_dataset/labels/val/")

    # Generate final clean data.yaml
    yolo_yaml = f"""
path: {os.path.abspath("./yolo_dataset")}
train: images/train
val: images/val

names:
  0: car
  1: motorcycle
  2: bus
  3: truck
"""
    with open("vehicles_data.yaml", "w") as f:
        f.write(yolo_yaml.strip())
        
    print("Dataset setup complete.\nStarting YOLO training phase.")
    
    # Load a pre-trained model
    model = YOLO("yolov8n.pt") 
    
    # Train the model
    model.train(
        data="vehicles_data.yaml", 
        epochs=30,                  
        imgsz=640,                  
        batch=16,   
        device='mps',
        workers=0  
    )

if __name__ == "__main__":
    main()
