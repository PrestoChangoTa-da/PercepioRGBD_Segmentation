import os
import zipfile
import shutil
import json
from huggingface_hub import hf_hub_download

def custom_coco_to_yolo(annotations_dir, labels_out_dir):
    """Safely converts COCO json to YOLO segmentation text files."""
    os.makedirs(labels_out_dir, exist_ok=True)
    
    for split in ["train2017", "val2017"]:
        json_file = os.path.join(annotations_dir, f"instances_{split}.json")
        if not os.path.exists(json_file):
            print(f"  Skipping {split}, JSON not found.")
            continue
            
        print(f"  Processing {split}...")
        split_out_dir = os.path.join(labels_out_dir, split)
        os.makedirs(split_out_dir, exist_ok=True)
        
        with open(json_file, 'r') as f:
            data = json.load(f)
            
        # Map image id to metadata
        images = {img['id']: img for img in data['images']}
        
        # Group annotations by image
        from collections import defaultdict
        labels_map = defaultdict(list)
        
        for ann in data['annotations']:
            img_id = ann['image_id']
            img = images[img_id]
            w, h = img['width'], img['height']
            
            # YOLOv8 class is 0-indexed (we only have 1 class: carton)
            cat_id = 0 
            
            # Normalize segmentation polygons
            if 'segmentation' in ann and isinstance(ann['segmentation'], list):
                for poly in ann['segmentation']:
                    if len(poly) >= 6: # Valid polygon has at least 3 (x,y) points
                        norm_poly = []
                        for i in range(0, len(poly), 2):
                            nx = min(max(poly[i] / w, 0.0), 1.0)
                            ny = min(max(poly[i+1] / h, 0.0), 1.0)
                            norm_poly.extend([nx, ny])
                        
                        line = f"{cat_id} " + " ".join(f"{v:.6f}" for v in norm_poly)
                        labels_map[img_id].append(line)
                        
        # Write to .txt files
        for img_id, lines in labels_map.items():
            img_name = images[img_id]['file_name']
            txt_name = os.path.splitext(img_name)[0] + ".txt"
            txt_path = os.path.join(split_out_dir, txt_name)
            with open(txt_path, 'w') as f:
                f.write("\n".join(lines))

def main():
    print("1. Downloading Box-IS.zip dataset from HuggingFace...")
    zip_path = hf_hub_download(
        repo_id="kasurashan/RGBD-Instance-Segmentation", 
        repo_type="dataset", 
        filename="Box-IS.zip",
        local_dir="."
    )
    print(f"Downloaded to: {zip_path}")
    
    print("\n2. Extracting Box-IS.zip...")
    extract_dir = "Box-IS"
    os.makedirs(extract_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_dir)
    print("Extraction complete.")
    
    print("\n3. Restructuring into YOLO 'images/' and 'labels/' format...")
    images_dir = os.path.join(extract_dir, "images")
    labels_dir = os.path.join(extract_dir, "labels")
    annotations_dir = os.path.join(extract_dir, "annotations")
    
    os.makedirs(images_dir, exist_ok=True)
    
    # Move images into standard YOLO images/ folder
    for split in ["train2017", "val2017"]:
        src = os.path.join(extract_dir, split)
        dst = os.path.join(images_dir, split)
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.move(src, dst)
            
    if not os.path.exists(annotations_dir):
        print(f"Error: Expected annotations directory not found at {annotations_dir}")
        return

    print("Converting COCO JSONs to YOLO .txt masks...")
    custom_coco_to_yolo(annotations_dir, labels_dir)
    print("Conversion complete.")
    
    print("\n4. Creating box_dataset.yaml configuration file...")
    yaml_content = """
# Dataset paths
path: ./Box-IS
train: images/train2017
val: images/val2017

# Number of classes
nc: 1

# Class names
names:
  0: carton_box
"""
    with open("box_dataset.yaml", "w") as f:
        f.write(yaml_content.strip())
        
    print("Created box_dataset.yaml. The dataset is structured and ready for training!")

if __name__ == "__main__":
    main()
