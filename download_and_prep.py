import os
from huggingface_hub import snapshot_download
from ultralytics.data.converter import convert_coco

def main():
    print("1. Downloading Box-IS dataset from HuggingFace...")
    # Downloads only the Box-IS directory to avoid pulling the whole 8GB repo
    snapshot_download(
        repo_id="kasurashan/RGBD-Instance-Segmentation", 
        repo_type="dataset", 
        allow_patterns=["Box-IS/*"],
        local_dir="."
    )
    print("Download complete.")
    
    print("\n2. Converting COCO annotations to YOLO format...")
    # The convert_coco utility reads the json files and outputs YOLO .txt files
    # It creates a 'labels' directory next to the 'images' (train2017/val2017)
    try:
        convert_coco(
            labels_dir="Box-IS/annotations/",
            use_segments=True,
            use_keypoints=False,
            cls91to80=False
        )
        print("Conversion complete.")
    except Exception as e:
        print(f"Note on conversion: {e}")
        print("Ensure that the annotations directory has instances_train2017.json and instances_val2017.json")
    
    print("\n3. Creating box_dataset.yaml configuration file...")
    yaml_content = """
# Dataset paths
path: ./Box-IS
train: train2017
val: val2017

# Number of classes
nc: 1

# Class names
names:
  0: carton_box
"""
    with open("box_dataset.yaml", "w") as f:
        f.write(yaml_content.strip())
        
    print("Created box_dataset.yaml. The dataset is ready for training!")

if __name__ == "__main__":
    main()
