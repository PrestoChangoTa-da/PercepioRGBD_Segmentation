from ultralytics import YOLO

def main():
    print("Initializing YOLOv8 Nano Segmentation Model...")
    # Load a pre-trained segmentation model (it will download yolov8n-seg.pt if not present)
    model = YOLO("yolov8n-seg.pt")
    
    print("Starting Training Pipeline...")
    # Train the model
    # We specify device=0 to utilize the first GPU. If multiple GPUs, use device=[0,1]
    # Adjust batch size and epochs based on your server's VRAM and time constraints.
    results = model.train(
        data="box_dataset.yaml",
        epochs=100,           # Train for 100 epochs
        imgsz=640,            # Image size
        batch=16,             # Batch size
        device=0,             # GPU index
        project="runs/segment",
        name="train_boxes",
        patience=20           # Early stopping if no improvement
    )
    
    print("\nTraining complete!")
    print("The best weights are saved to: runs/segment/train_boxes/weights/best.pt")
    print("You can use them in the pipeline by running:")
    print("python3 process_cartons.py --model runs/segment/train_boxes/weights/best.pt")

if __name__ == "__main__":
    main()
