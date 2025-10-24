import os
from ultralytics import YOLO

def main():
    model = YOLO('yolov8n.pt')
    print("Starting model training...")
    results = model.train(
        data='data.yaml',
        epochs=50,
        imgsz=640,
        project='runs/detect',
        name='train'
    )
    print("\nTraining complete.")
    print(f"Best model weights are at: {os.path.join(results.save_dir, 'weights/best.pt')}")

if __name__ == '__main__':
    main()