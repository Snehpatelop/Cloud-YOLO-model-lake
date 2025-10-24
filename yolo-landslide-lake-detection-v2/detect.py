import argparse
from ultralytics import YOLO
import os

def main(weights_path, source_path):
    if not os.path.exists(weights_path):
        print(f"Error: Weights file not found at '{weights_path}'")
        return
    if not os.path.exists(source_path):
        print(f"Error: Source path not found at '{source_path}'")
        return

    model = YOLO(weights_path)
    print(f"Running detection on {source_path}...")
    results = model.predict(
        source=source_path,
        save=True,
        project='runs/detect',
        name='predict',
        exist_ok=True
    )
    print("\nDetection complete.")
    print(f"Output images saved in 'runs/detect/predict'")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Detect landslides and lakes using a trained YOLOv8 model.")
    parser.add_argument('--weights', type=str, required=True, help='Path to the trained model weights (.pt file).')
    parser.add_argument('--source', type=str, required=True, help='Path to the source image or directory.')
    args = parser.parse_args()
    main(args.weights, args.source)