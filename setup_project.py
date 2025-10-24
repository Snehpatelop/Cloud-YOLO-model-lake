import os
import textwrap

# ----------------------------------------------------------------------------
# This script will create an ENHANCED version of the project, including
# a simple web interface for easy drag-and-drop detection.
#
# To run:
# 1. Save this file as `setup_project_v2.py`.
# 2. Run the command: python setup_project_v2.py
# 3. A new folder `yolo-landslide-lake-detection-v2` will be created.
# ----------------------------------------------------------------------------

# --- Define the content for each file ---

README_CONTENT = """
# Landslide and Lake Detection using YOLOv8 (with Interactive UI)

This project provides a complete pipeline for training and interactively testing a YOLOv8 model to detect landslides and lakes in images.

### Project Structure

```
/yolo-landslide-lake-detection-v2
|
|-- /dataset         (For training data)
|-- /runs            (For training outputs)
|-- /test_images     (Drop images for detection here)
|
|-- data.yaml
|-- requirements.txt
|-- train.py
|-- detect.py        (Original command-line detection)
`-- detect_interactive.py (NEW: Web UI detection script)
```

### Setup and Installation

1.  **Navigate to the created project directory.**
2.  **Create and activate a Conda environment** (as described in the Anaconda guide).
3.  **Install the required dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
    *Note: This will now also install 'gradio' for the web interface.*

### How to Use

#### Step 1: Train Your Model
- Prepare your dataset in the `/dataset` folder as before.
- Run the training script:
    ```bash
    python train.py
    ```
- Your best model will be saved in `runs/detect/train/weights/best.pt`.

#### Step 2: Test Your Model (Interactive Way - Recommended)
1.  **Place your test images** (new images the model hasn't seen) into the `/test_images` folder.
2.  **Run the interactive script:**
    ```bash
    python detect_interactive.py
    ```
3.  The terminal will give you a local URL (like `http://127.0.0.1:7860`). Open this URL in your web browser.
4.  You can now drag and drop your test images into the interface to see the detection results instantly!

#### Step 3: Test Your Model (Command-Line Way)
- You can still use the original script if you prefer:
    ```bash
    python detect.py --weights runs/detect/train/weights/best.pt --source <path-to-your-image>
    ```
"""

REQUIREMENTS_TXT_CONTENT = """
ultralytics
gradio
"""

DETECT_INTERACTIVE_PY_CONTENT = """
import gradio as gr
from ultralytics import YOLO
import os
import glob

# --- Configuration ---
# This is the only part you might need to change.
# The script will automatically try to find the 'best.pt' file from the most recent training run.
DEFAULT_WEIGHTS_PATH = None 
try:
    runs_dir = os.path.join('runs', 'detect')
    # Find the most recent training directory
    latest_run = max(glob.glob(os.path.join(runs_dir, 'train*')), key=os.path.getmtime)
    DEFAULT_WEIGHTS_PATH = os.path.join(latest_run, 'weights', 'best.pt')
    print(f"Found latest model weights at: {DEFAULT_WEIGHTS_PATH}")
except (ValueError, FileNotFoundError):
    print("Could not automatically find trained weights. Please provide the path manually in the UI.")
    DEFAULT_WEIGHTS_PATH = "" # Leave empty if not found

# --- Load the Model ---
# We load the model once and reuse it for all predictions.
if os.path.exists(DEFAULT_WEIGHTS_PATH):
    model = YOLO(DEFAULT_WEIGHTS_PATH)
    print("Model loaded successfully.")
else:
    model = None
    print("Warning: Model weights not found. You must provide a path in the UI.")

def detect_objects(image, weights_path):
    \"\"\"
    Function to perform object detection on an uploaded image.
    Handles model loading if a new path is provided.
    \"\"\"
    global model
    
    if not weights_path or not os.path.exists(weights_path):
        if not model:
            return image, "Error: Model weights path is not valid and no model is loaded."
        print(f"Using pre-loaded model from {DEFAULT_WEIGHTS_PATH}")
    
    # If a new, valid path is provided, load the new model
    elif weights_path != model.ckpt_path:
        try:
            model = YOLO(weights_path)
            print(f"Loaded new model from: {weights_path}")
        except Exception as e:
            return image, f"Error loading model: {e}"

    # Perform prediction
    results = model(image)
    
    # Render the results on the image
    annotated_image = results[0].plot()
    
    # Create a summary of detections
    detections = results[0].boxes.data.cpu().numpy()
    summary = "Detections:\\n"
    if len(detections) == 0:
        summary = "No objects detected."
    else:
        for det in detections:
            x1, y1, x2, y2, conf, cls = det
            class_name = model.names[int(cls)]
            summary += f"- {class_name} (Confidence: {conf:.2f})\\n"
            
    return annotated_image, summary

# --- Create the Gradio Interface ---
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# YOLOv8 Landslide & Lake Detector")
    gr.Markdown("Upload an image to see the model detect landslides and lakes in real-time.")
    
    with gr.Row():
        with gr.Column():
            input_image = gr.Image(type="pil", label="Input Image")
            weights_path_input = gr.Textbox(
                label="Path to Model Weights (.pt)", 
                value=DEFAULT_WEIGHTS_PATH,
                info="The script auto-detects the last trained model. You can override it here."
            )
            submit_btn = gr.Button("Detect Objects", variant="primary")
        
        with gr.Column():
            output_image = gr.Image(type="pil", label="Annotated Image")
            detection_summary = gr.Textbox(label="Detection Summary")

    submit_btn.click(
        fn=detect_objects, 
        inputs=[input_image, weights_path_input], 
        outputs=[output_image, detection_summary]
    )
    
    gr.Examples(
        examples=[os.path.join("test_images", f) for f in os.listdir("test_images")] if os.path.exists("test_images") and os.listdir("test_images") else [],
        inputs=input_image,
        label="Sample Test Images"
    )

if __name__ == "__main__":
    # Create a directory for test images if it doesn't exist
    os.makedirs("test_images", exist_ok=True)
    
    print("\\n--- Starting Gradio Interface ---")
    print("Open the following URL in your browser to use the application.")
    demo.launch()
"""

# --- All other files remain the same as the original setup ---
# You can copy them from the first setup script or I can include them here.
# For simplicity, I'll include them.

TRAIN_PY_CONTENT = """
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
    print("\\nTraining complete.")
    print(f"Best model weights are at: {os.path.join(results.save_dir, 'weights/best.pt')}")

if __name__ == '__main__':
    main()
"""

DETECT_PY_CONTENT = """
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
    print("\\nDetection complete.")
    print(f"Output images saved in 'runs/detect/predict'")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Detect landslides and lakes using a trained YOLOv8 model.")
    parser.add_argument('--weights', type=str, required=True, help='Path to the trained model weights (.pt file).')
    parser.add_argument('--source', type=str, required=True, help='Path to the source image or directory.')
    args = parser.parse_args()
    main(args.weights, args.source)
"""

DATA_YAML_CONTENT = """
train: ./dataset/images/train
val: ./dataset/images/val
nc: 2
names: ['landslide', 'lake']
"""

def create_project_structure():
    base_dir = "yolo-landslide-lake-detection-v2"
    print(f"Creating project directory: {base_dir}")
    os.makedirs(base_dir, exist_ok=True)

    dirs_to_create = [
        os.path.join(base_dir, "dataset", "images", "train"),
        os.path.join(base_dir, "dataset", "images", "val"),
        os.path.join(base_dir, "dataset", "labels", "train"),
        os.path.join(base_dir, "dataset", "labels", "val"),
        os.path.join(base_dir, "test_images") # New directory for testing
    ]
    for d in dirs_to_create:
        os.makedirs(d, exist_ok=True)
        # Add a placeholder file to the new test_images directory
        if "test_images" in d:
            with open(os.path.join(d, "placeholder.txt"), "w") as f:
                f.write("Place your test images here.\n")
    
    files_to_create = {
        os.path.join(base_dir, "README.md"): README_CONTENT,
        os.path.join(base_dir, "requirements.txt"): REQUIREMENTS_TXT_CONTENT,
        os.path.join(base_dir, "detect_interactive.py"): DETECT_INTERACTIVE_PY_CONTENT,
        os.path.join(base_dir, "train.py"): TRAIN_PY_CONTENT,
        os.path.join(base_dir, "detect.py"): DETECT_PY_CONTENT,
        os.path.join(base_dir, "data.yaml"): DATA_YAML_CONTENT,
    }

    print("\nCreating project files...")
    for filepath, content in files_to_create.items():
        with open(filepath, "w") as f:
            f.write(textwrap.dedent(content).strip())
        print(f"  - Created file: {filepath}")

    print("\nProject V2 created successfully with an interactive UI!")
    print("\n--- Next Steps ---")
    print(f"1. Navigate into the new project directory: cd {base_dir}")
    print("2. Install dependencies (including Gradio): pip install -r requirements.txt")
    print("3. Add your training data to the /dataset folder and train the model with 'python train.py'.")
    print("4. Add your testing images to the /test_images folder.")
    print("5. Launch the interactive UI: python detect_interactive.py")

if __name__ == "__main__":
    create_project_structure()
