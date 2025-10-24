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