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
    """
    Function to perform object detection on an uploaded image.
    Handles model loading if a new path is provided.
    """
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
    summary = "Detections:\n"
    if len(detections) == 0:
        summary = "No objects detected."
    else:
        for det in detections:
            x1, y1, x2, y2, conf, cls = det
            class_name = model.names[int(cls)]
            summary += f"- {class_name} (Confidence: {conf:.2f})\n"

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

    print("\n--- Starting Gradio Interface ---")
    print("Open the following URL in your browser to use the application.")
    demo.launch()