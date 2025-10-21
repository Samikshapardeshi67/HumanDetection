# Human Detection using YOLOv8 and OpenCV

## What
A small demo that uses Ultralytics YOLOv8 and OpenCV to detect humans in an image and save the output with bounding boxes.

## How to run
1. Create and activate a Python venv.
2. Install dependencies:
   pip install -r requirements.txt
3. Run:
   python human_detection.py sample_input.jpg sample_output.jpg

## Notes
- Default uses yolov8n.pt (automatically downloaded by ultralytics).
- Use opencv-python for GUI display support, or opencv-python-headless for servers.
- Only run on images you have permission to process.
