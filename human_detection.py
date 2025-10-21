# human_detection.py
# Install dependencies: pip install ultralytics opencv-python-headless numpy

from ultralytics import YOLO
import cv2
import numpy as np
import os
import sys

def preprocess_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image, img_rgb

def detect_humans(image_path, model_weights='yolov8n.pt', imgsz=1280, conf_thres=0.2, iou_thres=0.45, device='cpu'):
    model = YOLO(model_weights)
    original_image, img_rgb = preprocess_image(image_path)
    results = model.predict(source=img_rgb, imgsz=imgsz, conf=conf_thres, iou=iou_thres, device=device, verbose=False)
    
    r = results[0]
    human_boxes = []

    if hasattr(r, 'boxes') and len(r.boxes) > 0:
        xyxy = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        clss = r.boxes.cls.cpu().numpy()
        for box, conf, cls in zip(xyxy, confs, clss):
            if int(cls) == 0 and conf >= conf_thres:
                human_boxes.append((box, float(conf)))

    out_img = original_image.copy()
    for box, conf in human_boxes:
        x1, y1, x2, y2 = map(int, box[:4])
        cv2.rectangle(out_img, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(out_img, f'{conf:.2f}', (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1)

    return out_img, human_boxes

def main():
    if len(sys.argv) < 2:
        print("Usage: python human_detection.py <input_image> [output_image]")
        sys.exit(1)
    
    input_image = sys.argv[1]
    output_image = sys.argv[2] if len(sys.argv) > 2 else "output.jpg"
    
    os.makedirs(os.path.dirname(output_image) or '.', exist_ok=True)
    
    out_img, boxes = detect_humans(
        input_image,
        model_weights='yolov8n.pt',
        imgsz=1280,
        conf_thres=0.2,
        iou_thres=0.45,
        device='cpu'
    )
    
    cv2.imwrite(output_image, out_img)
    print(f"Saved {output_image}. Detected humans: {len(boxes)}")

    # Display image (optional)
    try:
        cv2.imshow('Human Detection', out_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except:
        pass

if __name__ == "__main__":
    main()
