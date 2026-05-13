import cv2
import numpy as np
from ultralytics import YOLO
import argparse
import time

# --- CONFIGURATION ---
# Try 0 first. If it fails, try 1.
CAMERA_SOURCE = 0 

# YOUR CUSTOM COLORS (BGR)
COLOR_MAP = {
    0: (49, 33, 182),    # Illiac Artery
    1: (187, 170, 146),  # Illiac Vein
    2: (103, 85, 254),   # Obturator Nerve
    3: (48, 155, 144),   # Instrument
    4: (44, 88, 113),    # Ovary
    5: (128, 51, 115),   # Uterine Artery
    6: (88, 209, 91),    # Uterus
    7: (245, 61, 61)     # Removed Tissue
}

NAMES = {
    0: "Illiac Artery", 1: "Illiac Vein", 2: "Obturator Nerve",
    3: "Instrument", 4: "Ovary", 5: "Uterine Artery",
    6: "Uterus", 7: "Removed Tissue"
}

def run_live_inference(model_path):
    print("Loading AI Model...")
    model = YOLO(model_path)
    
    print(f"Connecting to Camera Source {CAMERA_SOURCE}...")
    
    # --- FIX APPLIED HERE: Added cv2.CAP_DSHOW ---
    cap = cv2.VideoCapture(CAMERA_SOURCE, cv2.CAP_DSHOW)
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # Check immediate success
    if not cap.isOpened():
        print(f"Error: Could not open Source {CAMERA_SOURCE}. Try changing CAMERA_SOURCE to 1.")
        return

    print(">>> LIVE FEED STARTED. PRESS 'Q' TO QUIT. <<<")
    
    prev_time = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame. (Camera might be disconnected or busy)")
            break

        # Inference
        results = model.predict(frame, conf=0.4, imgsz=640, verbose=False)
        result = results[0]

        mask_overlay = np.zeros_like(frame)
        
        if result.masks is not None:
            masks = result.masks.data.cpu().numpy()
            boxes_data = result.boxes.data.cpu().numpy()
            
            for i, mask_raw in enumerate(masks):
                cls_id = int(boxes_data[i, 5])
                color = COLOR_MAP.get(cls_id, (255, 255, 255))
                mask_resized = cv2.resize(mask_raw, (frame.shape[1], frame.shape[0]))
                mask_binary = (mask_resized > 0.5).astype(np.uint8)
                mask_overlay[mask_binary == 1] = color

            frame = cv2.addWeighted(frame, 1.0, mask_overlay, 0.5, 0)

            for i, mask_raw in enumerate(masks):
                cls_id = int(boxes_data[i, 5])
                conf = boxes_data[i, 4]
                mask_resized = cv2.resize(mask_raw, (frame.shape[1], frame.shape[0]))
                mask_binary = (mask_resized > 0.5).astype(np.uint8)
                M = cv2.moments(mask_binary)
                if M["m00"] != 0:
                    cX = int(M["m10"] / M["m00"])
                    cY = int(M["m01"] / M["m00"])
                    name = NAMES.get(cls_id, "Unknown")
                    text = f"{name} {int(conf*100)}%"
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    cv2.putText(frame, text, (cX-20, cY), font, 0.6, (0,0,0), 4)
                    cv2.putText(frame, text, (cX-20, cY), font, 0.6, (255,255,255), 2)

        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
        prev_time = curr_time
        cv2.putText(frame, f"FPS: {int(fps)}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Surgical AI - Live Feed", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="runs/segment/medhack_yolo/weights/best.pt")
    args = parser.parse_args()
    
    run_live_inference(args.model)