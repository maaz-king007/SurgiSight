import cv2
import numpy as np
from ultralytics import YOLO
import argparse
from tqdm import tqdm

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

def process_video(video_path, model_path, output_path):
    # Load the trained YOLO model
    model = YOLO(model_path)
    
    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    
    print(f"Processing {total_frames} frames with YOLO (Masks + Confidence)...")

    for _ in tqdm(range(total_frames)):
        ret, frame = cap.read()
        if not ret: break

        # Run Inference
        # conf=0.4: Only detect objects with >40% confidence
        # imgsz=640: Standard size for YOLO inference
        results = model.predict(frame, conf=0.4, imgsz=640, verbose=False)
        result = results[0]

        # Create a separate layer for masks to make them semi-transparent
        mask_overlay = np.zeros_like(frame)
        
        if result.masks is not None:
            masks = result.masks.data.cpu().numpy()   # Mask shapes [N, H, W]
            boxes_data = result.boxes.data.cpu().numpy() # [x1, y1, x2, y2, conf, cls_id]
            
            # --- Step 1: Draw all colored masks ---
            for i, mask_raw in enumerate(masks):
                cls_id = int(boxes_data[i, 5])
                color = COLOR_MAP.get(cls_id, (255, 255, 255))
                
                # Resize the raw mask to match the video frame size
                mask_resized = cv2.resize(mask_raw, (width, height))
                # Convert soft mask to binary (0 or 1)
                mask_binary = (mask_resized > 0.5).astype(np.uint8)
                
                # Color the corresponding pixels on the overlay layer
                mask_overlay[mask_binary == 1] = color

            # Blend the colored masks onto the original frame (50% opacity)
            frame = cv2.addWeighted(frame, 1.0, mask_overlay, 0.5, 0)

            # --- Step 2: Draw text labels with confidence on top ---
            for i, mask_raw in enumerate(masks):
                cls_id = int(boxes_data[i, 5])
                conf = boxes_data[i, 4] # Extract confidence score
                
                # Get mask again to find its center point
                mask_resized = cv2.resize(mask_raw, (width, height))
                mask_binary = (mask_resized > 0.5).astype(np.uint8)

                # Calculate the centroid (center of mass) of the mask
                M = cv2.moments(mask_binary)
                if M["m00"] != 0:
                    cX = int(M["m10"] / M["m00"])
                    cY = int(M["m01"] / M["m00"])
                    
                    # Format text: "Name 0.99"
                    name = NAMES.get(cls_id, "Unknown")
                    text = f"{name} {conf:.2f}"
                    
                    # Text styling
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    scale = 0.6
                    thickness = 2
                    
                    # Draw thick black outline first for contrast
                    cv2.putText(frame, text, (cX-30, cY), font, scale, (0,0,0), thickness + 3)
                    # Draw white text on top
                    cv2.putText(frame, text, (cX-30, cY), font, scale, (255,255,255), thickness)

        out.write(frame)

    cap.release()
    out.release()
    print(f"Done! Saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    # Make sure this points to your trained YOLO weights file
    parser.add_argument("--model", default="runs/segment/medhack_yolo/weights/best.pt")
    parser.add_argument("--output", default="yolo_final_conf.mp4")
    args = parser.parse_args()
    
    process_video(args.video, args.model, args.output)