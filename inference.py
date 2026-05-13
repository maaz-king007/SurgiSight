import argparse
import cv2
import numpy as np
import torch
import segmentation_models_pytorch as smp
from tqdm import tqdm

# --- 9-CLASS CONFIG (BGR Colors) ---
CLASS_DISPLAY = {
    0: {"name": "background",      "color": (0, 0, 0)},
    1: {"name": "Illiac Artery",   "color": (49, 33, 182)},
    2: {"name": "Illiac Vein",     "color": (187, 170, 146)},
    3: {"name": "Obturator Nerve", "color": (103, 85, 254)},
    4: {"name": "Instrument",      "color": (48, 155, 144)},
    5: {"name": "Ovary",           "color": (44, 88, 113)},
    6: {"name": "Uterine Artery",  "color": (128, 51, 115)},
    7: {"name": "Uterus",          "color": (88, 209, 91)},
    8: {"name": "Removed Tissue",  "color": (245, 61, 61)},
}

def draw_labels_on_mask(frame, full_mask):
    """Draws text labels at the center of each detected organ."""
    for cls_id, props in CLASS_DISPLAY.items():
        if cls_id == 0: continue
        
        class_mask = np.zeros_like(full_mask)
        class_mask[full_mask == cls_id] = 255
        
        contours, _ = cv2.findContours(class_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            # Area Filter: Increased to 1000 to reduce jittering text
            if cv2.contourArea(contour) < 1000:
                continue
                
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])
                
                text = props["name"]
                font = cv2.FONT_HERSHEY_SIMPLEX
                scale = 0.6
                thickness = 2
                
                cv2.putText(frame, text, (cX - 20, cY), font, scale, (0,0,0), thickness + 2)
                cv2.putText(frame, text, (cX - 20, cY), font, scale, (255,255,255), thickness)

def process_video(video_path, model_path, output_path):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running inference on {device}...")
    
    model = smp.UnetPlusPlus(
        encoder_name="resnet34",
        classes=9, 
        encoder_weights=None
    ).to(device)
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)

    # --- TEMPORAL SMOOTHING VARIABLES ---
    prev_probs = None
    SMOOTH_FACTOR = 0.7  # 0.7 = 70% New Frame, 30% Old Frame.
    # Higher = Faster reaction, more flicker. Lower = Smoother, more "ghosting".

    print(f"Processing {total_frames} frames with Anti-Flicker...")
    
    with torch.no_grad():
        for _ in tqdm(range(total_frames)):
            ret, frame = cap.read()
            if not ret: break

            small_frame = cv2.resize(frame, (256, 256))
            img_tensor = torch.from_numpy(small_frame).float().permute(2, 0, 1).unsqueeze(0).to(device) / 255.0
            img_tensor = (img_tensor - mean) / std

            # 1. Get Logits & Softmax
            logits = model(img_tensor)
            probs = torch.softmax(logits, dim=1) # [1, 9, 256, 256]

            # 2. TEMPORAL SMOOTHING
            if prev_probs is None:
                prev_probs = probs # First frame
            else:
                # Blend current probs with previous probs
                probs = (probs * SMOOTH_FACTOR) + (prev_probs * (1 - SMOOTH_FACTOR))
                prev_probs = probs # Update history

            # 3. Get Prediction from Smoothed Probs
            max_probs, pred_mask = torch.max(probs, dim=1)
            
            # --- SMART FILTERING ---
            STRICT_THRESH = 0.85
            
            pred_mask = pred_mask.squeeze().cpu().numpy().astype(np.uint8)
            confidence = max_probs.squeeze().cpu().numpy()
            
            # Filter Hallucinations
            mask_ovary = (pred_mask == 5)
            pred_mask[mask_ovary & (confidence < STRICT_THRESH)] = 0
            
            mask_removed = (pred_mask == 8)
            pred_mask[mask_removed & (confidence < STRICT_THRESH)] = 0
            
            # -----------------------

            # Resize back
            full_mask = cv2.resize(pred_mask, (width, height), interpolation=cv2.INTER_NEAREST)

            # Cleanup
            kernel = np.ones((5, 5), np.uint8)
            full_mask = cv2.morphologyEx(full_mask, cv2.MORPH_OPEN, kernel)
            full_mask = cv2.morphologyEx(full_mask, cv2.MORPH_CLOSE, kernel)

            # Overlay
            overlay = np.zeros_like(frame)
            for cls_id, props in CLASS_DISPLAY.items():
                if cls_id == 0: continue
                overlay[full_mask == cls_id] = props["color"]

            alpha = 0.5
            mask_indices = full_mask > 0
            if np.any(mask_indices):
                frame[mask_indices] = cv2.addWeighted(frame[mask_indices], 1-alpha, overlay[mask_indices], alpha, 0)
            
            draw_labels_on_mask(frame, full_mask)

            out.write(frame)

    cap.release()
    out.release()
    print(f"Done! Saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--model", default="best_model_9class.pth")
    parser.add_argument("--output", default="final_smooth_result.mp4")
    args = parser.parse_args()
    
    process_video(args.video, args.model, args.output)