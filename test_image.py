import argparse
import cv2
import numpy as np
import torch
import segmentation_models_pytorch as smp

# --- 9-CLASS CONFIG (BGR Colors for OpenCV) ---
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
            # Filter noise
            if cv2.contourArea(contour) < 500:
                continue
                
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])
                
                text = props["name"]
                font = cv2.FONT_HERSHEY_SIMPLEX
                scale = 0.6
                thickness = 2
                
                # Black Outline
                cv2.putText(frame, text, (cX - 20, cY), font, scale, (0,0,0), thickness + 2)
                # White Text
                cv2.putText(frame, text, (cX - 20, cY), font, scale, (255,255,255), thickness)

def test_single_image(image_path, model_path, output_path):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Testing on {image_path}...")

    # 1. Load Model (9 Classes)
    model = smp.UnetPlusPlus(
        encoder_name="resnet34",
        classes=9, 
        encoder_weights=None
    ).to(device)
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # 2. Load Image
    image = cv2.imread(image_path)
    if image is None:
        print("Error: Could not read image.")
        return

    original_h, original_w = image.shape[:2]
    small_img = cv2.resize(image, (256, 256))

    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)
    
    img_tensor = torch.from_numpy(small_img).float().permute(2, 0, 1).unsqueeze(0).to(device) / 255.0
    img_tensor = (img_tensor - mean) / std

    # 3. Predict
    with torch.no_grad():
        logits = model(img_tensor)
        probs = torch.softmax(logits, dim=1)
        max_probs, pred_mask = torch.max(probs, dim=1)
        
        # --- SMART FILTERING (Same as video) ---
        pred_mask = pred_mask.squeeze().cpu().numpy().astype(np.uint8)
        confidence = max_probs.squeeze().cpu().numpy()
        
        # Strict Thresholds
        STRICT_THRESH = 0.90
        mask_ovary = (pred_mask == 5)
        pred_mask[mask_ovary & (confidence < STRICT_THRESH)] = 0
        
        mask_removed = (pred_mask == 8)
        pred_mask[mask_removed & (confidence < STRICT_THRESH)] = 0
        # ---------------------------------------

    # 4. Resize & Clean
    full_mask = cv2.resize(pred_mask, (original_w, original_h), interpolation=cv2.INTER_NEAREST)
    kernel = np.ones((5, 5), np.uint8)
    full_mask = cv2.morphologyEx(full_mask, cv2.MORPH_OPEN, kernel)
    full_mask = cv2.morphologyEx(full_mask, cv2.MORPH_CLOSE, kernel)

    # 5. Overlay
    overlay = np.zeros_like(image)
    for cls_id, props in CLASS_DISPLAY.items():
        if cls_id == 0: continue
        overlay[full_mask == cls_id] = props["color"]

    alpha = 0.5
    mask_indices = full_mask > 0
    if np.any(mask_indices):
        image[mask_indices] = cv2.addWeighted(image[mask_indices], 1-alpha, overlay[mask_indices], alpha, 0)

    # 6. Labels
    draw_labels_on_mask(image, full_mask)

    cv2.imwrite(output_path, image)
    print(f"Success! Saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--model", default="best_model_9class.pth")
    parser.add_argument("--output", default="test_result_labeled.jpg")
    args = parser.parse_args()
    
    test_single_image(args.image, args.model, args.output)