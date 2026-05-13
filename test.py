import cv2
import torch
import numpy as np
import segmentation_models_pytorch as smp
import argparse

# --- 8-CLASS CONFIG (Matches your trained model) ---
CLASS_DISPLAY = {
    0: {"color": (0, 0, 0)},       # Background
    1: {"color": (49, 33, 182)},   # Illiac Artery
    2: {"color": (187, 170, 146)}, # Illiac Vein
    3: {"color": (103, 85, 254)},  # Obturator Nerve
    4: {"color": (48, 155, 144)},  # Instrument
    5: {"color": (44, 88, 113)},   # Ovary
    6: {"color": (128, 51, 115)},  # Uterine Artery
    7: {"color": (88, 209, 91)},   # Uterus
}

def test_single_image(image_path, model_path, output_path):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Testing on {image_path}...")

    # Load Model (8 Classes)
    model = smp.UnetPlusPlus(
        encoder_name="resnet34",
        classes=8, 
        encoder_weights=None
    ).to(device)
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    image = cv2.imread(image_path)
    if image is None:
        print("Error: Image not found!")
        return

    original_h, original_w = image.shape[:2]
    small_img = cv2.resize(image, (256, 256))

    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)
    
    img_tensor = torch.from_numpy(small_img).float().permute(2, 0, 1).unsqueeze(0).to(device) / 255.0
    img_tensor = (img_tensor - mean) / std

    with torch.no_grad():
        logits = model(img_tensor)
        pred_mask = torch.argmax(logits, dim=1).squeeze().cpu().numpy().astype(np.uint8)

    full_mask = cv2.resize(pred_mask, (original_w, original_h), interpolation=cv2.INTER_NEAREST)

    # --- NOISE REMOVAL ---
    kernel = np.ones((5, 5), np.uint8)
    full_mask = cv2.morphologyEx(full_mask, cv2.MORPH_OPEN, kernel)
    full_mask = cv2.morphologyEx(full_mask, cv2.MORPH_CLOSE, kernel)

    # Create Overlay
    overlay = np.zeros_like(image)
    for cls_id, props in CLASS_DISPLAY.items():
        if cls_id == 0: continue
        overlay[full_mask == cls_id] = props["color"]

    alpha = 0.6
    mask_indices = full_mask > 0
    if np.any(mask_indices):
        image[mask_indices] = cv2.addWeighted(image[mask_indices], 1-alpha, overlay[mask_indices], alpha, 0)

    # Add Legend
    y_pos = 30
    names = ["Bg", "Illiac A", "Illiac V", "Nerve", "Tool", "Ovary", "Ut Art", "Uterus"]
    for cls_id, props in CLASS_DISPLAY.items():
        if cls_id == 0: continue
        cv2.putText(image, names[cls_id], (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, props["color"], 2)
        y_pos += 25

    cv2.imwrite(output_path, image)
    print(f"Saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--model", default="best_model_8class.pth")
    parser.add_argument("--output", default="sanity_check.jpg")
    args = parser.parse_args()
    test_single_image(args.image, args.model, args.output)