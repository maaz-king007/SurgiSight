import os
import cv2
import numpy as np
import shutil
from pathlib import Path
from tqdm import tqdm

# --- CONFIGURATION ---
INPUT_IMAGES = r"C:\MEDHACK_FINAL\custom_dataset\train\images"
INPUT_MASKS  = r"C:\MEDHACK_FINAL\custom_dataset\train\masks"
OUTPUT_DIR   = r"C:\MEDHACK_FINAL\yolo_dataset"

# YOUR EXACT 9-CLASS COLOR MAP
# Note: ID 0 (Background) is ignored by YOLO.
# We shift IDs: User ID 1 becomes YOLO ID 0, User ID 2 becomes YOLO ID 1, etc.
CLASS_COLORS = {
    1: [182, 33, 49],    # Illiac Artery
    2: [146, 170, 187],  # Illiac Vein
    3: [254, 85, 103],   # Obturator Nerve
    4: [144, 155, 48],   # Instrument
    5: [113, 88, 44],    # Ovary
    6: [115, 51, 128],   # Uterine Artery
    7: [91, 209, 88],    # Uterus
    8: [61, 61, 245]     # Removed Tissue
}

def create_yolo_folders():
    Path(OUTPUT_DIR).mkdir(exist_ok=True)
    (Path(OUTPUT_DIR) / "images" / "train").mkdir(parents=True, exist_ok=True)
    (Path(OUTPUT_DIR) / "images" / "val").mkdir(parents=True, exist_ok=True)
    (Path(OUTPUT_DIR) / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (Path(OUTPUT_DIR) / "labels" / "val").mkdir(parents=True, exist_ok=True)

def process_mask(mask_path, label_path):
    mask = cv2.imread(str(mask_path))
    if mask is None: return
    mask = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)
    
    H, W = mask.shape[:2]
    yolo_lines = []

    # Check every class color
    for user_id, color in CLASS_COLORS.items():
        # Find matches
        color_array = np.array(color)
        diff = np.sum(np.abs(mask - color_array), axis=-1)
        binary_mask = (diff < 15).astype(np.uint8) * 255

        # Find Contours
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for cnt in contours:
            if cv2.contourArea(cnt) < 100: continue # Skip noise
            
            # Normalize coordinates (0 to 1)
            cnt = cnt.reshape(-1, 2)
            normalized_coords = []
            for point in cnt:
                x, y = point
                normalized_coords.append(f"{x/W:.6f} {y/H:.6f}")
            
            # YOLO Format: <class_id> <x1> <y1> <x2> <y2> ...
            # SHIFT ID: User ID 1 -> YOLO ID 0
            yolo_id = user_id - 1 
            line = f"{yolo_id} " + " ".join(normalized_coords)
            yolo_lines.append(line)

    # Save to .txt
    if yolo_lines:
        with open(label_path, "w") as f:
            f.write("\n".join(yolo_lines))

def main():
    create_yolo_folders()
    images = sorted(list(Path(INPUT_IMAGES).glob("*.*")))
    
    # Split 90/10
    split_idx = int(len(images) * 0.9)
    train_imgs = images[:split_idx]
    val_imgs = images[split_idx:]
    
    print(f"Converting {len(images)} images to YOLO format...")

    # Process Train
    for img_path in tqdm(train_imgs, desc="Train Set"):
        shutil.copy(img_path, Path(OUTPUT_DIR) / "images" / "train" / img_path.name)
        
        mask_name = img_path.stem + ".png"
        mask_path = Path(INPUT_MASKS) / mask_name
        label_path = Path(OUTPUT_DIR) / "labels" / "train" / (img_path.stem + ".txt")
        
        if mask_path.exists():
            process_mask(mask_path, label_path)

    # Process Val
    for img_path in tqdm(val_imgs, desc="Val Set"):
        shutil.copy(img_path, Path(OUTPUT_DIR) / "images" / "val" / img_path.name)
        
        mask_name = img_path.stem + ".png"
        mask_path = Path(INPUT_MASKS) / mask_name
        label_path = Path(OUTPUT_DIR) / "labels" / "val" / (img_path.stem + ".txt")
        
        if mask_path.exists():
            process_mask(mask_path, label_path)
            
    print(f"\nDone! Dataset saved to {OUTPUT_DIR}")
    print("Create a file named 'data.yaml' next!")

if __name__ == "__main__":
    main()